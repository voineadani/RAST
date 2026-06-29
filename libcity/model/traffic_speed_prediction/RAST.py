"""
RAST: Robustness-Aware Spatio-Temporal transformer for traffic forecasting.

A model designed for the accuracy/missing-data-robustness trade-off,
combining ingredients with demonstrated effectiveness in the LibCity zoo:

1. Identity-embedding + attention backbone (STAEformer/STID evidence):
   input projection concatenated with time-of-day, day-of-week and adaptive
   node embeddings, followed by temporal self-attention layers.
2. Gated dual spatial branch: each layer fuses (a) local graph convolution
   over the normalized predefined adjacency plus a GWNET-style adaptive
   adjacency, and (b) global spatial self-attention. A learned, input-
   conditioned gate weights both branches per node and time step, so the
   network can down-weight spatial aggregation when neighbor evidence is
   unreliable (the failure mode of DCRNN-class models under sensor-block
   missingness) and fall back to its temporal/identity representation
   (the reason plain GRU degrades least).
3. Missingness augmentation (train time only): random-point and
   sensor-block corruption is injected into the input window with
   forward-fill imputation (leading gaps set to 0.0 in normalized space),
   matching the deployment-style evaluation protocol of the missing-data
   robustness benchmark. Disable with aug_prob = 0 for a clean-protocol
   ablation.

Mask-aware extensions (enabled with use_mask = true):
4. An explicit observed-mask (1 = real reading, 0 = imputed) is threaded
   into the model. After forward-fill a stale value is indistinguishable
   from a real one, so without the mask the gate must *guess* reliability
   from value statistics. With the mask, each GatedSpatialLayer conditions
   its gate on (i) the node's own missingness and (ii) the observed
   fraction of its graph neighborhood (adj_norm @ mask), letting it close
   the spatial gate precisely when neighbor evidence is unreliable. The
   mask is also embedded into the input representation so temporal
   attention can attend away from imputed steps. At train time the mask is
   produced by _augment_missingness; at eval time the executor appends it
   as a trailing channel (see wants_missing_mask).
5. Denoising auxiliary loss (recon_weight > 0): a reconstruction head
   predicts the true pre-corruption values at masked positions, training
   the imputation behavior explicitly rather than hoping it emerges.

With use_mask = false and recon_weight = 0 the model is identical to the
original RAST (backward compatible).
"""

from logging import getLogger

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from libcity.model import loss
from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel


class AttentionLayer(nn.Module):
    """Multi-head attention across dim -2 (STAEformer-style)."""

    def __init__(self, model_dim, num_heads=8):
        super().__init__()
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        self.fc_q = nn.Linear(model_dim, model_dim)
        self.fc_k = nn.Linear(model_dim, model_dim)
        self.fc_v = nn.Linear(model_dim, model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)

    def forward(self, query, key, value):
        batch_size = query.shape[0]
        query = self.fc_q(query)
        key = self.fc_k(key)
        value = self.fc_v(value)
        query = torch.cat(torch.split(query, self.head_dim, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.head_dim, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.head_dim, dim=-1), dim=0)
        attn_score = (query @ key.transpose(-1, -2)) / self.head_dim ** 0.5
        attn_score = torch.softmax(attn_score, dim=-1)
        out = attn_score @ value
        out = torch.cat(torch.split(out, batch_size, dim=0), dim=-1)
        return self.out_proj(out)


class TemporalSelfAttention(nn.Module):
    def __init__(self, model_dim, feed_forward_dim, num_heads, dropout):
        super().__init__()
        self.attn = AttentionLayer(model_dim, num_heads)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, model_dim),
        )
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, N, D); attention over T
        xt = x.transpose(1, 2)  # (B, N, T, D)
        out = self.ln1(xt + self.dropout1(self.attn(xt, xt, xt)))
        out = self.ln2(out + self.dropout2(self.feed_forward(out)))
        return out.transpose(1, 2)


class GatedSpatialLayer(nn.Module):
    """Dual spatial branch with input-conditioned gating.

    Branch A (local): first-order graph convolution over the normalized
    predefined adjacency and an adaptive adjacency softmax(relu(E1 E2^T)).
    Branch B (global): spatial self-attention across nodes.
    A sigmoid gate computed from [x, branch_A, branch_B] weights each
    branch per node/time step; with both gates near zero the layer reduces
    to the identity (residual), i.e. a temporal-only fallback.

    When use_mask is True the gate is additionally conditioned on the
    node's own observed indicator and the observed fraction of its graph
    neighborhood (adj_norm @ mask), so it can close the spatial gate when
    neighbor evidence is unreliable.
    """

    def __init__(self, model_dim, feed_forward_dim, num_heads, dropout,
                 num_nodes, adp_emb_dim, adj_norm, use_mask=False,
                 mask_dim=1, use_adaptive_adj=True, use_gate=True):
        super().__init__()
        self.register_buffer('adj_norm', adj_norm)  # (N, N), sym-normalized
        self.use_mask = use_mask
        self.mask_dim = mask_dim
        # ablation switches (default on => full RAST behavior)
        self.use_adaptive_adj = use_adaptive_adj
        self.use_gate = use_gate
        if use_adaptive_adj:
            self.e1 = nn.Parameter(torch.empty(num_nodes, adp_emb_dim))
            self.e2 = nn.Parameter(torch.empty(num_nodes, adp_emb_dim))
            nn.init.xavier_uniform_(self.e1)
            nn.init.xavier_uniform_(self.e2)
            self.w_adp = nn.Linear(model_dim, model_dim)
        self.w_fixed = nn.Linear(model_dim, model_dim)
        self.attn = AttentionLayer(model_dim, num_heads)
        # gate sees [x, gcn, s_attn] and, if masking, [own_mask, nbr_observed]
        if use_gate:
            gate_in = 3 * model_dim + (2 * mask_dim if use_mask else 0)
            self.gate = nn.Linear(gate_in, 2)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, model_dim),
        )
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        # gate-behaviour diagnostics: when self.record is True, forward() stashes
        # the (detached, CPU) gate values together with the own-node observed
        # mask and the neighbourhood observed quantity (adj_norm @ mask) for the
        # most recent forward pass. Off by default -> zero cost in normal runs.
        self.record = False
        self.last_gate = None

    def forward(self, x, mask=None):
        # x: (B, T, N, D);  mask: (B, T, N, mask_dim) observed indicator (1=real)
        gcn = torch.einsum('uv,btvd->btud', self.adj_norm, self.w_fixed(x))
        if self.use_adaptive_adj:
            adp = torch.softmax(F.relu(self.e1 @ self.e2.t()), dim=-1)  # (N, N)
            gcn = gcn + torch.einsum('uv,btvd->btud', adp, self.w_adp(x))
        s_attn = self.attn(x, x, x)  # attention across N (dim -2)
        if self.use_gate:
            gate_feats = [x, gcn, s_attn]
            nbr_observed = None
            if self.use_mask and mask is not None:
                # observed fraction of each node's graph neighborhood
                nbr_observed = torch.einsum('uv,btvd->btud', self.adj_norm, mask)
                gate_feats.extend([mask, nbr_observed])
            g = torch.sigmoid(self.gate(torch.cat(gate_feats, dim=-1)))
            if self.record:
                self.last_gate = {
                    'g': g.detach().to('cpu'),
                    'own_mask': mask.detach().to('cpu') if mask is not None else None,
                    'nbr_observed': nbr_observed.detach().to('cpu')
                    if nbr_observed is not None else None,
                }
            spatial = g[..., 0:1] * gcn + g[..., 1:2] * s_attn
        else:
            # no learned gate: fixed equal blend of the two spatial branches
            spatial = 0.5 * gcn + 0.5 * s_attn
        out = self.ln1(x + self.dropout1(spatial))
        out = self.ln2(out + self.dropout2(self.feed_forward(out)))
        return out


class RAST(AbstractTrafficStateModel):
    def __init__(self, config, data_feature):
        super().__init__(config, data_feature)
        self._logger = getLogger()
        self.device = config.get('device', torch.device('cpu'))
        self._scaler = self.data_feature.get('scaler')
        self.num_nodes = self.data_feature.get('num_nodes')
        adj_mx = np.asarray(self.data_feature.get('adj_mx'))

        self.in_steps = config.get('input_window', 12)
        self.out_steps = config.get('output_window', 12)
        self.steps_per_day = config.get('steps_per_day', 288)
        self.input_dim = config.get('input_dim', 1)
        self.output_dim = config.get('output_dim', 1)
        self.add_time_in_day = config.get('add_time_in_day', True)
        self.add_day_in_week = config.get('add_day_in_week', True)

        input_embedding_dim = config.get('input_embedding_dim', 24)
        tod_embedding_dim = config.get('tod_embedding_dim', 24)
        dow_embedding_dim = config.get('dow_embedding_dim', 24)
        node_embedding_dim = config.get('node_embedding_dim', 80)
        feed_forward_dim = config.get('feed_forward_dim', 256)
        num_heads = config.get('num_heads', 4)
        num_layers = config.get('num_layers', 3)
        dropout = config.get('dropout', 0.1)
        adp_emb_dim = config.get('adp_emb_dim', 16)

        # train-time missingness augmentation
        self.aug_prob = config.get('aug_prob', 0.5)
        self.aug_rates = config.get('aug_rates', [0.1, 0.2, 0.4])
        self.aug_block_ratio = config.get('aug_block_ratio', 0.5)
        self.aug_min_block = config.get('aug_min_block', 6)

        # ablation switches (backward compatible: on by default => full RAST)
        self.use_adaptive_adj = config.get('use_adaptive_adj', True)
        self.use_gate = config.get('use_gate', True)
        self.use_spatial = config.get('use_spatial', True)

        # mask-aware extensions (backward compatible: off by default)
        self.use_mask = config.get('use_mask', False)
        self.mask_embedding_dim = config.get('mask_embedding_dim', 8) \
            if self.use_mask else 0
        self.recon_weight = config.get('recon_weight', 0.0)
        # number of channels carrying the value (and hence the mask)
        self.mask_dim = self.input_dim
        # the model device flag is exposed so the executor knows to append
        # the observed-mask channel during test-time missingness evaluation
        self.wants_missing_mask = self.use_mask

        self.model_dim = (input_embedding_dim + tod_embedding_dim
                          + dow_embedding_dim + node_embedding_dim
                          + self.mask_embedding_dim)

        self.input_proj = nn.Linear(self.input_dim, input_embedding_dim)
        self.tod_embedding = nn.Embedding(self.steps_per_day,
                                          tod_embedding_dim)
        self.dow_embedding = nn.Embedding(7, dow_embedding_dim)
        self.node_embedding = nn.Parameter(
            torch.empty(self.num_nodes, node_embedding_dim))
        nn.init.xavier_uniform_(self.node_embedding)
        if self.use_mask and self.mask_embedding_dim > 0:
            self.mask_proj = nn.Linear(self.mask_dim, self.mask_embedding_dim)

        # symmetrically normalized adjacency with self-loops
        adj = (adj_mx > 0).astype(np.float32)
        np.fill_diagonal(adj, 1.0)
        deg = adj.sum(axis=1)
        d_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
        d_inv_sqrt[deg == 0] = 0
        adj_norm = torch.from_numpy(
            (adj * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]))

        self.temporal_layers = nn.ModuleList([
            TemporalSelfAttention(self.model_dim, feed_forward_dim,
                                  num_heads, dropout)
            for _ in range(num_layers)])
        self.spatial_layers = nn.ModuleList([
            GatedSpatialLayer(self.model_dim, feed_forward_dim, num_heads,
                              dropout, self.num_nodes, adp_emb_dim,
                              adj_norm.clone(), use_mask=self.use_mask,
                              mask_dim=self.mask_dim,
                              use_adaptive_adj=self.use_adaptive_adj,
                              use_gate=self.use_gate)
            for _ in range(num_layers)]) if self.use_spatial else None

        self.output_proj = nn.Linear(self.in_steps * self.model_dim,
                                     self.out_steps * self.output_dim)
        if self.recon_weight > 0:
            # denoising head: reconstruct true (normalized) input values
            self.recon_proj = nn.Linear(self.model_dim, self.input_dim)

    # ----- train-time missingness augmentation -------------------------
    def _augment_missingness(self, x):
        """Corrupt the value channel with random-point or sensor-block
        missingness, then forward-fill (leading gaps -> 0.0), matching the
        robustness benchmark's test-time protocol.

        Returns (x_aug, drop) where drop is a bool tensor (B, T, N, input_dim)
        that is True at corrupted positions.
        """
        b, t, n, _ = x.shape
        rate = float(np.random.choice(self.aug_rates))
        if np.random.rand() < self.aug_block_ratio:
            # sensor-block: contiguous gap on a subset of sensors, sized so
            # the expected overall missing fraction equals `rate`
            block_len = int(np.random.randint(
                self.aug_min_block, t + 1))
            sensor_frac = min(1.0, rate * t / block_len)
            sensors = torch.rand(b, n, device=x.device) < sensor_frac
            starts = torch.randint(0, t - block_len + 1, (b, n),
                                   device=x.device)
            t_idx = torch.arange(t, device=x.device).view(1, t, 1)
            in_block = ((t_idx >= starts.unsqueeze(1))
                        & (t_idx < (starts + block_len).unsqueeze(1)))
            drop = in_block & sensors.unsqueeze(1)
        else:
            drop = torch.rand(b, t, n, device=x.device) < rate
        keep = ~drop

        values = x[..., :self.input_dim].clone()
        filled = torch.zeros_like(values)
        last = torch.zeros(b, n, self.input_dim, device=x.device)
        has_last = torch.zeros(b, n, 1, dtype=torch.bool, device=x.device)
        for step in range(t):
            k = keep[:, step].unsqueeze(-1)
            cur = values[:, step]
            last = torch.where(k, cur, last)
            has_last = has_last | k
            filled[:, step] = torch.where(k | has_last, last,
                                          torch.zeros_like(cur))
        x_aug = x.clone()
        x_aug[..., :self.input_dim] = filled
        # drop -> (B, T, N, input_dim) bool
        drop = drop.unsqueeze(-1).expand(-1, -1, -1, self.input_dim)
        return x_aug, drop

    # ----- embedding / encoder -----------------------------------------
    def _split_mask(self, x):
        """Separate the optional trailing observed-mask channel(s) from x.

        Returns (x_core, observed) where x_core has the model's expected
        [value, tod, dow] channels and observed is (B, T, N, input_dim) with
        1 = real reading, 0 = imputed. When no mask channel is present,
        observed is all ones.
        """
        base = self.input_dim
        base += 1 if self.add_time_in_day else 0
        base += 1 if self.add_day_in_week else 0
        if self.use_mask and x.shape[-1] >= base + self.mask_dim:
            observed = x[..., base:base + self.mask_dim]
            x_core = x[..., :base]
        else:
            x_core = x[..., :base] if x.shape[-1] > base else x
            observed = torch.ones(*x_core.shape[:-1], self.mask_dim,
                                  device=x.device, dtype=x.dtype)
        return x_core, observed

    def _encode(self, x):
        x_core, observed = self._split_mask(x)
        batch_size = x_core.shape[0]
        tod = x_core[..., self.input_dim] if self.add_time_in_day else None
        dow_idx = self.input_dim + (1 if self.add_time_in_day else 0)
        dow = x_core[..., dow_idx] if self.add_day_in_week else None

        h = self.input_proj(x_core[..., :self.input_dim])
        features = [h]
        if tod is not None:
            features.append(self.tod_embedding(
                (tod * self.steps_per_day).long().clamp(
                    0, self.steps_per_day - 1)))
        else:
            features.append(torch.zeros(
                *h.shape[:-1], self.tod_embedding.embedding_dim,
                device=h.device))
        if dow is not None:
            features.append(self.dow_embedding(dow.long().clamp(0, 6)))
        else:
            features.append(torch.zeros(
                *h.shape[:-1], self.dow_embedding.embedding_dim,
                device=h.device))
        features.append(self.node_embedding.expand(
            batch_size, self.in_steps, *self.node_embedding.shape))
        if self.use_mask and self.mask_embedding_dim > 0:
            features.append(self.mask_proj(observed))
        h = torch.cat(features, dim=-1)  # (B, T, N, model_dim)

        for i, t_layer in enumerate(self.temporal_layers):
            h = t_layer(h)
            if self.use_spatial:
                h = self.spatial_layers[i](h, observed)
        return h

    def _project(self, h):
        batch_size = h.shape[0]
        out = h.transpose(1, 2).reshape(
            batch_size, self.num_nodes, self.in_steps * self.model_dim)
        out = self.output_proj(out).view(
            batch_size, self.num_nodes, self.out_steps, self.output_dim)
        return out.transpose(1, 2)  # (B, out_steps, N, output_dim)

    # ----- forward ------------------------------------------------------
    def forward(self, x):
        # x: (B, T, N, F) with channels [value, tod, dow, (observed-mask)]
        return self._project(self._encode(x))

    def predict(self, batch):
        return self.forward(batch['X'])

    def calculate_loss(self, batch):
        x = batch['X']
        drop = None
        if self.training and self.aug_prob > 0 \
                and np.random.rand() < self.aug_prob:
            x, drop = self._augment_missingness(x)

        # assemble the observed-mask channel for the encoder when masking is on
        if self.use_mask:
            base = self.input_dim
            base += 1 if self.add_time_in_day else 0
            base += 1 if self.add_day_in_week else 0
            x_core = x[..., :base]
            if drop is not None:
                observed = (~drop).to(x.dtype)
            else:
                observed = torch.ones(*x_core.shape[:-1], self.mask_dim,
                                      device=x.device, dtype=x.dtype)
            x_in = torch.cat([x_core, observed], dim=-1)
        else:
            x_in = x

        h = self._encode(x_in)
        y_predicted = self._project(h)
        y_true = self._scaler.inverse_transform(batch['y'][..., :self.output_dim])
        y_predicted = self._scaler.inverse_transform(
            y_predicted[..., :self.output_dim])
        total = loss.masked_mae_torch(y_predicted, y_true, null_val=0.0)

        # denoising auxiliary loss: reconstruct true values at masked positions
        if self.recon_weight > 0 and drop is not None and bool(drop.any()):
            recon = self.recon_proj(h)  # normalized space (B, T, N, input_dim)
            true_vals = batch['X'][..., :self.input_dim]
            diff = torch.abs(recon - true_vals)
            mask_f = drop.to(diff.dtype)
            denom = mask_f.sum().clamp_min(1.0)
            recon_loss = (diff * mask_f).sum() / denom
            total = total + self.recon_weight * recon_loss
        return total
