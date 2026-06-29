"""
DyAdapTransformer: dynamic adaptive spatial-temporal graph transformer.

Reference:
    Dong, H., Pan, X., Chen, X., Sun, J., Wang, S. (2025).
    DyAdapTransformer: dynamic adaptive spatial-temporal graph transformer
    for traffic flow prediction. Journal of Geographical Systems 27:229-255.
    https://doi.org/10.1007/s10109-025-00464-5

Architecture (paper Sect. 4):
    * Input embedding = Linear(TPE + SPE + TSME)  (Sect. 4.1)
        - TPE: short/long-term temporal position indicators (one-hot, Eq. in
          4.1.1) projected by a learnable matrix U, concatenated with the
          sinusoidal time-slice encoding (Eq. 2) and fused by a linear layer.
        - SPE: random-walk (skip-gram) node embeddings over transition
          probabilities P = Norm(Conn_adj + Conn_fun_sim) (Eqs. 3-4),
          precomputed at model construction and cached on disk.
        - TSME: linear mapping of the traffic signal matrix to d_model.
    * Encoder: Z stacked MSSTDL modules = temporal self-attention (Eqs. 5-8)
      + DAGAT (Eqs. 9-10) + FFN, each with residual connection + LayerNorm.
    * Decoder: same, with causal masking (Eq. 11) and encoder-decoder
      temporal attention; autoregressive generation, MAE training loss.

Implementation notes (where the paper is ambiguous):
    * Eq. 9 writes A_t = softmax(ReLU(E1 @ E2^T)) per time slice but E1/E2
      carry no time index. Sect. 5.5.3 states the topology is adjusted
      "based on real-time traffic features", so the adaptive node embeddings
      are conditioned on the input features of each time slice:
      E1_t = E1 + x_t W1, E2_t = E2 + x_t W2. Entries below
      `graph_threshold` (paper: 0.1) are zeroed.
    * Conn_fun_sim (functional similarity between non-adjacent units) is not
      derivable from the adjacency matrix alone. If `funsim_path` points to
      an (N, N) .npy matrix it is added to the transition probabilities,
      otherwise the random walk uses the adjacency term only.
"""

import math
import os
from logging import getLogger

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from libcity.model import loss
from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel


def _random_walk_skipgram_embeddings(adj_mx, dim, num_walks, walk_len, window,
                                     epochs, seed, logger, funsim=None):
    """Random-walk + skip-gram (negative sampling) node embeddings (Eqs. 3-4)."""
    n = adj_mx.shape[0]
    adj_bin = (np.asarray(adj_mx) > 0).astype(np.float64)
    np.fill_diagonal(adj_bin, 0)
    deg = adj_bin.sum(axis=1)
    trans = np.zeros_like(adj_bin)
    nz = deg > 0
    trans[nz] = adj_bin[nz] / deg[nz, None]  # Conn_adj = R / d_i
    if funsim is not None:
        fs = np.maximum(np.asarray(funsim, dtype=np.float64), 0)
        np.fill_diagonal(fs, 0)
        trans = trans + fs  # Conn_fun_sim
    row = trans.sum(axis=1, keepdims=True)
    row[row == 0] = 1.0
    trans = trans / row  # Eq. 3

    rng = np.random.default_rng(seed)
    walks = []
    for _ in range(num_walks):
        for v in range(n):
            walk = [v]
            cur = v
            for _ in range(walk_len - 1):
                p = trans[cur]
                if p.sum() <= 0:
                    break
                cur = int(rng.choice(n, p=p))
                walk.append(cur)
            walks.append(walk)

    centers, contexts = [], []
    for walk in walks:
        length = len(walk)
        for i, c in enumerate(walk):
            lo, hi = max(0, i - window), min(length, i + window + 1)
            for j in range(lo, hi):
                if j != i:
                    centers.append(c)
                    contexts.append(walk[j])
    centers = torch.tensor(centers, dtype=torch.long)
    contexts = torch.tensor(contexts, dtype=torch.long)

    in_emb = nn.Embedding(n, dim)
    out_emb = nn.Embedding(n, dim)
    nn.init.normal_(in_emb.weight, std=0.1)
    nn.init.normal_(out_emb.weight, std=0.1)
    optimizer = torch.optim.Adam(
        list(in_emb.parameters()) + list(out_emb.parameters()), lr=0.01)
    num_pairs = centers.numel()
    batch = 4096
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(num_pairs, generator=gen)
        for s in range(0, num_pairs, batch):
            idx = perm[s:s + batch]
            c = in_emb(centers[idx])
            o = out_emb(contexts[idx])
            neg = torch.randint(0, n, (idx.numel(), 5), generator=gen)
            negv = out_emb(neg)
            pos_logit = (c * o).sum(-1)
            neg_logit = torch.bmm(negv, c.unsqueeze(-1)).squeeze(-1)
            sg_loss = (-F.logsigmoid(pos_logit).mean()
                       - F.logsigmoid(-neg_logit).mean())
            optimizer.zero_grad()
            sg_loss.backward()
            optimizer.step()
    logger.info('DyAdapTransformer: trained random-walk SPE '
                '({} walks, len {}, dim {})'.format(len(walks), walk_len, dim))
    return in_emb.weight.detach().cpu().numpy().astype(np.float32)


class TemporalPositionEmbedding(nn.Module):
    """TPIs (one-hot -> U) concatenated with sinusoidal encoding (Eq. 2)."""

    def __init__(self, d_model, max_len, peak_hours):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer('pe', pe)
        self.peak_hours = peak_hours
        self.tpi_proj = nn.Linear(2 + 7, d_model, bias=False)  # learnable U
        self.out = nn.Linear(2 * d_model, d_model)

    def forward(self, tod, dow, pos_offset):
        # tod, dow: (B, T, N); tod in [0, 1), dow integer day-of-week
        b, t, n = tod.shape
        hour = tod * 24.0
        peak = torch.zeros_like(tod)
        for start, end in self.peak_hours:
            peak = peak + ((hour >= start) & (hour < end)).float()
        short = F.one_hot(peak.clamp(max=1).long(), 2).float()
        long_ = F.one_hot(dow.long().clamp(0, 6), 7).float()
        tpi = self.tpi_proj(torch.cat([short, long_], dim=-1))
        pos = self.pe[pos_offset:pos_offset + t]
        pos = pos.view(1, t, 1, -1).expand(b, t, n, -1)
        return self.out(torch.cat([tpi, pos], dim=-1))


class TemporalAttention(nn.Module):
    """Multi-head attention along the time axis, per node (Eqs. 5-8)."""

    def __init__(self, d_model, num_heads, dropout, causal=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.causal = causal
        self.fc_q = nn.Linear(d_model, d_model)
        self.fc_k = nn.Linear(d_model, d_model)
        self.fc_v = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)  # W^O (Eq. 8)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value):
        # query: (B, Tq, N, D), key/value: (B, Tk, N, D)
        b, tq, n, _ = query.shape
        tk = key.shape[1]
        q = self.fc_q(query).view(b, tq, n, self.num_heads, self.head_dim)
        k = self.fc_k(key).view(b, tk, n, self.num_heads, self.head_dim)
        v = self.fc_v(value).view(b, tk, n, self.num_heads, self.head_dim)
        # -> (B, N, M, T, dh)
        q = q.permute(0, 2, 3, 1, 4)
        k = k.permute(0, 2, 3, 1, 4)
        v = v.permute(0, 2, 3, 1, 4)
        score = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)  # Eq. 5
        if self.causal:
            mask = torch.ones(tq, tk, dtype=torch.bool,
                              device=query.device).tril()
            score = score.masked_fill(~mask, float('-inf'))  # Eq. 11
        attn = self.dropout(torch.softmax(score, dim=-1))  # Eq. 6
        out = attn @ v  # Eq. 7
        out = out.permute(0, 3, 1, 2, 4).reshape(b, tq, n, -1)
        return self.out_proj(out)


class DAGAT(nn.Module):
    """Dynamic adaptive graph attention network (Eqs. 9-10).

    Adjacency branch: multi-head GAT over the predefined graph.
    Dynamic branch: per-time-slice adaptive graph from input-conditioned
    node embeddings, weak edges removed below `threshold`.
    """

    def __init__(self, d_model, num_heads, num_nodes, adp_emb_dim,
                 threshold, dropout, adj_mask):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.threshold = threshold
        self.register_buffer('adj_mask', adj_mask)  # (N, N) bool, self-loops
        self.e1 = nn.Parameter(torch.empty(num_nodes, adp_emb_dim))
        self.e2 = nn.Parameter(torch.empty(num_nodes, adp_emb_dim))
        nn.init.xavier_uniform_(self.e1)
        nn.init.xavier_uniform_(self.e2)
        self.w_x1 = nn.Linear(d_model, adp_emb_dim)
        self.w_x2 = nn.Linear(d_model, adp_emb_dim)
        self.w_adj = nn.Linear(d_model, d_model)
        self.w_dyn = nn.Linear(d_model, d_model)
        self.attn_src = nn.Parameter(torch.empty(num_heads, self.head_dim))
        self.attn_dst = nn.Parameter(torch.empty(num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, N, D)
        b, t, n, _ = x.shape
        # --- adjacency branch (GAT attention over predefined graph) ---
        h = self.w_adj(x).view(b, t, n, self.num_heads, self.head_dim)
        h = h.permute(0, 1, 3, 2, 4)  # (B, T, M, N, dh)
        e_src = (h * self.attn_src.view(1, 1, self.num_heads, 1,
                                        self.head_dim)).sum(-1)
        e_dst = (h * self.attn_dst.view(1, 1, self.num_heads, 1,
                                        self.head_dim)).sum(-1)
        e = F.leaky_relu(e_src.unsqueeze(-1) + e_dst.unsqueeze(-2), 0.2)
        e = e.masked_fill(~self.adj_mask, float('-inf'))
        alpha = self.dropout(torch.softmax(e, dim=-1))
        out_adj = alpha @ h  # (B, T, M, N, dh)
        # --- dynamic adaptive branch (Eq. 9, input-conditioned) ---
        e1 = self.e1 + self.w_x1(x)  # (B, T, N, emb)
        e2 = self.e2 + self.w_x2(x)
        a_dyn = torch.softmax(F.relu(e1 @ e2.transpose(-1, -2)), dim=-1)
        a_dyn = a_dyn * (a_dyn >= self.threshold).float()
        hd = self.w_dyn(x).view(b, t, n, self.num_heads, self.head_dim)
        hd = hd.permute(0, 1, 3, 2, 4)
        out_dyn = a_dyn.unsqueeze(2) @ hd  # shared graph across heads
        # --- Eq. 10: per-head sum, ReLU, concat heads ---
        out = F.relu(out_adj + out_dyn)
        return out.permute(0, 1, 3, 2, 4).reshape(b, t, n, -1)


class FeedForward(nn.Module):
    def __init__(self, d_model, hidden_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, x):
        return self.net(x)


class MSSTDLEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, num_nodes, adp_emb_dim,
                 threshold, feed_forward_dim, dropout, adj_mask):
        super().__init__()
        self.temporal_attn = TemporalAttention(d_model, num_heads, dropout)
        self.dagat = DAGAT(d_model, num_heads, num_nodes, adp_emb_dim,
                           threshold, dropout, adj_mask)
        self.ffn = FeedForward(d_model, feed_forward_dim, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.ln1(x + self.dropout(self.temporal_attn(x, x, x)))
        x = self.ln2(x + self.dropout(self.dagat(x)))
        x = self.ln3(x + self.dropout(self.ffn(x)))
        return x


class MSSTDLDecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, num_nodes, adp_emb_dim,
                 threshold, feed_forward_dim, dropout, adj_mask):
        super().__init__()
        self.self_attn = TemporalAttention(d_model, num_heads, dropout,
                                           causal=True)
        self.cross_attn = TemporalAttention(d_model, num_heads, dropout)
        self.dagat = DAGAT(d_model, num_heads, num_nodes, adp_emb_dim,
                           threshold, dropout, adj_mask)
        self.ffn = FeedForward(d_model, feed_forward_dim, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)
        self.ln4 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out):
        x = self.ln1(x + self.dropout(self.self_attn(x, x, x)))
        x = self.ln2(x + self.dropout(self.cross_attn(x, enc_out, enc_out)))
        x = self.ln3(x + self.dropout(self.dagat(x)))
        x = self.ln4(x + self.dropout(self.ffn(x)))
        return x


class DyAdapTransformer(AbstractTrafficStateModel):
    def __init__(self, config, data_feature):
        super().__init__(config, data_feature)
        self._logger = getLogger()
        self.device = config.get('device', torch.device('cpu'))
        self._scaler = self.data_feature.get('scaler')
        self.num_nodes = self.data_feature.get('num_nodes')
        adj_mx = self.data_feature.get('adj_mx')

        self.input_window = config.get('input_window', 12)
        self.output_window = config.get('output_window', 12)
        self.input_dim = config.get('input_dim', 1)
        self.output_dim = config.get('output_dim', 1)
        self.add_time_in_day = config.get('add_time_in_day', True)
        self.add_day_in_week = config.get('add_day_in_week', True)

        d_model = config.get('d_model', 64)
        num_heads = config.get('num_heads', 8)
        num_layers = config.get('num_layers', 4)
        feed_forward_dim = config.get('feed_forward_dim', 256)
        dropout = config.get('dropout', 0.1)
        adp_emb_dim = config.get('adp_emb_dim', 10)
        threshold = config.get('graph_threshold', 0.1)
        peak_hours = config.get('peak_hours', [[7, 10], [16, 19]])
        self.d_model = d_model

        # spatial position embedding (random walk + skip-gram, cached)
        spe_dim = config.get('spe_dim', 64)
        spe = self._load_or_train_spe(config, adj_mx, spe_dim)
        self.register_buffer('spe_table', torch.from_numpy(spe))
        self.spe_proj = nn.Linear(spe_dim, d_model)

        max_len = self.input_window + self.output_window
        self.tpe = TemporalPositionEmbedding(d_model, max_len, peak_hours)
        self.tsme = nn.Linear(self.input_dim, d_model)
        self.fuse = nn.Linear(d_model, d_model)

        adj_mask = torch.from_numpy(
            ((np.asarray(adj_mx) > 0) | np.eye(self.num_nodes, dtype=bool)))
        self.encoder = nn.ModuleList([
            MSSTDLEncoderLayer(d_model, num_heads, self.num_nodes,
                               adp_emb_dim, threshold, feed_forward_dim,
                               dropout, adj_mask.clone())
            for _ in range(num_layers)])
        self.decoder = nn.ModuleList([
            MSSTDLDecoderLayer(d_model, num_heads, self.num_nodes,
                               adp_emb_dim, threshold, feed_forward_dim,
                               dropout, adj_mask.clone())
            for _ in range(num_layers)])
        self.output_proj = nn.Linear(d_model, self.output_dim)

    def _load_or_train_spe(self, config, adj_mx, spe_dim):
        dataset = config.get('dataset', 'unknown')
        cache_dir = './libcity/cache'
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(
            cache_dir, 'dyadap_spe_{}_{}_{}.npy'.format(
                dataset, self.num_nodes, spe_dim))
        if os.path.exists(cache_path):
            self._logger.info(
                'DyAdapTransformer: loading cached SPE from ' + cache_path)
            return np.load(cache_path)
        funsim = None
        funsim_path = config.get('funsim_path', None)
        if funsim_path and os.path.exists(funsim_path):
            funsim = np.load(funsim_path)
            self._logger.info(
                'DyAdapTransformer: using functional similarity from '
                + funsim_path)
        spe = _random_walk_skipgram_embeddings(
            adj_mx, spe_dim,
            num_walks=config.get('rw_walks_per_node', 10),
            walk_len=config.get('rw_walk_length', 40),
            window=config.get('rw_window', 5),
            epochs=config.get('spe_epochs', 5),
            seed=config.get('seed', 42),
            logger=self._logger, funsim=funsim)
        np.save(cache_path, spe)
        return spe

    def _split_features(self, t):
        # t: (B, T, N, F) -> values, tod, dow
        values = t[..., :self.input_dim]
        zeros = torch.zeros_like(t[..., 0])
        tod = t[..., self.input_dim] if self.add_time_in_day else zeros
        dow_idx = self.input_dim + (1 if self.add_time_in_day else 0)
        dow = t[..., dow_idx] if self.add_day_in_week else zeros
        return values, tod, dow

    def _embed(self, values, tod, dow, pos_offset):
        # Input = Linear(TPE + SPE + TSME)
        tpe = self.tpe(tod, dow, pos_offset)
        spe = self.spe_proj(self.spe_table).view(1, 1, self.num_nodes, -1)
        tsme = self.tsme(values)
        return self.fuse(tpe + spe + tsme)

    def _encode(self, x):
        values, tod, dow = self._split_features(x)
        h = self._embed(values, tod, dow, pos_offset=0)
        for layer in self.encoder:
            h = layer(h)
        return h

    def _decode(self, dec_values, dec_tod, dec_dow, enc_out):
        h = self._embed(dec_values, dec_tod, dec_dow,
                        pos_offset=self.input_window)
        for layer in self.decoder:
            h = layer(h, enc_out)
        return self.output_proj(h)

    def _decoder_time_features(self, x, y):
        # decoder input at step k is the traffic value of step k-1, so its
        # calendar features are shifted accordingly (start token = last
        # encoder slice). Calendar features of y are known at inference.
        _, x_tod, x_dow = self._split_features(x)
        _, y_tod, y_dow = self._split_features(y)
        dec_tod = torch.cat([x_tod[:, -1:], y_tod[:, :-1]], dim=1)
        dec_dow = torch.cat([x_dow[:, -1:], y_dow[:, :-1]], dim=1)
        return dec_tod, dec_dow

    def forward(self, batch):
        # teacher forcing (training): decoder sees shifted ground truth
        x, y = batch['X'], batch['y']
        enc_out = self._encode(x)
        x_values, _, _ = self._split_features(x)
        y_values = y[..., :self.input_dim]
        dec_values = torch.cat([x_values[:, -1:], y_values[:, :-1]], dim=1)
        dec_tod, dec_dow = self._decoder_time_features(x, y)
        return self._decode(dec_values, dec_tod, dec_dow, enc_out)

    def predict(self, batch):
        # autoregressive generation
        x, y = batch['X'], batch['y']
        enc_out = self._encode(x)
        x_values, _, _ = self._split_features(x)
        dec_tod, dec_dow = self._decoder_time_features(x, y)
        dec_values = x_values[:, -1:]
        out = None
        for step in range(self.output_window):
            out = self._decode(dec_values,
                               dec_tod[:, :step + 1],
                               dec_dow[:, :step + 1], enc_out)
            if step + 1 < self.output_window:
                next_in = out[:, -1:]
                if self.input_dim > self.output_dim:
                    pad = torch.zeros(
                        *next_in.shape[:-1],
                        self.input_dim - self.output_dim,
                        device=next_in.device)
                    next_in = torch.cat([next_in, pad], dim=-1)
                dec_values = torch.cat([dec_values, next_in], dim=1)
        return out

    def calculate_loss(self, batch):
        y_true = batch['y']
        y_predicted = self.forward(batch)
        y_true = self._scaler.inverse_transform(y_true[..., :self.output_dim])
        y_predicted = self._scaler.inverse_transform(
            y_predicted[..., :self.output_dim])
        return loss.masked_mae_torch(y_predicted, y_true, null_val=0.0)
