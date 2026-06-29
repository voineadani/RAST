from logging import getLogger
import numbers
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from torch.nn.utils import weight_norm

from libcity.model import loss
from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel


# ---------------------------------------------------------------------------
# Layers (adapted from BiaTCGNet_layer.py; device-agnostic via register_buffer)
# ---------------------------------------------------------------------------

class _getweight(nn.Module):
    def __init__(self, inputsize):
        super().__init__()
        self.mlp = nn.Linear(inputsize, 10)
        self.mlp_input = nn.Linear(24, 10)
        self.mlp_theta = nn.Linear(24, 10)
        self.dimendefrom = nn.Conv2d(10, 1, (1, 1))
        self.embedding_1 = nn.Linear(10, 10)
        self.embedding_2 = nn.Linear(10, 10)

    def forward(self, mask, x, theta):
        mp = self.mlp(mask)
        ip = self.mlp_input(x)
        tp = self.mlp_theta(theta)
        mi = torch.cat([mp, ip, tp], dim=1)
        mi = self.dimendefrom(mi)
        mq = self.embedding_1(mi)
        mk = self.embedding_2(mi)
        mw = torch.matmul(mq, mk.transpose(2, 3))
        return torch.sigmoid(mw / torch.sqrt(torch.tensor(10.0)))


class _nconv(nn.Module):
    def __init__(self, inputsize, num_nodes, input_len, pred_len):
        super().__init__()
        self.num_nodes = num_nodes
        self.inputsize = inputsize
        self.mlp = nn.Linear(inputsize, 10)
        # _getweight is instantiated to carry its parameters but is never called
        # in the forward pass (matches original code behaviour)
        self._gw = _getweight(input_len)
        self.alpha1 = nn.Parameter(torch.zeros(num_nodes, num_nodes))
        self.alpha2 = nn.Parameter(torch.zeros(num_nodes, num_nodes))
        self.register_buffer(
            'triu_matrix',
            torch.from_numpy(np.triu(np.ones((num_nodes, num_nodes)), 1)).float())
        self.register_buffer(
            'tril_matrix',
            torch.from_numpy(np.tril(np.ones((num_nodes, num_nodes)), 1)).float())

    def forward(self, x, A, mask, k):
        B, C1, N, T = mask.shape
        B, C, N, T = x.shape  # noqa: F841 — unpacking mirrors original
        mp = self.mlp(mask.float())                         # (B, C1, N, 10)
        mw = torch.matmul(mp, mp.transpose(-2, -1))         # (B, C1, N, N)
        mw = (mw
              + 0.001 * self.triu_matrix * self.alpha1.triu()
              + 0.001 * self.tril_matrix * self.alpha2.tril())
        mw = torch.sigmoid(mw / torch.sqrt(torch.tensor(10.0, device=x.device)))
        A = A.unsqueeze(0).unsqueeze(0) + 0.002 * mw        # (B, C1, N, N)

        _, topk_A = torch.topk(A, k=5, dim=-1, largest=True)
        topk_A = topk_A.unsqueeze(-1).expand(-1, C1, -1, -1, self.inputsize)
        mask = mask.unsqueeze(2).expand(-1, C1, self.num_nodes, -1, -1)
        mask_sel = mask.gather(3, topk_A)
        mask, _ = torch.max(mask_sel, dim=-2)

        x = torch.einsum('ncwl,nbvw->ncvl', (x, A))
        return x.contiguous(), mask


class _linear(nn.Module):
    def __init__(self, c_in, c_out, bias=True):
        super().__init__()
        self.mlp = nn.Conv2d(c_in, c_out, kernel_size=(1, 1), bias=bias)

    def forward(self, x):
        return self.mlp(x)


class _mixprop(nn.Module):
    def __init__(self, c_in, c_out, gdep, dropout, alpha,
                 inputsize, num_nodes, input_len, pred_len):
        super().__init__()
        self.nconv = _nconv(inputsize, num_nodes, input_len, pred_len)
        self.mlp = _linear((gdep + 1) * c_in, c_out)
        self.gdep = gdep
        self.dropout = dropout
        self.alpha = alpha

    def forward(self, x, adj, mask, k, flag=0):
        adj = adj + torch.eye(adj.size(0), device=x.device)
        d = adj.sum(1)
        h = x
        out = [h]
        a = adj / d.view(-1, 1)
        for _ in range(self.gdep):
            state, mask = self.nconv(h, a, mask, k)
            h = self.alpha * x + (1 - self.alpha) * state
            out.append(h)
        ho = torch.cat(out, dim=1)
        return self.mlp(ho), mask


class _dilated_inception(nn.Module):
    def __init__(self, cin, cout, kernel_set, dilation_factor=1):
        super().__init__()
        self.kernel_set = kernel_set
        cout_per = int(cout / len(kernel_set))
        self.tconv = nn.ModuleList([
            weight_norm(nn.Conv2d(cin, cout_per, (1, k), dilation=(1, dilation_factor)))
            for k in kernel_set])
        self.mconv = nn.ModuleList([
            nn.Conv2d(1, 1, (1, k), dilation=(1, dilation_factor))
            for k in kernel_set])

    def forward(self, inp, mask):
        mask1 = mask[:, :1, :, :]
        xs, ms = [], []
        for i in range(len(self.kernel_set)):
            fx = self.tconv[i](inp)
            mw = self.mconv[i](mask1)
            xs.append(fx * mw)
            ms.append(mw)
        # align to shortest time axis
        min_t = xs[-1].size(3)
        xs = [v[..., -min_t:] for v in xs]
        ms = [v[..., -min_t:] for v in ms]
        x_out = torch.cat(xs, dim=1)
        m_out, _ = torch.max(torch.cat(ms, dim=1), dim=1, keepdim=True)
        return x_out, m_out


class _graph_constructor(nn.Module):
    def __init__(self, nnodes, k, dim, alpha=3):
        super().__init__()
        self.emb1 = nn.Embedding(nnodes, dim)
        self.emb2 = nn.Embedding(nnodes, dim)
        self.lin1 = nn.Linear(dim, dim)
        self.lin2 = nn.Linear(dim, dim)
        self.alpha = alpha

    def forward(self, idx):
        v1 = torch.tanh(self.alpha * self.lin1(self.emb1(idx)))
        v2 = torch.tanh(self.alpha * self.lin2(self.emb2(idx)))
        a = torch.mm(v1, v2.t()) - torch.mm(v2, v1.t())
        return F.relu(torch.tanh(self.alpha * a))


class _LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(*normalized_shape))
            self.bias = nn.Parameter(torch.zeros(*normalized_shape))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, inp, idx):
        if self.elementwise_affine:
            return F.layer_norm(inp, tuple(inp.shape[1:]),
                                self.weight[:, idx, :], self.bias[:, idx, :], self.eps)
        return F.layer_norm(inp, tuple(inp.shape[1:]), self.weight, self.bias, self.eps)


# ---------------------------------------------------------------------------
# Core model (_BiaTCGNet)
# ---------------------------------------------------------------------------

class _BiaTCGNet(nn.Module):
    def __init__(self, num_nodes, kernel_set, gcn_depth=2,
                 dropout=0.3, subgraph_size=5, node_dim=40,
                 dilation_exponential=1, conv_channels=32, residual_channels=32,
                 skip_channels=64, end_channels=128,
                 seq_length=12, in_dim=1, out_len=12, out_dim=1,
                 layers=2, propalpha=0.05, tanhalpha=3,
                 layer_norm_affline=True):
        super().__init__()
        self.num_nodes = num_nodes
        self.kernel_set = kernel_set
        self.dropout = dropout
        self.output_dim = out_dim
        self.seq_length = seq_length
        self.layers = layers

        self.start_conv = nn.Conv2d(in_dim, residual_channels, (1, 1))
        self.gc = _graph_constructor(num_nodes, subgraph_size, node_dim, alpha=tanhalpha)

        kernel_size = kernel_set[-1]
        if dilation_exponential > 1:
            self.receptive_field = int(
                1 + (kernel_size - 1) * (dilation_exponential ** layers - 1)
                / (dilation_exponential - 1))
        else:
            self.receptive_field = layers * (kernel_size - 1) + 1

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.gconv1 = nn.ModuleList()
        self.gconv2 = nn.ModuleList()
        self.norm = nn.ModuleList()

        rf_size_i = 1  # i=0 branch
        new_dilation = 1
        dilationsize = []
        for j in range(1, layers + 1):
            rf_size_j = rf_size_i + j * (kernel_size - 1)
            remaining = seq_length - (kernel_size - 1) * j
            assert remaining > 0, (
                f'BiTGraph: seq_length={seq_length} too short for '
                f'kernel_size={kernel_size}, layers={layers}. '
                f'Reduce num_layers or use a smaller kernel_set.')
            dilationsize.append(remaining)

            self.filter_convs.append(
                _dilated_inception(residual_channels, conv_channels, kernel_set, new_dilation))
            self.gate_convs.append(
                _dilated_inception(residual_channels, conv_channels, kernel_set, new_dilation))

            if seq_length > self.receptive_field:
                skip_k = seq_length - rf_size_j + 1
            else:
                skip_k = self.receptive_field - rf_size_j + 1
            self.skip_convs.append(
                nn.Conv2d(conv_channels, skip_channels, (1, skip_k)))

            self.gconv1.append(_mixprop(
                conv_channels, residual_channels, gcn_depth, dropout, propalpha,
                dilationsize[j - 1], num_nodes, seq_length, out_len))
            self.gconv2.append(_mixprop(
                conv_channels, residual_channels, gcn_depth, dropout, propalpha,
                dilationsize[j - 1], num_nodes, seq_length, out_len))

            norm_t = (seq_length - rf_size_j + 1
                      if seq_length > self.receptive_field
                      else self.receptive_field - rf_size_j + 1)
            self.norm.append(_LayerNorm(
                (residual_channels, num_nodes, norm_t),
                elementwise_affine=layer_norm_affline))

            new_dilation *= dilation_exponential

        self.end_conv_1 = weight_norm(
            nn.Conv2d(skip_channels, end_channels, (1, 1), bias=True))
        self.end_conv_2 = weight_norm(
            nn.Conv2d(end_channels, out_len * out_dim, (1, 1), bias=True))

        if seq_length > self.receptive_field:
            self.skip0 = weight_norm(
                nn.Conv2d(in_dim, skip_channels, (1, seq_length), bias=True))
            self.skipE = weight_norm(
                nn.Conv2d(residual_channels, skip_channels,
                          (1, seq_length - self.receptive_field + 1), bias=True))
        else:
            self.skip0 = weight_norm(
                nn.Conv2d(in_dim, skip_channels, (1, self.receptive_field), bias=True))
            self.skipE = weight_norm(
                nn.Conv2d(residual_channels, skip_channels, (1, 1), bias=True))

        self.register_buffer('idx', torch.arange(num_nodes))

    def forward(self, inp, mask):
        # inp, mask: (B, T, N, F) → transpose to (B, F, N, T)
        inp = inp.transpose(1, 3)
        mask = mask.transpose(1, 3).float()
        inp = inp * mask

        if self.seq_length < self.receptive_field:
            inp = F.pad(inp, (self.receptive_field - self.seq_length, 0, 0, 0))

        adp = self.gc(self.idx)
        x = self.start_conv(inp)
        skip = self.skip0(F.dropout(inp, self.dropout, training=self.training))

        for i in range(self.layers):
            residual = x
            filt, mf = self.filter_convs[i](x, mask)
            gate, _  = self.gate_convs[i](x, mask)
            x = torch.tanh(filt) * torch.sigmoid(gate)
            x = F.dropout(x, self.dropout, training=self.training)
            skip = self.skip_convs[i](x) + skip

            s1, mask = self.gconv1[i](x, adp, mf, 0)
            s2, _    = self.gconv2[i](x, adp.t(), mf, 0)
            x = s1 + s2

            x = x + residual[:, :, :, -x.size(3):]
            x = self.norm[i](x, self.idx)

        x = F.relu(self.skipE(x) + skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)                          # (B, out_len*out_dim, N, 1)

        B, _, N, _ = x.shape
        x = x.reshape(B, -1, self.output_dim, N)
        x = x.permute(0, 1, 3, 2)                      # (B, out_len, N, out_dim)
        return x


# ---------------------------------------------------------------------------
# LibCity wrapper
# ---------------------------------------------------------------------------

class BiTGraph(AbstractTrafficStateModel):
    """
    BiTGraph (BiaTCGNet) adapted for LibCity.

    Original: https://github.com/chenxiaodanhit/BiTGraph  (ICLR 2024)

    For fair comparison with other models, we train on complete data and pass
    a fully-valid mask (all ones) at both train and test time so the model
    receives no explicit missingness signal.
    """

    def __init__(self, config, data_feature):
        super().__init__(config, data_feature)
        self._logger = getLogger()
        self.device = config.get('device', torch.device('cpu'))

        num_nodes = data_feature.get('num_nodes')
        self._scaler = data_feature.get('scaler')

        in_steps  = config.get('input_window',  12)
        out_steps = config.get('output_window', 12)
        self.output_dim = config.get('output_dim', 1)
        self.aug_prob = config.get('aug_prob', 0.0)
        self.aug_rates = config.get('aug_rates', [0.1, 0.2, 0.4])
        self.aug_block_ratio = config.get('aug_block_ratio', 0.5)
        self.aug_min_block = config.get('aug_min_block', 2)

        self._net = _BiaTCGNet(
            num_nodes=num_nodes,
            kernel_set=config.get('kernel_set',     [2, 3, 4, 5]),
            gcn_depth=config.get('gcn_depth',        2),
            dropout=config.get('dropout',            0.3),
            subgraph_size=config.get('subgraph_size', 5),
            node_dim=config.get('node_dim',          40),
            dilation_exponential=config.get('dilation_exponential', 1),
            conv_channels=config.get('conv_channels',       32),
            residual_channels=config.get('residual_channels', 32),
            skip_channels=config.get('skip_channels',       64),
            end_channels=config.get('end_channels',        128),
            seq_length=in_steps,
            in_dim=1,
            out_len=out_steps,
            out_dim=self.output_dim,
            layers=config.get('num_layers', 2),
            propalpha=config.get('propalpha', 0.05),
            tanhalpha=config.get('tanhalpha', 3),
        )

    def _ones_mask(self, x):
        return torch.ones(x.shape[0], x.shape[1], x.shape[2], 1, device=x.device)

    def forward(self, x):
        return self._net(x, self._ones_mask(x))

    def predict(self, batch):
        return self.forward(batch['X'])

    def calculate_loss(self, batch):
        if self.training and self.aug_prob > 0 and float(torch.rand(1)) < self.aug_prob:
            from libcity.utils.missingness import augment_channel0_missingness
            batch['X'] = augment_channel0_missingness(
                batch['X'], self.output_dim, self.aug_rates,
                self.aug_block_ratio, self.aug_min_block)
        y_true = batch['y']
        y_pred = self.predict(batch)
        y_true = self._scaler.inverse_transform(y_true[..., :self.output_dim])
        y_pred = self._scaler.inverse_transform(y_pred[..., :self.output_dim])
        return loss.masked_mae_torch(y_pred, y_true, null_val=0.0)
