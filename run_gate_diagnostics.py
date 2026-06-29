"""Gate-behaviour diagnostics for RAST (reviewer request).

Loads a trained RAST checkpoint and, under test-time missingness, records the
mask-conditioned spatial gate values from every GatedSpatialLayer, then reports
how the gate responds to the quantities it is conditioned on:

  * missingness rate           (0, 10, 20, 40%)
  * node observed status        (own mask: 1 = real reading, 0 = imputed)
  * neighbourhood observed frac (adj_norm @ mask, normalised to [0,1])
  * encoder layer               (l = 1..L; the gate is encoder-side, so there is
                                 no per-forecast-horizon gate -- see README note)
  * dataset                     (run once per dataset)

This directly tests the mechanistic claim that the gate "closes" (g -> 0,
suppressing spatial aggregation) when a node's neighbourhood is unreliable.
The corruption + observed-mask construction mirror the executor's evaluation
path exactly (traffic_state_executor.evaluate), so the gate readings correspond
to the same inputs that produce the reported robustness numbers.

Output: gate_diagnostics_<dataset>.csv  (binned curves) and a printed summary.

Usage:
    python run_gate_diagnostics.py --dataset METR_LA --config_file rast_improved \
        --missing_type sensor_block --missing_seed 42 --rates 0,0.1,0.2,0.4
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from libcity.config import ConfigParser
from libcity.data import get_dataset
from libcity.utils import get_executor, get_model, get_logger, set_random_seed
from libcity.utils.missingness import apply_missingness
from run_missing_eval import find_checkpoint, _load_checkpoint

N_BINS = 10  # neighbourhood-observed-fraction bins over [0, 1]


def _accumulate(acc, rate, layer_idx, g, own_mask, nbr_observed, row_sums):
    """Add one layer's recorded forward pass into the running accumulator.

    acc key: (rate, layer_idx, own_observed in {0,1}, nbr_bin in 0..N_BINS-1)
    acc val: [sum_g_gcn, sum_g_attn, count]
    """
    g_gcn = g[..., 0].reshape(-1).numpy()
    g_attn = g[..., 1].reshape(-1).numpy()
    own = own_mask[..., 0].reshape(-1).numpy()                  # 1 real, 0 imputed
    nbr = nbr_observed[..., 0]                                   # (B, T, N)
    frac = (nbr / row_sums.view(1, 1, -1)).reshape(-1).numpy()   # -> [0, 1]
    frac = np.clip(frac, 0.0, 1.0)
    own_bin = (own >= 0.5).astype(np.int64)
    nbr_bin = np.clip((frac * N_BINS).astype(np.int64), 0, N_BINS - 1)

    for ob in (0, 1):
        sel = own_bin == ob
        if not sel.any():
            continue
        gb, ab, nb = g_gcn[sel], g_attn[sel], nbr_bin[sel]
        for b in range(N_BINS):
            m = nb == b
            c = int(m.sum())
            if c == 0:
                continue
            key = (rate, layer_idx, ob, b)
            slot = acc.setdefault(key, [0.0, 0.0, 0])
            slot[0] += float(gb[m].sum())
            slot[1] += float(ab[m].sum())
            slot[2] += c


def main():
    ap = argparse.ArgumentParser(description='RAST gate-behaviour diagnostics.')
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--config_file', default='rast_improved',
                    help='Root override JSON (without .json) needed to rebuild '
                         'the mask-aware architecture so the checkpoint loads.')
    ap.add_argument('--exp_id', default=None,
                    help='Pin checkpoint discovery to a specific exp dir.')
    ap.add_argument('--missing_type', default='sensor_block',
                    choices=['random_point', 'sensor_block'])
    ap.add_argument('--missing_seed', type=int, default=42)
    ap.add_argument('--rates', default='0,0.1,0.2,0.4',
                    help='Comma-separated missingness rates; 0 = clean anchor.')
    ap.add_argument('--max_batches', type=int, default=0,
                    help='Cap test batches per rate (0 = all). Useful for a fast probe.')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    rates = [float(r) for r in args.rates.split(',') if r.strip() != '']

    ckpt_path, exp_id, fmt = find_checkpoint('RAST', args.dataset,
                                             exp_id=args.exp_id)
    print(f'[gate-diag] checkpoint : {ckpt_path}')
    print(f'[gate-diag] exp_id     : {exp_id}')

    try:
        exp_id_int = int(exp_id)
    except ValueError:
        exp_id_int = exp_id

    other_args = {
        'exp_id': exp_id_int, 'train': False,
        'missing_type': args.missing_type, 'missing_rate': rates[0],
        'missing_seed': args.missing_seed,
    }
    config = ConfigParser('traffic_state_pred', 'RAST', args.dataset,
                          config_file=args.config_file, saved_model=False,
                          train=False, other_args=other_args)
    config['exp_id'] = exp_id_int

    logger = get_logger(config)
    set_random_seed(config.get('seed', 0))

    dataset_obj = get_dataset(config)
    _, _, test_data = dataset_obj.get_data()
    data_feature = dataset_obj.get_data_feature()

    model = get_model(config, data_feature)
    executor = get_executor(config, model, data_feature)
    _load_checkpoint(executor, ckpt_path, fmt)
    logger.info(f'Loaded checkpoint: {ckpt_path}')

    net = executor.model
    if getattr(net, 'spatial_layers', None) is None:
        raise SystemExit('Model has no spatial_layers (use_spatial/use_gate off); '
                         'gate diagnostics require the full RAST architecture.')
    if not getattr(net, 'use_mask', False):
        raise SystemExit('Checkpoint was trained with use_mask=False; the gate is '
                         'not mask-conditioned, so neighbourhood diagnostics are '
                         'undefined. Use the mask-aware RAST checkpoint.')

    device = executor.device
    output_dim = executor.output_dim
    # neighbourhood normaliser: adj_norm @ 1 (row sums) = the all-observed value
    row_sums = net.spatial_layers[0].adj_norm.sum(dim=1).detach().to('cpu')  # (N,)
    row_sums = row_sums.clamp_min(1e-6)

    acc = {}
    net.eval()
    for rate in rates:
        executor.missing_type = args.missing_type
        executor.missing_rate = rate
        # reseed so each rate reproduces an independent run's mask placement
        executor.missing_generator.manual_seed(args.missing_seed)
        for lyr in net.spatial_layers:
            lyr.record = True

        with torch.no_grad():
            for bi, batch in enumerate(test_data):
                if args.max_batches and bi >= args.max_batches:
                    break
                batch.to_tensor(device)
                if args.missing_type != 'none' and rate > 0:
                    wants_mask = getattr(net, 'wants_missing_mask', False)
                    traffic, miss_mask = apply_missingness(
                        batch['X'][..., :output_dim], args.missing_type,
                        rate, executor.missing_generator, return_mask=True)
                    if batch['X'].shape[-1] > output_dim:
                        batch['X'] = torch.cat(
                            [traffic, batch['X'][..., output_dim:]], dim=-1)
                    else:
                        batch['X'] = traffic
                    if wants_mask:
                        observed = (~miss_mask).to(batch['X'].dtype)
                        batch['X'] = torch.cat([batch['X'], observed], dim=-1)
                net.predict(batch)
                for li, lyr in enumerate(net.spatial_layers):
                    rec = lyr.last_gate
                    if rec is None or rec['own_mask'] is None:
                        continue
                    _accumulate(acc, rate, li, rec['g'], rec['own_mask'],
                                rec['nbr_observed'], row_sums)
        for lyr in net.spatial_layers:
            lyr.record = False
            lyr.last_gate = None
        print(f'[gate-diag] rate {rate:.2f} done')

    # ---- assemble binned table -------------------------------------------
    rows = []
    for (rate, li, ob, b), (sg, sa, c) in sorted(acc.items()):
        rows.append({
            'dataset': args.dataset, 'missing_type': args.missing_type,
            'rate': rate, 'layer': li + 1, 'own_observed': ob,
            'nbr_frac_bin_mid': (b + 0.5) / N_BINS,
            'g_gcn_mean': sg / c, 'g_attn_mean': sa / c,
            'g_spatial_mean': 0.5 * (sg + sa) / c, 'count': c,
        })
    df = pd.DataFrame(rows)
    out = args.out or f'gate_diagnostics_{args.dataset}.csv'
    df.to_csv(out, index=False)
    print(f'\n[gate-diag] wrote {out}  ({len(df)} bins)')

    # ---- headline summary -------------------------------------------------
    if not df.empty:
        print('\n=== gate vs neighbourhood observed fraction (all layers pooled) ===')
        print('mean spatial-gate weight; lower = gate "closes" (suppresses aggregation)')
        piv = (df.groupby(['rate', 'own_observed', 'nbr_frac_bin_mid'])
                 .apply(lambda d: np.average(d['g_spatial_mean'], weights=d['count']))
                 .reset_index(name='g_spatial'))
        for rate in rates:
            sub = piv[piv['rate'] == rate]
            if sub.empty:
                continue
            print(f'\n-- rate {rate:.2f} --')
            for ob in (1, 0):
                s = sub[sub['own_observed'] == ob].sort_values('nbr_frac_bin_mid')
                if s.empty:
                    continue
                pairs = '  '.join(f'{fr:.2f}:{g:.3f}' for fr, g in
                                  zip(s['nbr_frac_bin_mid'], s['g_spatial']))
                lo = s.iloc[0]['g_spatial']
                hi = s.iloc[-1]['g_spatial']
                tag = 'CLOSES as nbr unreliable' if lo < hi - 0.02 else 'flat/insensitive'
                print(f'  own={"obs" if ob else "imp"} | nbrfrac:g  {pairs}   [{tag}]')


if __name__ == '__main__':
    main()
