"""
Missing-data robustness evaluation for LibCity traffic forecasting models.

Loads a trained checkpoint, injects test-time missingness into the input
window only, evaluates using the standard LibCity evaluator, and saves
per-horizon results to CSV.

Usage:
    python run_missing_eval.py --task traffic_state_pred --model GWNET \
        --dataset METR_LA --missing_type random_point --missing_rate 0.2 \
        --missing_seed 42

    # Zero-rate sanity check (should reproduce complete-data baseline):
    python run_missing_eval.py --task traffic_state_pred --model GWNET \
        --dataset METR_LA --missing_type random_point --missing_rate 0.0 \
        --missing_seed 42
"""

import os
import glob
import argparse
import random

import pandas as pd
import torch

from libcity.config import ConfigParser
from libcity.data import get_dataset
from libcity.utils import get_executor, get_model, get_logger, ensure_dir, set_random_seed


# ---------------------------------------------------------------------------
# Checkpoint discovery
# ---------------------------------------------------------------------------

def find_checkpoint(model, dataset, base_dir='./libcity/cache', exp_id=None):
    """
    Return (checkpoint_path, exp_id, format) for the most recently modified
    checkpoint that matches model+dataset.

    Priority:
      1. {model}_{dataset}.m   — end-of-training save (load_model)
      2. {model}_{dataset}_epoch*.tar  — per-epoch saves (load_model_with_epoch)

    If ``exp_id`` is given, the search is restricted to that single exp dir,
    bypassing the most-recently-modified heuristic. Use this when multiple
    checkpoints for the same model+dataset coexist (e.g. baseline vs improved
    RAST) and you must pin a specific one.
    """
    def _exp_id_from_path(p):
        # path shape: .../libcity/cache/<exp_id>/model_cache/filename
        parts = p.replace('\\', '/').split('/')
        try:
            idx = next(i for i, s in enumerate(parts) if s == 'cache')
            return parts[idx + 1]
        except StopIteration:
            raise ValueError(f'Cannot extract exp_id from path: {p}')

    # Normalise base_dir for glob
    base_dir = base_dir.rstrip('/\\')
    exp_glob = str(exp_id) if exp_id is not None else '*'

    m_pattern = os.path.join(base_dir, exp_glob, 'model_cache', f'{model}_{dataset}.m')
    m_files = glob.glob(m_pattern)
    if m_files:
        best = max(m_files, key=os.path.getmtime)
        return best, _exp_id_from_path(best), 'm'

    tar_pattern = os.path.join(base_dir, exp_glob, 'model_cache',
                               f'{model}_{dataset}_epoch*.tar')
    tar_files = glob.glob(tar_pattern)
    if tar_files:
        best = max(tar_files, key=os.path.getmtime)
        return best, _exp_id_from_path(best), 'tar'

    raise FileNotFoundError(
        f'No checkpoint found for model={model}, dataset={dataset} under {base_dir}.\n'
        f'Train the model first with:\n'
        f'  python run_model.py --task traffic_state_pred '
        f'--model {model} --dataset {dataset}'
    )


def _load_checkpoint(executor, checkpoint_path, fmt):
    if fmt == 'm':
        executor.load_model(checkpoint_path)
    elif fmt == 'tar':
        ckpt = torch.load(checkpoint_path, map_location='cpu')
        executor.model.load_state_dict(ckpt['model_state_dict'])
        executor.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    else:
        raise ValueError(f'Unknown checkpoint format: {fmt!r}')


# ---------------------------------------------------------------------------
# Result formatting
# ---------------------------------------------------------------------------

_METRICS = ['masked_MAE', 'masked_RMSE', 'masked_MAPE']


def _result_to_rows(result, model, dataset, missing_type, missing_rate, seed):
    """
    Convert the DataFrame returned by executor.evaluate() to a list of dicts,
    one per horizon.
    """
    rows = []
    if not isinstance(result, pd.DataFrame) or result.empty:
        return rows
    for h in result.index:
        row = {
            'dataset': dataset,
            'model': model,
            'missing_type': missing_type,
            'missing_rate': missing_rate,
            'seed': seed,
            'horizon': int(h),
        }
        for m in _METRICS:
            row[m] = float(result.loc[h, m]) if m in result.columns else float('nan')
        rows.append(row)
    return rows


def _add_degradation(rows, baseline_df):
    """Append *_degradation_pct columns using the provided baseline DataFrame."""
    for row in rows:
        match = baseline_df[
            (baseline_df['model'] == row['model']) &
            (baseline_df['horizon'] == row['horizon'])
        ]
        if match.empty:
            continue
        b = match.iloc[0]
        for m in _METRICS:
            base_val = b.get(m, None)
            if base_val is not None and float(base_val) != 0:
                row[f'{m}_degradation_pct'] = (
                    100.0 * (row[m] - float(base_val)) / float(base_val)
                )
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Evaluate a trained LibCity model under test-time missingness.')
    parser.add_argument('--task', default='traffic_state_pred')
    parser.add_argument('--model', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--missing_type', default='random_point',
                        choices=['random_point', 'sensor_block', 'none'])
    parser.add_argument('--missing_rate', type=float, default=0.2)
    parser.add_argument('--missing_seed', type=int, default=42)
    parser.add_argument('--config_file', default=None,
                        help='Optional root-level override JSON (without .json), '
                             'e.g. rast_improved. Required to rebuild a model '
                             'whose architecture depends on extra config keys '
                             '(e.g. RAST use_mask), so the checkpoint loads.')
    parser.add_argument('--exp_id', default=None,
                        help='Pin checkpoint discovery to a specific exp dir, '
                             'bypassing the most-recently-modified heuristic. '
                             'Needed when baseline and improved checkpoints for '
                             'the same model+dataset coexist.')
    parser.add_argument('--baseline_csv', default=None,
                        help='Path to a baseline summary CSV with columns '
                             '[model, horizon, masked_MAE, masked_RMSE, masked_MAPE] '
                             'for computing degradation percentages.')
    args = parser.parse_args()

    # -- Discover checkpoint ------------------------------------------------
    ckpt_path, exp_id, fmt = find_checkpoint(args.model, args.dataset,
                                             exp_id=args.exp_id)
    print(f'[run_missing_eval] checkpoint : {ckpt_path}')
    print(f'[run_missing_eval] exp_id     : {exp_id}')
    print(f'[run_missing_eval] format     : {fmt}')

    # -- Build config -------------------------------------------------------
    # Reuse the training exp_id so results land alongside the original run.
    try:
        exp_id_int = int(exp_id)
    except ValueError:
        exp_id_int = exp_id  # keep as string if non-numeric

    other_args = {
        'exp_id': exp_id_int,
        'train': False,
        'missing_type': args.missing_type,
        'missing_rate': args.missing_rate,
        'missing_seed': args.missing_seed,
    }
    config = ConfigParser(
        args.task, args.model, args.dataset,
        config_file=args.config_file,
        saved_model=False,
        train=False,
        other_args=other_args,
    )
    config['exp_id'] = exp_id_int

    logger = get_logger(config)
    set_random_seed(config.get('seed', 0))

    # -- Load data ----------------------------------------------------------
    dataset_obj = get_dataset(config)
    _, _, test_data = dataset_obj.get_data()
    data_feature = dataset_obj.get_data_feature()

    # -- Build model + executor --------------------------------------------
    model = get_model(config, data_feature)
    executor = get_executor(config, model, data_feature)

    # -- Load checkpoint ---------------------------------------------------
    _load_checkpoint(executor, ckpt_path, fmt)
    logger.info(f'Loaded checkpoint: {ckpt_path}')

    # -- Evaluate ----------------------------------------------------------
    result = executor.evaluate(test_data)

    # -- Build and save CSVs -----------------------------------------------
    rows = _result_to_rows(result, args.model, args.dataset,
                           args.missing_type, args.missing_rate, args.missing_seed)
    if not rows:
        print('[run_missing_eval] WARNING: empty result — check evaluator metrics config.')
        return

    if args.baseline_csv and os.path.exists(args.baseline_csv):
        baseline_df = pd.read_csv(args.baseline_csv)
        rows = _add_degradation(rows, baseline_df)

    df_full = pd.DataFrame(rows)
    summary_horizons = {3, 6, 12}
    df_summary = df_full[df_full['horizon'].isin(summary_horizons)].reset_index(drop=True)

    out_dir = f'./libcity/cache/{exp_id}/missing_eval'
    ensure_dir(out_dir)
    rate_str = f'{args.missing_rate:.2f}'
    stem = (f'{args.model}_{args.dataset}_{args.missing_type}'
            f'_{rate_str}_seed{args.missing_seed}')
    full_path = os.path.join(out_dir, f'{stem}_full.csv')
    summary_path = os.path.join(out_dir, f'{stem}_summary.csv')

    df_full.to_csv(full_path, index=False)
    df_summary.to_csv(summary_path, index=False)

    logger.info(f'Full results -> {full_path}')
    logger.info(f'Summary      -> {summary_path}')
    print('\n--- Summary (horizons 3 / 6 / 12) ---')
    print(df_summary[['horizon', 'masked_MAE', 'masked_RMSE', 'masked_MAPE']
                      + [c for c in df_summary.columns if 'degradation' in c]
                      ].to_string(index=False))


if __name__ == '__main__':
    main()
