"""Inference-cost profiling (reviewer comment 8): per-batch latency, throughput,
and peak GPU memory for the converged models on both datasets. Loads each trained
checkpoint exactly as run_missing_eval does, runs warmup + timed forward passes on
the test set, and writes inference_profile.csv / inference_profile.md so the numbers
can sit beside the training times already in the cost table.
"""
import time

import numpy as np  # noqa: F401  (imported for parity with model code paths)
import pandas as pd
import torch

from libcity.config import ConfigParser
from libcity.data import get_dataset
from libcity.utils import get_executor, get_model, get_logger, set_random_seed
from run_missing_eval import find_checkpoint, _load_checkpoint

# RAST must be pinned to a full mask-aware (D=160) checkpoint from the seed study,
# since the -Mask/-Recon ablation runs leave more-recent RAST_*.m with different
# architectures that find_checkpoint would otherwise select.
RAST_EXP = {'METR_LA': 77011, 'PEMS_BAY': 77021}

JOBS = [
    {'model': 'GRU'},
    {'model': 'STGCN'},
    {'model': 'DCRNN'},
    {'model': 'GWNET'},
    {'model': 'AGCRN'},
    {'model': 'ASTGCN'},
    {'model': 'STAEformer'},
    {'model': 'BiTGraph'},
    {'model': 'RAST', 'config_file': 'rast_improved', 'exp_map': RAST_EXP},
]
DATASETS = ['METR_LA', 'PEMS_BAY']
N_CACHE, N_WARMUP, N_ITER = 5, 10, 60


def profile_one(task, model_name, dataset, config_file=None, exp_id=None):
    ckpt_path, found_exp, fmt = find_checkpoint(model_name, dataset, exp_id=exp_id)
    try:
        exp_id_int = int(found_exp)
    except ValueError:
        exp_id_int = found_exp
    config = ConfigParser(task, model_name, dataset, config_file=config_file,
                          saved_model=False, train=False,
                          other_args={'exp_id': exp_id_int, 'train': False})
    config['exp_id'] = exp_id_int
    get_logger(config)
    set_random_seed(config.get('seed', 0))

    dataset_obj = get_dataset(config)
    _, _, test_data = dataset_obj.get_data()
    data_feature = dataset_obj.get_data_feature()
    model = get_model(config, data_feature)
    executor = get_executor(config, model, data_feature)
    _load_checkpoint(executor, ckpt_path, fmt)

    device = executor.device
    m = executor.model
    m.eval()
    cuda = torch.cuda.is_available()

    batches = []
    for b in test_data:
        b.to_tensor(device)
        batches.append(b)
        if len(batches) >= N_CACHE:
            break
    bs = int(batches[0]['X'].shape[0])

    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for i in range(N_WARMUP):
            m.predict(batches[i % len(batches)])
        if cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for i in range(N_ITER):
            m.predict(batches[i % len(batches)])
        if cuda:
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()

    total = t1 - t0
    ms_batch = 1000.0 * total / N_ITER
    peak_mb = (torch.cuda.max_memory_allocated(device) / 2 ** 20) if cuda else float('nan')
    return {
        'model': model_name, 'dataset': dataset, 'batch_size': bs,
        'latency_ms_per_batch': round(ms_batch, 2),
        'latency_ms_per_sample': round(ms_batch / bs, 3),
        'throughput_samples_per_s': round(N_ITER * bs / total, 1),
        'peak_mem_MB': round(peak_mb, 1),
        'params': int(sum(p.numel() for p in m.parameters())),
    }


def main():
    rows = []
    for ds in DATASETS:
        for job in JOBS:
            name = job['model']
            exp_id = job.get('exp_map', {}).get(ds) if 'exp_map' in job else None
            try:
                r = profile_one('traffic_state_pred', name, ds,
                                config_file=job.get('config_file'), exp_id=exp_id)
                print('OK  ', r)
                rows.append(r)
            except Exception as e:  # one bad checkpoint must not abort the sweep
                print(f'SKIP {name}/{ds}: {type(e).__name__}: {e}')
    if not rows:
        print('No profiles collected.')
        return
    df = pd.DataFrame(rows)
    df.to_csv('inference_profile.csv', index=False)
    try:
        table = df.to_markdown(index=False)
    except Exception:
        table = df.to_string(index=False)
    with open('inference_profile.md', 'w', encoding='utf-8') as f:
        f.write('# Inference cost (single NVIDIA RTX 3080 Ti)\n\n')
        f.write(table + '\n')
    print('\nSaved inference_profile.csv / inference_profile.md')
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
