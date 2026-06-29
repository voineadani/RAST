"""
Aggregate the augmentation-control experiment (reviewer item 2).

Three-way comparison, all under the SAME eval protocol (sensor-block, mask
seed 42, mean +/- std over training seeds 1/2/3):

    RAST            (770 d s)  full model: gated dual spatial branch + augmentation
    STAEformer      (780 d s)  backbone, NO augmentation     (from run_seed_train.ps1)
    STAEformer+aug  (781 d s)  backbone + SAME augmentation as RAST (run_aug_train.ps1)

STAEformer is RAST's temporal backbone without the gated dual spatial branch,
so the comparison decomposes RAST's robustness:
    STAEformer      ->  STAEformer+aug   = what the augmentation trick alone buys
    STAEformer+aug  ->  RAST             = what the gated spatial branch adds on top

If RAST still degrades materially less than STAEformer+aug, the architecture
earns its place against the reviewer's "it's just augmentation" objection; if
the two are equal, augmentation is the whole story and the paper should be
reframed accordingly. Either way this is the experiment the reviewer will ask
for.

exp_id scheme (see run_seed_train.ps1 / run_aug_train.ps1):
    <model><dataset><seed>   770=RAST 780=STAEformer 781=STAEformer+aug
                             dataset 1=METR_LA 2=PEMS_BAY ; seed last digit

Degradation for each seed is computed against THAT SAME checkpoint's own
complete-data baseline (rate 0.0), matching Eq. (1) in the paper, then averaged
across the training seeds. Reads the per-checkpoint missing_eval *_summary.csv
files; RAST/STAEformer rows require the seed study to have been run too.

Outputs:
  - aug_baseline_comparison.csv   tidy clean-MAE + SB-deg, mean/std/n
  - aug_baseline_comparison.md    paper-ready markdown tables
"""

import glob
import numpy as np
import pandas as pd

CACHE = './libcity/cache'
HORIZONS = [3, 6, 12]
MASK_SEED = 42
MODELS = {770: 'RAST', 780: 'STAEformer', 781: 'STAEformer+aug'}
DSETS = {1: 'METR_LA', 2: 'PEMS_BAY'}
SEEDS = [1, 2, 3]
ORDER = ['STAEformer', 'STAEformer+aug', 'RAST']  # decomposition reading order


def load() -> pd.DataFrame:
    frames = []
    for pref, model in MODELS.items():
        for dd, ds in DSETS.items():
            for s in SEEDS:
                exp_id = pref * 100 + dd * 10 + s
                for f in glob.glob(f'{CACHE}/{exp_id}/missing_eval/*_summary.csv'):
                    d = pd.read_csv(f)
                    d['exp_id'] = exp_id
                    d['train_seed'] = s
                    d['model'] = model      # trust the exp_id scheme for labels
                    d['dataset'] = ds
                    frames.append(d)
    if not frames:
        raise SystemExit(
            'No eval CSVs found under '
            f'{CACHE}/{{770,780,781}}*/missing_eval/. Run run_aug_train.ps1 + '
            'run_aug_eval.ps1 (STAEformer+aug) and run_seed_study.ps1 '
            '(RAST + STAEformer) first.')
    df = pd.concat(frames, ignore_index=True)
    return df[df['horizon'].isin(HORIZONS) & (df['seed'] == MASK_SEED)].copy()


def main():
    df = load()

    present = sorted(df['model'].unique())
    missing = [m for m in MODELS.values() if m not in present]

    # ── Per-checkpoint complete-data baselines (rate 0.0) ────────────────────
    clean = df[df['missing_rate'] == 0.0].copy()
    clean_agg = (clean.groupby(['dataset', 'model', 'horizon'])['masked_MAE']
                 .agg(['mean', 'std', 'count']).reset_index())
    clean_agg[['mean', 'std']] = clean_agg[['mean', 'std']].round(4)

    # ── Sensor-block degradation per seed (vs own clean), then mean / std ─────
    base = (clean.rename(columns={'masked_MAE': 'base_MAE'})
            [['exp_id', 'horizon', 'base_MAE']])
    sb = df[(df['missing_type'] == 'sensor_block') & (df['missing_rate'] > 0)].copy()
    sb = sb.merge(base, on=['exp_id', 'horizon'], how='left')
    sb['deg_pct'] = 100.0 * (sb['masked_MAE'] - sb['base_MAE']) / sb['base_MAE']
    sb_agg = (sb.groupby(['dataset', 'model', 'missing_rate', 'horizon'])['deg_pct']
              .agg(['mean', 'std', 'count']).reset_index())
    sb_agg[['mean', 'std']] = sb_agg[['mean', 'std']].round(2)

    pd.concat([clean_agg.assign(metric='clean_MAE'),
               sb_agg.assign(metric='sb_deg_pct')],
              ignore_index=True).to_csv('aug_baseline_comparison.csv', index=False)

    # ── Paper-ready markdown ─────────────────────────────────────────────────
    def s0(v):
        return 0.0 if (v is None or (isinstance(v, float) and np.isnan(v))) else v

    n_seeds = int(df.groupby(['model', 'dataset', 'exp_id']).ngroups
                  / max(1, len(present)) / max(1, len(DSETS))) or len(SEEDS)
    lines = ['# Augmentation-control comparison (reviewer item 2)\n',
             '\nmean ± std over training seeds 1/2/3, missingness mask seed fixed at 42.\n',
             '\nSTAEformer = RAST backbone without the gated dual spatial branch. '
             'Read each dataset top-to-bottom: STAEformer → STAEformer+aug shows '
             'the augmentation effect; STAEformer+aug → RAST shows what the gated '
             'spatial branch adds on top.\n']
    if missing:
        lines.append(f'\n> NOTE: no eval CSVs found for {missing} — run the seed '
                     f'study (run_seed_study.ps1) to populate RAST(770)/STAEformer(780).\n')

    lines.append('\n## Complete-data masked MAE (mph)\n')
    for ds in ['METR_LA', 'PEMS_BAY']:
        lines.append(f'\n### {ds}\n')
        lines.append('| Model | h3 (15-min) | h6 (30-min) | h12 (60-min) |')
        lines.append('|-------|-------------|-------------|--------------|')
        sub = clean_agg[clean_agg['dataset'] == ds]
        for model in ORDER:
            g = sub[sub['model'] == model].set_index('horizon')
            cells = [f"{g.loc[h, 'mean']:.3f}±{s0(g.loc[h, 'std']):.3f}"
                     if h in g.index else 'n/a' for h in HORIZONS]
            lines.append(f"| {model} | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines.append('\n\n## Sensor-block ΔMAE (%) — the robustness comparison\n')
    for ds in ['METR_LA', 'PEMS_BAY']:
        lines.append(f'\n### {ds}\n')
        lines.append('| Model | Rate | h3 (15-min) | h6 (30-min) | h12 (60-min) |')
        lines.append('|-------|------|-------------|-------------|--------------|')
        sub = sb_agg[sb_agg['dataset'] == ds]
        for model in ORDER:
            for rate in [0.1, 0.2, 0.4]:
                g = sub[(sub['model'] == model) & (sub['missing_rate'] == rate)].set_index('horizon')
                if g.empty:
                    continue
                cells = [f"{g.loc[h, 'mean']:+.1f}±{s0(g.loc[h, 'std']):.1f}%"
                         if h in g.index else 'n/a' for h in HORIZONS]
                lines.append(f"| {model} | {int(rate * 100)}% | {cells[0]} | {cells[1]} | {cells[2]} |")

    md = '\n'.join(lines)
    with open('aug_baseline_comparison.md', 'w', encoding='utf-8') as fh:
        fh.write(md)
    print(md)
    print('\nSaved: aug_baseline_comparison.csv, aug_baseline_comparison.md')


if __name__ == '__main__':
    main()
