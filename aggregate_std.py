"""
Compute mean ± std MAE degradation across seeds 42, 43, 44
for sensor_block missingness on both datasets.

Outputs:
  - mae_degradation_mean_std.csv   (machine-readable)
  - mae_degradation_mean_std.md    (paper-ready table)
"""

import glob, pandas as pd, numpy as np

# ── Load all summary CSVs ─────────────────────────────────────────────────────
files = glob.glob('./libcity/cache/*/missing_eval/*_summary.csv')
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df = df[df['horizon'].isin([3, 6, 12])].copy()

# ── Baselines: seed-42, rate=0.0 ─────────────────────────────────────────────
base = (
    df[df['missing_rate'] == 0.0]
    .groupby(['dataset', 'model', 'horizon'])['masked_MAE']
    .first()
    .reset_index()
    .rename(columns={'masked_MAE': 'base_MAE'})
)

# ── Missing-data runs: sensor_block only, seeds 42/43/44 ─────────────────────
sb = df[
    (df['missing_type'] == 'sensor_block') &
    (df['missing_rate'] > 0) &
    (df['seed'].isin([42, 43, 44]))
].copy()

sb = sb.merge(base, on=['dataset', 'model', 'horizon'])
sb['mae_deg_pct'] = 100.0 * (sb['masked_MAE'] - sb['base_MAE']) / sb['base_MAE']

# ── Aggregate mean ± std over seeds ─────────────────────────────────────────
agg = (
    sb.groupby(['dataset', 'model', 'missing_rate', 'horizon'])['mae_deg_pct']
    .agg(['mean', 'std'])
    .reset_index()
)
agg.columns = ['dataset', 'model', 'missing_rate', 'horizon', 'mean_deg', 'std_deg']
agg['mean_deg'] = agg['mean_deg'].round(2)
agg['std_deg']  = agg['std_deg'].round(2)

model_order = ['GRU', 'STGCN', 'DCRNN', 'GWNET', 'AGCRN', 'ASTGCN', 'STAEformer', 'BiTGraph', 'DyAdapTransformer']
agg['model'] = pd.Categorical(agg['model'], categories=model_order, ordered=True)
agg = agg.sort_values(['dataset', 'model', 'missing_rate', 'horizon'])

# ── Save CSV ─────────────────────────────────────────────────────────────────
agg.to_csv('mae_degradation_mean_std.csv', index=False)
print("Saved mae_degradation_mean_std.csv")

# ── Build paper-ready markdown table ─────────────────────────────────────────
# Pivot: rows = (dataset, model, rate), cols = h3/h6/h12 mean±std
def fmt(row):
    return f"{row['mean_deg']:+.1f}±{row['std_deg']:.1f}%"

records = []
for (ds, model, rate), grp in agg.groupby(['dataset', 'model', 'missing_rate']):
    grp = grp.set_index('horizon')
    row = {
        'Dataset': ds,
        'Model': model,
        'Rate': f"{int(rate*100)}%",
    }
    for h, label in [(3, '15-min'), (6, '30-min'), (12, '60-min')]:
        if h in grp.index:
            row[label] = f"{grp.loc[h,'mean_deg']:+.1f}±{grp.loc[h,'std_deg']:.1f}%"
        else:
            row[label] = 'n/a'
    records.append(row)

pivot = pd.DataFrame(records)

md_lines = []
for ds in ['METR_LA', 'PEMS_BAY']:
    sub = pivot[pivot['Dataset'] == ds].drop(columns='Dataset')
    md_lines.append(f"\n### {ds} — Sensor-Block MAE Degradation (mean ± std, 3 seeds)\n")
    md_lines.append('| Model | Rate | 15-min dMAE | 30-min dMAE | 60-min dMAE |')
    md_lines.append('|-------|------|------------|------------|------------|')
    for _, r in sub.iterrows():
        md_lines.append(f"| {r['Model']} | {r['Rate']} | {r['15-min']} | {r['30-min']} | {r['60-min']} |")

md_text = '\n'.join(md_lines)
with open('mae_degradation_mean_std.md', 'w') as f:
    f.write(md_text)
print("Saved mae_degradation_mean_std.md")
print(md_text)
