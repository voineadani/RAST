import glob, pandas as pd

files = glob.glob('./libcity/cache/*/missing_eval/*_summary.csv')
dfs = [pd.read_csv(f) for f in files]
df = pd.concat(dfs, ignore_index=True)
df = df[df['horizon'].isin([3,6,12])].copy()
df['masked_MAPE'] = (df['masked_MAPE'] * 100).round(2)
df['masked_MAE']  = df['masked_MAE'].round(3)
df['masked_RMSE'] = df['masked_RMSE'].round(3)

wide = df.pivot_table(index=['dataset','model','missing_type','missing_rate'],
                      columns='horizon',
                      values=['masked_MAE','masked_RMSE','masked_MAPE'],
                      aggfunc='first')
wide.columns = [f'h{h}_{m.split("_")[1]}' for m,h in wide.columns]
wide = wide.reset_index()
model_order = ['GRU','STGCN','DCRNN','GWNET','AGCRN','ASTGCN','STAEformer','BiTGraph','DyAdapTransformer']
wide['model'] = pd.Categorical(wide['model'], categories=model_order, ordered=True)
wide = wide.sort_values(['dataset','model','missing_type','missing_rate'])

cols = ['h3_MAE','h3_RMSE','h3_MAPE','h6_MAE','h6_RMSE','h6_MAPE','h12_MAE','h12_RMSE','h12_MAPE']

base = wide[wide['missing_rate']==0.0]
print('=== BASELINES (missing_rate=0.0) ===')
print(base[['dataset','model']+cols].to_string(index=False))
print()

for ds in ['METR_LA','PEMS_BAY']:
    for mt in ['random_point','sensor_block']:
        sub = wide[(wide['dataset']==ds)&(wide['missing_type']==mt)&(wide['missing_rate']>0)]
        print(f'=== {ds} | {mt} ===')
        print(sub[['model','missing_rate']+cols].to_string(index=False))
        print()
