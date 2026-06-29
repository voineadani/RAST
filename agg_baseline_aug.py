"""Aggregate baseline-augmentation results (reviewer 2c): clean masked-MAE and
SB40 degradation for BiTGraph/GWNET/AGCRN trained WITH RAST's missingness augmentation.
mean+-std over mask seeds 42/43/44."""
import os
import numpy as np
import pandas as pd

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libcity", "cache")
EXP = {
    ("BiTGraph", "METR_LA"): "22178", ("BiTGraph", "PEMS_BAY"): "31708",
    ("GWNET", "METR_LA"): "48979",    ("GWNET", "PEMS_BAY"): "76388",
    ("AGCRN", "METR_LA"): "5323",     ("AGCRN", "PEMS_BAY"): "52044",
}


def summ(exp, model, ds, typ, rate, seed):
    f = os.path.join(CACHE, str(exp), "missing_eval",
                     f"{model}_{ds}_{typ}_{rate:.2f}_seed{seed}_summary.csv")
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    return {h: float(d[d["horizon"] == h]["masked_MAE"].values[0]) for h in (3, 6, 12)}


for ds in ("METR_LA", "PEMS_BAY"):
    print(f"\n==== {ds}  (+aug) ====")
    print(f"{'model':<9} | {'clean h3/h6/h12':<20} | {'SB40 absMAE h3/h6/h12':<22} | SB40 deg% h3/h6/h12")
    print("-" * 90)
    for model in ("BiTGraph", "GWNET", "AGCRN"):
        exp = EXP[(model, ds)]
        clean = summ(exp, model, ds, "random_point", 0.0, 42)
        if clean is None:
            print(f"{model:<9} | (no clean eval @ {exp})")
            continue
        absv = {h: [] for h in (3, 6, 12)}
        degs = {h: [] for h in (3, 6, 12)}
        for seed in (42, 43, 44):
            s = summ(exp, model, ds, "sensor_block", 0.4, seed)
            if s:
                for h in (3, 6, 12):
                    absv[h].append(s[h])
                    degs[h].append((s[h] - clean[h]) / clean[h] * 100)
        am = {h: np.mean(absv[h]) for h in (3, 6, 12)}
        dm = {h: np.mean(degs[h]) for h in (3, 6, 12)}
        dsd = {h: np.std(degs[h]) for h in (3, 6, 12)}
        print(f"{model:<9} | {clean[3]:.3f}/{clean[6]:.3f}/{clean[12]:.3f}    | "
              f"{am[3]:.3f}/{am[6]:.3f}/{am[12]:.3f}    | "
              f"+{dm[3]:.1f}+-{dsd[3]:.1f}/+{dm[6]:.1f}/+{dm[12]:.1f}")
