"""Aggregate the full RAST ablation (incl. -Mask / -Recon) for Table V:
clean masked-MAE, SB40 absolute corrupted MAE (mean+-std over mask seeds 42/43/44),
and SB40 relative degradation (mean+-std). One row per variant, both datasets."""
import os
import numpy as np
import pandas as pd

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libcity", "cache")

# exp_id per variant, per dataset. 'full' candidates tested below.
EXP = {
    "METR_LA": {
        "full": None,  # resolved from candidates
        "-Aug": "30269", "-Adp": "52474", "-Gate": "42400",
        "-Mask": "63859", "-Recon": "86336", "-Spatial": "82271",
    },
    "PEMS_BAY": {
        "full": None,
        "-Aug": "23252", "-Adp": "15402", "-Gate": "8028",
        "-Mask": "72889", "-Recon": "35935", "-Spatial": "70604",
    },
}
FULL_CANDIDATES = {"METR_LA": ["20526", "86896"], "PEMS_BAY": ["58480", "86268", "20180"]}
ORDER = ["full", "-Aug", "-Adp", "-Gate", "-Mask", "-Recon", "-Spatial"]


def summ(exp, ds, typ, rate, seed):
    f = os.path.join(CACHE, str(exp), "missing_eval",
                     f"RAST_{ds}_{typ}_{rate:.2f}_seed{seed}_summary.csv")
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    return {h: float(d[d["horizon"] == h]["masked_MAE"].values[0]) for h in (3, 6, 12)}


def resolve_full(ds):
    target = 2.747 if ds == "METR_LA" else 1.312
    for exp in FULL_CANDIDATES[ds]:
        c = summ(exp, ds, "random_point", 0.0, 42)
        if c and abs(c[3] - target) < 0.01:
            return exp
    # fall back: any candidate that has the eval files
    for exp in FULL_CANDIDATES[ds]:
        if summ(exp, ds, "sensor_block", 0.4, 42):
            return exp
    return None


def rows(ds):
    EXP[ds]["full"] = resolve_full(ds)
    print(f"\n==== {ds}  (full exp = {EXP[ds]['full']}) ====")
    print(f"{'variant':<9} | {'clean h3/h6/h12':<22} | "
          f"{'SB40 absMAE meanADDstd':<34} | {'SB40 deg% meanADDstd':<30}")
    print("-" * 105)
    for name in ORDER:
        exp = EXP[ds][name]
        if exp is None:
            print(f"{name:<9} | (exp unresolved)")
            continue
        clean = summ(exp, ds, "random_point", 0.0, 42)
        if clean is None:
            print(f"{name:<9} | (no clean eval @ exp {exp})")
            continue
        absv = {h: [] for h in (3, 6, 12)}
        degs = {h: [] for h in (3, 6, 12)}
        nseed = 0
        for seed in (42, 43, 44):
            s = summ(exp, ds, "sensor_block", 0.4, seed)
            if s:
                nseed += 1
                for h in (3, 6, 12):
                    absv[h].append(s[h])
                    degs[h].append((s[h] - clean[h]) / clean[h] * 100)
        am = {h: np.mean(absv[h]) for h in (3, 6, 12)}
        asd = {h: np.std(absv[h], ddof=0) for h in (3, 6, 12)}
        dm = {h: np.mean(degs[h]) for h in (3, 6, 12)}
        dsd = {h: np.std(degs[h], ddof=0) for h in (3, 6, 12)}
        print(f"{name:<9} | "
              f"{clean[3]:.3f}/{clean[6]:.3f}/{clean[12]:.3f}    | "
              f"{am[3]:.3f}+-{asd[3]:.3f}/{am[6]:.3f}+-{asd[6]:.3f}/{am[12]:.3f}+-{asd[12]:.3f} | "
              f"+{dm[3]:.1f}+-{dsd[3]:.1f}/+{dm[6]:.1f}+-{dsd[6]:.1f}/+{dm[12]:.1f}+-{dsd[12]:.1f} "
              f"(n={nseed})")


if __name__ == "__main__":
    for ds in ("METR_LA", "PEMS_BAY"):
        rows(ds)
