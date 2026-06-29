# RAST: A Robustness-Aware Spatio-Temporal Transformer for Traffic Forecasting Under Sensor Failures

This repository accompanies the paper *"RAST: A Gated Spatio-Temporal Transformer for
Robust Traffic Forecasting Under Sensor Failures"* (under review, IEEE T-ITS). It provides
the RAST model and a **missing-data robustness benchmark** for traffic speed forecasting,
built on top of the [LibCity](https://github.com/LibCity/Bigscity-LibCity) framework.

The central finding is that **clean-data accuracy and missing-data robustness are
systematically misaligned** across existing architectures, and RAST is designed around that
misalignment: a gated dual spatial branch suppresses graph aggregation when neighbouring
sensor evidence is unreliable, paired with training-time missingness augmentation.

---

## Relationship to LibCity

This is a **fork of LibCity** (Apache-2.0). Everything under `libcity/` is LibCity's
framework except the files listed below; the original `LICENSE.txt` and `readme.md` are
retained. We are grateful to the LibCity authors for the unified benchmarking framework.

### What this fork adds

| Path | Purpose |
|------|---------|
| `libcity/model/traffic_speed_prediction/RAST.py` | The RAST model (see its module docstring for the architecture) |
| `libcity/utils/missingness.py` | Test-time missingness injection: random-point and sensor-block, with forward-fill imputation |
| `run_missing_eval.py` | Evaluation harness — loads a trained checkpoint and scores it under missingness |
| `libcity/executor/traffic_state_executor.py` | Threads the observed-mask channel through training/eval (RAST `use_mask`) |
| `libcity/data/dataset/traffic_state_datatset.py`, `libcity/data/utils.py` | Mask/channel plumbing |
| `libcity/config/.../RAST.json`, `rast_improved.json`, `rast_abl_*.json`, `staeformer_aug.json` | RAST configs, ablation variants, and the augmentation-control config |
| `libcity/model/traffic_speed_prediction/{BiTGraph,DyAdapTransformer}.py` (+ configs) | Two additional baselines |
| `aggregate_results.py`, `aggregate_std.py`, `aggregate_train_seed.py`, `aggregate_aug_baseline.py`, `count_params.py` | Build the paper's result tables from per-run CSVs |
| `run_*.ps1` | Windows PowerShell orchestration for the experiments (the exact pipeline we ran) |

A handful of stock LibCity files carry minor **NumPy-compatibility fixes** (`np.int → int`,
and a `Conv1d → Conv2d` correction in `GWNET.py`) so the benchmark runs on modern NumPy.

---

## Setup

```bash
conda create -n trafficbench python=3.8
conda activate trafficbench
pip install -r requirements.txt          # PyTorch + LibCity dependencies
```

**Data.** Download the METR-LA and PEMS-BAY atomic files following LibCity's
[data instructions](https://github.com/LibCity/Bigscity-LibCity) and place them under
`raw_data/METR_LA/` and `raw_data/PEMS_BAY/`. (Raw data, model checkpoints in
`libcity/cache/`, and logs are intentionally git-ignored.)

---

## Reproducing the paper

The PowerShell scripts assume the `trafficbench` env and `conda` on `PATH`; the underlying
commands below are cross-platform.

**1. Train.** RAST as reported in the paper is the mask-aware variant (`rast_improved`):

```bash
python run_model.py --task traffic_state_pred --model RAST --dataset METR_LA --config_file rast_improved
python run_model.py --task traffic_state_pred --model RAST --dataset PEMS_BAY --config_file rast_improved
```

Baselines run the same way with `--model {GRU,STGCN,DCRNN,GWNET,AGCRN,ASTGCN,STAEformer,BiTGraph}`
(no `--config_file`). See `run_rast_train.ps1` and `run_new_models_train.ps1`.

**2. Evaluate under missingness** (records `libcity/cache/<exp_id>/missing_eval/*_summary.csv`):

```bash
python run_missing_eval.py --model RAST --dataset METR_LA --config_file rast_improved \
    --missing_type sensor_block --missing_rate 0.4 --missing_seed 42 --exp_id <exp_id>
```

`--missing_type ∈ {random_point, sensor_block}`, `--missing_rate ∈ {0.1, 0.2, 0.4}` (use `0.0`
for the clean baseline), `--missing_seed ∈ {42, 43, 44}`. See `run_rast_eval.ps1`,
`run_new_models_eval.ps1`.

**3. Build the tables:**

```bash
python aggregate_results.py   # complete-data + per-rate matrices (Table III; supp. A1/A3/A5/A7)
python aggregate_std.py       # sensor-block degradation, mean±std over mask seeds (Table IV; A4/A8)
```

**Studies (PowerShell orchestrators):**

| Script | Produces |
|--------|----------|
| `./run_rast_ablation.ps1`, `./run_rast_ablation_pems.ps1` | Component ablation (Table V) |
| `./run_aug_study.ps1` → `aggregate_aug_baseline.py` | Augmentation control: STAEformer / +aug / RAST (Table VI) |
| `./run_seed_study.ps1` → `aggregate_train_seed.py` | Training-seed variance (supp. Table A9) |

### exp_id convention (study scripts)

The study scripts pin each run with a decodable `exp_id` of the form `<model><dataset><seed>`:
`770`=RAST, `780`=STAEformer, `781`=STAEformer+aug; dataset digit `1`=METR_LA, `2`=PEMS_BAY;
final digit = training seed. E.g. `78121` = STAEformer+aug / PEMS_BAY / seed 1.

---

## Notes

- `RAST.json` is the base model; `rast_improved.json` enables the mask-aware extensions
  (`use_mask=true`, `recon_weight=0.5`) used throughout the paper. Set `aug_prob=0` to disable
  training-time augmentation.
- `DyAdapTransformer` did not converge under default LibCity settings (reported in the paper);
  it is included for completeness and excluded from robustness comparisons.

## Citation

```bibtex
@article{voinea_rast,
  title  = {RAST: A Gated Spatio-Temporal Transformer for Robust Traffic Forecasting Under Sensor Failures},
  author = {Voinea, Gheorghe-Daniel and Dugulean\u{a}, Mihai and Boboc, R\u{a}zvan Gabriel and G\^{i}rbacia, Florin},
  note   = {Under review, IEEE Transactions on Intelligent Transportation Systems}
}
```

## License

Apache-2.0, inherited from LibCity. See [`LICENSE.txt`](LICENSE.txt).
