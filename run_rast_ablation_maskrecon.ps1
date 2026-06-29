$condaRun = "conda"
$root = "$PSScriptRoot"
$log  = "$root\rast_ablation_maskrecon.log"
Set-Location $root

# -Mask / -Recon ablations (reviewer #1: causally isolate the observed-mask input
# and the denoising auxiliary loss, which the other ablations leave bundled).
# Layered on the full mask-aware RAST via a one-key override (RAST.json untouched):
#   noMask  - use_mask=false : no mask embedding, gate not mask-conditioned
#             (D=152); KEEPS augmentation + denoising. Isolates the mask.
#   noRecon - recon_weight=0 : no denoising auxiliary loss; KEEPS augmentation +
#             mask (D=160). Isolates the denoising objective.
#
# Per dataset x variant: train, then eval complete-data (random_point 0.0) and
# sensor_block 0.4 over seeds 42/43/44 -- identical protocol to the existing
# four ablations (run_rast_ablation*.ps1), so the new rows drop straight into
# Table V. Train+eval run back-to-back so find_checkpoint selects the freshly
# trained RAST_<dataset>.m and the matching --config_file rebuilds the right
# architecture. Sequential (single GPU); PEMS-BAY is ~8h/variant.

$variants = @(
    @{ name = "noMask";  cfg = "rast_abl_nomask" },
    @{ name = "noRecon"; cfg = "rast_abl_norecon" }
)

function Log($m) { Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" }

Log "============================================================"
Log "RAST -MASK / -RECON ABLATION PIPELINE START"
Log "============================================================"

foreach ($ds in @("METR_LA", "PEMS_BAY")) {
  foreach ($v in $variants) {
    $cfg = $v.cfg
    $name = $v.name

    Log ">>> $ds $name : train (--config_file $cfg)"
    & $condaRun run -n trafficbench python run_model.py `
        --task traffic_state_pred --model RAST --dataset $ds `
        --config_file $cfg 2>&1 | Add-Content $log

    Log ">>> $ds $name : eval complete-data (random_point 0.0 seed42)"
    & $condaRun run -n trafficbench python run_missing_eval.py `
        --task traffic_state_pred --model RAST --dataset $ds `
        --missing_type random_point --missing_rate 0.0 --missing_seed 42 `
        --config_file $cfg 2>&1 | Add-Content $log

    foreach ($seed in @(42, 43, 44)) {
      Log ">>> $ds $name : eval sensor_block 0.4 seed$seed"
      & $condaRun run -n trafficbench python run_missing_eval.py `
          --task traffic_state_pred --model RAST --dataset $ds `
          --missing_type sensor_block --missing_rate 0.4 --missing_seed $seed `
          --config_file $cfg 2>&1 | Add-Content $log
    }

    Log ">>> $ds $name : DONE"
  }
}

Log "============================================================"
Log "RAST -MASK / -RECON ABLATION PIPELINE DONE"
Log "============================================================"
