$condaRun = "conda"
$root = "$PSScriptRoot"
$log  = "$root\rast_ablation.log"
Set-Location $root

# RAST ablation study for Table 7 (METR-LA). Each variant is the FULL
# mask-aware + denoising RAST with exactly one component removed, layered via
# its rast_abl_*.json override (RAST.json stays untouched):
#   noAug     - no train-time missingness augmentation (aug_prob=0; recon
#               head inert without augmentation, so recon_weight=0 too)
#   noAdp     - no GWNET-style adaptive adjacency (fixed graph only)
#   noGate    - no learned input-conditioned gate (fixed 0.5/0.5 blend)
#   noSpatial - no spatial branch at all (temporal-only, GRU-style fallback)
#
# Per variant: train METR_LA, then eval complete-data (random_point 0.0) and
# sensor_block 0.4 over seeds 42/43/44. Train and eval run back-to-back so the
# just-trained checkpoint is the most-recently-modified RAST_METR_LA.m that
# find_checkpoint selects; the matching --config_file rebuilds the right
# architecture so the state_dict loads. Sequential (single GPU).

$variants = @(
    @{ name = "noAug";     cfg = "rast_abl_noaug" },
    @{ name = "noAdp";     cfg = "rast_abl_noadp" },
    @{ name = "noGate";    cfg = "rast_abl_nogate" },
    @{ name = "noSpatial"; cfg = "rast_abl_nospatial" }
)

function Log($m) { Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" }

Log "============================================================"
Log "RAST ABLATION PIPELINE START"
Log "============================================================"

foreach ($v in $variants) {
    $cfg = $v.cfg
    $name = $v.name

    Log ">>> $name : train METR_LA (--config_file $cfg)"
    & $condaRun run -n trafficbench python run_model.py `
        --task traffic_state_pred --model RAST --dataset METR_LA `
        --config_file $cfg 2>&1 | Add-Content $log

    Log ">>> $name : eval complete-data (random_point 0.0 seed42)"
    & $condaRun run -n trafficbench python run_missing_eval.py `
        --task traffic_state_pred --model RAST --dataset METR_LA `
        --missing_type random_point --missing_rate 0.0 --missing_seed 42 `
        --config_file $cfg 2>&1 | Add-Content $log

    foreach ($seed in @(42, 43, 44)) {
        Log ">>> $name : eval sensor_block 0.4 seed$seed"
        & $condaRun run -n trafficbench python run_missing_eval.py `
            --task traffic_state_pred --model RAST --dataset METR_LA `
            --missing_type sensor_block --missing_rate 0.4 --missing_seed $seed `
            --config_file $cfg 2>&1 | Add-Content $log
    }

    Log ">>> $name : DONE"
}

Log "============================================================"
Log "RAST ABLATION PIPELINE DONE"
Log "============================================================"
