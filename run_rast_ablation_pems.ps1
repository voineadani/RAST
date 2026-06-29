$condaRun = "conda"
$root = "$PSScriptRoot"
$log  = "$root\rast_ablation_pems.log"
Set-Location $root

# RAST ablation study on PEMS-BAY (dense 325-node graph) — companion to the
# METR-LA ablation (run_rast_ablation.ps1). Substantiates the gate and
# adaptive-adjacency components, which were designed for dense graphs and are
# roughly neutral on the sparser METR-LA. Same four variants, same protocol:
# per variant, train PEMS_BAY then eval complete-data (random_point 0.0) and
# sensor_block 0.4 over seeds 42/43/44. Sequential (single GPU); each variant's
# eval runs immediately after its train so find_checkpoint picks the freshly
# trained RAST_PEMS_BAY.m, with the matching --config_file rebuilding the right
# architecture. PEMS-BAY training is ~8h/variant, so this is a long run.

$variants = @(
    @{ name = "noAug";     cfg = "rast_abl_noaug" },
    @{ name = "noAdp";     cfg = "rast_abl_noadp" },
    @{ name = "noGate";    cfg = "rast_abl_nogate" },
    @{ name = "noSpatial"; cfg = "rast_abl_nospatial" }
)

function Log($m) { Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" }

Log "============================================================"
Log "RAST PEMS-BAY ABLATION PIPELINE START"
Log "============================================================"

foreach ($v in $variants) {
    $cfg = $v.cfg
    $name = $v.name

    Log ">>> $name : train PEMS_BAY (--config_file $cfg)"
    & $condaRun run -n trafficbench python run_model.py `
        --task traffic_state_pred --model RAST --dataset PEMS_BAY `
        --config_file $cfg 2>&1 | Add-Content $log

    Log ">>> $name : eval complete-data (random_point 0.0 seed42)"
    & $condaRun run -n trafficbench python run_missing_eval.py `
        --task traffic_state_pred --model RAST --dataset PEMS_BAY `
        --missing_type random_point --missing_rate 0.0 --missing_seed 42 `
        --config_file $cfg 2>&1 | Add-Content $log

    foreach ($seed in @(42, 43, 44)) {
        Log ">>> $name : eval sensor_block 0.4 seed$seed"
        & $condaRun run -n trafficbench python run_missing_eval.py `
            --task traffic_state_pred --model RAST --dataset PEMS_BAY `
            --missing_type sensor_block --missing_rate 0.4 --missing_seed $seed `
            --config_file $cfg 2>&1 | Add-Content $log
    }

    Log ">>> $name : DONE"
}

Log "============================================================"
Log "RAST PEMS-BAY ABLATION PIPELINE DONE"
Log "============================================================"
