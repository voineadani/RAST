$ErrorActionPreference = "Continue"   # one failed run must not abort the batch
$condaRun = "conda"
$log = "$PSScriptRoot\aug_eval.log"
Set-Location "$PSScriptRoot"

# ---------------------------------------------------------------------------
# Evaluates every STAEformer+aug checkpoint (exp_id 781 d s) under test-time
# sensor-block missingness, mask seed FIXED at 42 -- identical protocol to
# run_seed_train_eval.ps1, so STAEformer+aug is directly comparable to the seed
# study's RAST (770) and vanilla STAEformer (780):
#   clean (rate 0.0) baseline + sensor_block at {0.1, 0.2, 0.4}.
#
# No --config_file is passed: the augmentation adds NO parameters, so the
# checkpoint loads as a plain STAEformer and augmentation is inert at eval
# (model.eval() -> self.training is False). Results land in
#   ./libcity/cache/<exp_id>/missing_eval/  and aggregate_aug_baseline.py reads
# them back. Run only AFTER run_aug_train.ps1.
# ---------------------------------------------------------------------------

$seeds    = @(1, 2, 3)
$rates    = @(0.1, 0.2, 0.4)
$maskSeed = 42

function Run-Eval($dataset, $expId, $rate) {
    Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] START STAEformer+aug $dataset exp_id=$expId sensor_block rate=$rate"
    $pyArgs = @(
        "run_missing_eval.py",
        "--task", "traffic_state_pred",
        "--model", "STAEformer",
        "--dataset", $dataset,
        "--missing_type", "sensor_block",
        "--missing_rate", $rate,
        "--missing_seed", $maskSeed,
        "--exp_id", $expId
    )
    $code = -1
    try {
        & $condaRun run -n trafficbench python @pyArgs 2>&1 | Add-Content $log
        $code = $LASTEXITCODE
    } catch {
        Add-Content $log "EXCEPTION STAEformer+aug $dataset exp_id=$expId rate=$rate : $_"
    }
    $status = if ($code -eq 0) { "DONE" } else { "FAIL(exit=$code)" }
    Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $status STAEformer+aug $dataset exp_id=$expId sensor_block rate=$rate`n"
}

function Eval-Model($dataset, $expId) {
    if (-not (Test-Path "libcity\cache\$expId\model_cache")) {
        Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] SKIP  STAEformer+aug $dataset exp_id=$expId (no checkpoint -- training likely failed)`n"
        return
    }
    Run-Eval $dataset $expId 0.0          # clean baseline (no corruption at rate 0)
    foreach ($r in $rates) { Run-Eval $dataset $expId $r }
}

foreach ($seed in $seeds) {
    Eval-Model "METR_LA"  ("781" + "1" + $seed)
    Eval-Model "PEMS_BAY" ("781" + "2" + $seed)
}

Add-Content $log "`n[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] ALL AUG EVAL DONE"
