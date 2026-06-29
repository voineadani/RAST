$ErrorActionPreference = "Continue"   # one failed run must not abort the batch
$condaRun = "conda"
$log = "$PSScriptRoot\seed_train_eval.log"
Set-Location "$PSScriptRoot"

# ---------------------------------------------------------------------------
# Evaluates every multi-seed checkpoint produced by run_seed_train.ps1 under
# test-time missingness, isolating TRAINING-seed variance:
#   - the missingness MASK seed is FIXED at 42, so only the training seed varies
#   - clean (rate 0.0) baseline + sensor_block at {0.1, 0.2, 0.4}
#
# Each checkpoint is pinned via --exp_id so the right model is loaded. RAST also
# needs --config_file rast_improved so its mask-aware architecture rebuilds and
# the checkpoint loads. Results land in ./libcity/cache/<exp_id>/missing_eval/ ,
# which aggregate_train_seed.py reads back (training seed = last digit of exp_id).
#
# Run this only AFTER run_seed_train.ps1 has finished. Eval is cheap relative to
# training (minutes per call).
# ---------------------------------------------------------------------------

$seeds    = @(1, 2, 3)
$rates    = @(0.1, 0.2, 0.4)
$maskSeed = 42

function Run-Eval($model, $dataset, $expId, $rate, $configFile) {
    Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] START $model $dataset exp_id=$expId sensor_block rate=$rate"
    $pyArgs = @(
        "run_missing_eval.py",
        "--task", "traffic_state_pred",
        "--model", $model,
        "--dataset", $dataset,
        "--missing_type", "sensor_block",
        "--missing_rate", $rate,
        "--missing_seed", $maskSeed,
        "--exp_id", $expId
    )
    if ($configFile) { $pyArgs += @("--config_file", $configFile) }
    $code = -1
    try {
        & $condaRun run -n trafficbench python @pyArgs 2>&1 | Add-Content $log
        $code = $LASTEXITCODE
    } catch {
        Add-Content $log "EXCEPTION $model $dataset exp_id=$expId rate=$rate : $_"
    }
    $status = if ($code -eq 0) { "DONE" } else { "FAIL(exit=$code)" }
    Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $status $model $dataset exp_id=$expId sensor_block rate=$rate`n"
}

function Eval-Model($model, $dataset, $expId, $configFile) {
    if (-not (Test-Path "libcity\cache\$expId\model_cache")) {
        Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] SKIP  $model $dataset exp_id=$expId (no checkpoint -- training likely failed)`n"
        return
    }
    Run-Eval $model $dataset $expId 0.0 $configFile   # clean baseline (no corruption at rate 0)
    foreach ($r in $rates) { Run-Eval $model $dataset $expId $r $configFile }
}

foreach ($seed in $seeds) {
    Eval-Model "RAST"       "METR_LA"  ("770" + "1" + $seed) "rast_improved"
    Eval-Model "RAST"       "PEMS_BAY" ("770" + "2" + $seed) "rast_improved"
    Eval-Model "STAEformer" "METR_LA"  ("780" + "1" + $seed) $null
    Eval-Model "STAEformer" "PEMS_BAY" ("780" + "2" + $seed) $null
}

Add-Content $log "`n[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] ALL SEED EVAL DONE"
