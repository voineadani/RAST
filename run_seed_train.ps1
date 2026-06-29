$ErrorActionPreference = "Continue"   # one failed run must not abort the batch
$condaRun = "conda"
$log = "$PSScriptRoot\seed_train.log"
Set-Location "$PSScriptRoot"

# ---------------------------------------------------------------------------
# Multi-seed TRAINING for the reviewer-requested training-seed variance study.
#
# Trains RAST (mask-aware "improved" variant) and STAEformer with 3 independent
# random seeds on both datasets. Each run is pinned to a deterministic exp_id so
# the resulting checkpoints can be evaluated and aggregated unambiguously (the
# eval driver otherwise falls back to a most-recently-modified heuristic that
# cannot tell same-model checkpoints apart).
#
# exp_id scheme (5 digits, decodable):  <model><dataset><seed>
#   model   : 770xx = RAST,     780xx = STAEformer
#   dataset : xx1x = METR_LA,   xx2x = PEMS_BAY
#   seed    : last digit = training seed (1 / 2 / 3)
#   e.g. 77011 = RAST / METR_LA / seed 1 ;  78023 = STAEformer / PEMS_BAY / seed 3
#
# RAST MUST use the rast_improved override (use_mask=True, recon_weight=0.5) to
# match the variant reported in the paper. STAEformer needs no override.
#
# Rough cost on one RTX 3080 Ti (from the paper's Table): ~8 h/seed on METR-LA
# + PEMS-BAY for the two models combined; ~45 h for all 3 seeds. Launch and
# leave running; re-running is safe (already-trained exp_ids are skipped).
# ---------------------------------------------------------------------------

$seeds = @(1, 2, 3)

function Run-Train($model, $dataset, $seed, $expId, $configFile) {
    if (Test-Path "libcity\cache\$expId") {
        Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] SKIP  $model $dataset seed$seed exp_id=$expId (cache dir exists)"
        return
    }
    Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] START $model $dataset seed$seed exp_id=$expId"
    $pyArgs = @(
        "run_model.py",
        "--task", "traffic_state_pred",
        "--model", $model,
        "--dataset", $dataset,
        "--seed", $seed,
        "--exp_id", $expId
    )
    if ($configFile) { $pyArgs += @("--config_file", $configFile) }
    $code = -1
    try {
        & $condaRun run -n trafficbench python @pyArgs 2>&1 | Add-Content $log
        $code = $LASTEXITCODE
    } catch {
        Add-Content $log "EXCEPTION $model $dataset seed$seed exp_id=$expId : $_"
    }
    $status = if ($code -eq 0) { "DONE" } else { "FAIL(exit=$code)" }
    Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $status $model $dataset seed$seed exp_id=$expId`n"
}

foreach ($seed in $seeds) {
    Run-Train "RAST"       "METR_LA"  $seed ("770" + "1" + $seed) "rast_improved"
    Run-Train "RAST"       "PEMS_BAY" $seed ("770" + "2" + $seed) "rast_improved"
    Run-Train "STAEformer" "METR_LA"  $seed ("780" + "1" + $seed) $null
    Run-Train "STAEformer" "PEMS_BAY" $seed ("780" + "2" + $seed) $null
}

Add-Content $log "`n[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] ALL SEED TRAINING DONE"
