$ErrorActionPreference = "Continue"   # one failed run must not abort the batch
$condaRun = "conda"
$log = "$PSScriptRoot\aug_train.log"
Set-Location "$PSScriptRoot"

# ---------------------------------------------------------------------------
# TRAINING for the augmentation-control experiment (reviewer item 2):
#   "Is RAST's robustness from its gated dual spatial branch, or just from the
#    generic missingness-augmentation trick any model could use?"
#
# Trains STAEformer WITH the same training-time missingness augmentation RAST
# uses (--config_file staeformer_aug -> aug_prob=0.5, same aug_rates /
# block_ratio / min_block as RAST.json). STAEformer is RAST's temporal backbone
# minus the gated dual spatial branch, so STAEformer+aug vs RAST isolates that
# branch; STAEformer vs STAEformer+aug isolates the augmentation.
#
# 3 training seeds x 2 datasets, exp_id pinned for unambiguous eval:
#   exp_id 781 d s :  781 = STAEformer+aug,  d = dataset (1=METR_LA, 2=PEMS_BAY),
#                     s = training seed (1/2/3)        e.g. 78111, 78123
# This is parallel to run_seed_train.ps1's 780 d s (vanilla STAEformer) and
# 770 d s (RAST), so the seed study's runs ARE the matched comparison set --
# no retraining of RAST/STAEformer is needed.
#
# Cost (paper Table, one RTX 3080 Ti): STAEformer ~53 min METR + ~4.5 h PEMS per
# seed => ~16 h for 3 seeds. Resumable (existing exp_id cache dirs are skipped).
# ONE GPU: run this and run_seed_study.ps1 SEQUENTIALLY, never concurrently.
#
# To cut cost to a single-seed control, set $seeds = @(1) below.
# ---------------------------------------------------------------------------

$seeds = @(1, 2, 3)

function Run-Train($dataset, $seed, $expId) {
    if (Test-Path "libcity\cache\$expId") {
        Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] SKIP  STAEformer+aug $dataset seed$seed exp_id=$expId (cache dir exists)"
        return
    }
    Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] START STAEformer+aug $dataset seed$seed exp_id=$expId"
    $pyArgs = @(
        "run_model.py",
        "--task", "traffic_state_pred",
        "--model", "STAEformer",
        "--dataset", $dataset,
        "--seed", $seed,
        "--exp_id", $expId,
        "--config_file", "staeformer_aug"
    )
    $code = -1
    try {
        & $condaRun run -n trafficbench python @pyArgs 2>&1 | Add-Content $log
        $code = $LASTEXITCODE
    } catch {
        Add-Content $log "EXCEPTION STAEformer+aug $dataset seed$seed exp_id=$expId : $_"
    }
    $status = if ($code -eq 0) { "DONE" } else { "FAIL(exit=$code)" }
    Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $status STAEformer+aug $dataset seed$seed exp_id=$expId`n"
}

foreach ($seed in $seeds) {
    Run-Train "METR_LA"  $seed ("781" + "1" + $seed)
    Run-Train "PEMS_BAY" $seed ("781" + "2" + $seed)
}

Add-Content $log "`n[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] ALL AUG TRAINING DONE"
