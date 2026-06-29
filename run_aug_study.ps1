$ErrorActionPreference = "Continue"
$root = "$PSScriptRoot"
$condaRun = "conda"
$master = "$root\aug_study_master.log"
Set-Location $root

# ---------------------------------------------------------------------------
# UNATTENDED orchestrator for the augmentation-control experiment (item 2).
#
#   1. run_aug_train.ps1          train STAEformer+aug x 3 seeds x 2 datasets (781ds)
#   2. run_aug_eval.ps1           eval each checkpoint (clean + sensor-block @ mask 42)
#   3. aggregate_aug_baseline.py  3-way table vs RAST(770) / STAEformer(780)
#
# The 3-way deliverable (aug_baseline_comparison.md) also needs the seed study's
# RAST(770) and STAEformer(780) eval CSVs, so run run_seed_study.ps1 as well --
# either order, both resumable. ONE GPU: run this and run_seed_study.ps1
# SEQUENTIALLY, never at the same time.
#
# Suggested weekend launch (seed study first = the higher-priority deliverable,
# then this; the && chains so aug only starts after the seed study returns):
#   powershell -ExecutionPolicy Bypass -Command `
#     ".\run_seed_study.ps1; .\run_aug_study.ps1"
#
# Or launch this alone (after the seed study has already finished):
#   powershell -ExecutionPolicy Bypass -File .\run_aug_study.ps1
#
# Watch:    Get-Content .\aug_study_master.log -Wait
# Result:   aug_baseline_comparison.md  (+ aug_baseline_comparison.csv)
# ---------------------------------------------------------------------------

Add-Content $master "`n========= AUG STUDY START $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ========="

Add-Content $master "[STEP 1/3] $(Get-Date -Format 'HH:mm:ss')  Training (run_aug_train.ps1)"
try { & "$root\run_aug_train.ps1" } catch { Add-Content $master "  train orchestration exception: $_" }

Add-Content $master "[STEP 2/3] $(Get-Date -Format 'HH:mm:ss')  Evaluating (run_aug_eval.ps1)"
try { & "$root\run_aug_eval.ps1" } catch { Add-Content $master "  eval orchestration exception: $_" }

Add-Content $master "[STEP 3/3] $(Get-Date -Format 'HH:mm:ss')  Aggregating (aggregate_aug_baseline.py)"
try {
    & $condaRun run -n trafficbench python aggregate_aug_baseline.py 2>&1 | Add-Content $master
} catch { Add-Content $master "  aggregate exception: $_" }

$done = Test-Path "$root\aug_baseline_comparison.md"
Add-Content $master "Deliverable aug_baseline_comparison.md produced: $done"
Add-Content $master "========= AUG STUDY DONE  $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ========="
