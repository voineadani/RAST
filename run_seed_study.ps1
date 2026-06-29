$ErrorActionPreference = "Continue"
$root = "$PSScriptRoot"
$condaRun = "conda"
$master = "$root\seed_study_master.log"
Set-Location $root

# ---------------------------------------------------------------------------
# UNATTENDED orchestrator for the training-seed variance study.
#
# Runs the whole pipeline end-to-end with no interactive prompts:
#   1. run_seed_train.ps1        train RAST + STAEformer x 3 seeds x 2 datasets
#   2. run_seed_train_eval.ps1   evaluate every checkpoint (clean + sensor-block)
#   3. aggregate_train_seed.py   write mean +/- std tables (the deliverable)
#
# Each step is failure-isolated: a crash in one model/seed is logged and the
# batch continues; aggregation runs over whatever completed. Safe to launch and
# leave for the weekend. Re-running resumes (trained exp_ids are skipped).
#
# Launch:
#   powershell -ExecutionPolicy Bypass -File .\run_seed_study.ps1
# or in the background from an existing session:
#   Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File','.\run_seed_study.ps1'
#
# Watch progress:  Get-Content .\seed_study_master.log -Wait
# Final results:   train_seed_variance.md  (+ the two CSVs)
# ---------------------------------------------------------------------------

Add-Content $master "`n================ SEED STUDY START $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ================"

Add-Content $master "[STEP 1/3] $(Get-Date -Format 'HH:mm:ss')  Training (run_seed_train.ps1)"
try { & "$root\run_seed_train.ps1" } catch { Add-Content $master "  train orchestration exception: $_" }

Add-Content $master "[STEP 2/3] $(Get-Date -Format 'HH:mm:ss')  Evaluating (run_seed_train_eval.ps1)"
try { & "$root\run_seed_train_eval.ps1" } catch { Add-Content $master "  eval orchestration exception: $_" }

Add-Content $master "[STEP 3/3] $(Get-Date -Format 'HH:mm:ss')  Aggregating (aggregate_train_seed.py)"
try {
    & $condaRun run -n trafficbench python aggregate_train_seed.py 2>&1 | Add-Content $master
} catch { Add-Content $master "  aggregate exception: $_" }

$done = Test-Path "$root\train_seed_variance.md"
Add-Content $master "Deliverable train_seed_variance.md produced: $done"
Add-Content $master "================ SEED STUDY DONE  $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ================"
