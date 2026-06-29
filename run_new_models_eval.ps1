$condaRun = "conda"
$log = "$PSScriptRoot\new_models_eval.log"
Set-Location "$PSScriptRoot"

function Run-Eval($model, $dataset, $mtype, $rate, $seed) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content $log "[$ts] START $model $dataset $mtype $rate seed$seed"
    & $condaRun run -n trafficbench python run_missing_eval.py `
        --task traffic_state_pred `
        --model $model --dataset $dataset `
        --missing_type $mtype --missing_rate $rate --missing_seed $seed `
        2>&1 | Add-Content $log
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content $log "[$ts2] DONE  $model $dataset $mtype $rate seed$seed`n"
}

foreach ($model in @("STAEformer", "BiTGraph", "DyAdapTransformer")) {
    foreach ($ds in @("METR_LA", "PEMS_BAY")) {
        # Baseline
        Run-Eval $model $ds "random_point" 0.0 42
        # Random point
        foreach ($r in @(0.1, 0.2, 0.4)) {
            Run-Eval $model $ds "random_point" $r 42
        }
        # Sensor block (3 seeds)
        foreach ($seed in @(42, 43, 44)) {
            foreach ($r in @(0.1, 0.2, 0.4)) {
                Run-Eval $model $ds "sensor_block" $r $seed
            }
        }
    }
}

Add-Content $log "`n[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] ALL NEW MODEL EVAL DONE"
