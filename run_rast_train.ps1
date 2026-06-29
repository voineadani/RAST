$condaRun = "conda"
$log = "$PSScriptRoot\rast_train.log"
Set-Location "$PSScriptRoot"

function Run-Train($model, $dataset) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content $log "[$ts] START $model $dataset"
    & $condaRun run -n trafficbench python run_model.py `
        --task traffic_state_pred `
        --model $model `
        --dataset $dataset `
        2>&1 | Add-Content $log
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content $log "[$ts2] DONE  $model $dataset`n"
}

Run-Train "RAST" "METR_LA"
Run-Train "RAST" "PEMS_BAY"

Add-Content $log "`n[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] ALL RAST TRAINING DONE"
