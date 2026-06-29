$condaRun = "conda"
$log = "$PSScriptRoot\new_models_train.log"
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

Run-Train "STAEformer"        "METR_LA"
Run-Train "STAEformer"        "PEMS_BAY"
Run-Train "BiTGraph"          "METR_LA"
Run-Train "BiTGraph"          "PEMS_BAY"
Run-Train "DyAdapTransformer" "METR_LA"
Run-Train "DyAdapTransformer" "PEMS_BAY"

Add-Content $log "`n[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] ALL NEW MODEL TRAINING DONE"
