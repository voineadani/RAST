$condaRun = "conda"
$root = "$PSScriptRoot"
$log  = "$root\baseline_aug.log"
Set-Location $root

# Reviewer 2c: give the strongest graph baselines RAST's identical training-time
# missingness augmentation, to test whether RAST's architecture still wins once the
# augmentation is equalized (not just vs temporal-only STAEformer+aug). Augmentation
# is enabled per model via <model>_aug.json (aug_prob=0.5, corrupting channel 0 +
# forward-fill, the same distribution RAST/STAEformer+aug use); WITHOUT the config the
# baseline is unchanged. Per dataset x model: train, then eval complete-data
# (random_point 0.0) and sensor_block 0.4 over seeds 42/43/44 -- same protocol as the
# headline benchmark, so the +aug results drop straight in beside the clean-trained
# baselines. Eval omits --config_file (aug params do not change the architecture);
# find_checkpoint selects the freshly trained <Model>_<dataset>.m. Sequential (1 GPU).

$models = @(
    @{ name = "BiTGraph"; cfg = "bitgraph_aug" },
    @{ name = "GWNET";    cfg = "gwnet_aug" },
    @{ name = "AGCRN";    cfg = "agcrn_aug" }
)

function Log($m) { Add-Content $log "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" }

Log "============================================================"
Log "BASELINE AUGMENTATION PIPELINE START"
Log "============================================================"

foreach ($ds in @("METR_LA", "PEMS_BAY")) {
  foreach ($m in $models) {
    $name = $m.name
    $cfg = $m.cfg

    Log ">>> $ds $name+aug : train (--config_file $cfg)"
    & $condaRun run -n trafficbench python run_model.py `
        --task traffic_state_pred --model $name --dataset $ds `
        --config_file $cfg 2>&1 | Add-Content $log

    Log ">>> $ds $name+aug : eval complete-data (random_point 0.0 seed42)"
    & $condaRun run -n trafficbench python run_missing_eval.py `
        --task traffic_state_pred --model $name --dataset $ds `
        --missing_type random_point --missing_rate 0.0 --missing_seed 42 2>&1 | Add-Content $log

    foreach ($seed in @(42, 43, 44)) {
      Log ">>> $ds $name+aug : eval sensor_block 0.4 seed$seed"
      & $condaRun run -n trafficbench python run_missing_eval.py `
          --task traffic_state_pred --model $name --dataset $ds `
          --missing_type sensor_block --missing_rate 0.4 --missing_seed $seed 2>&1 | Add-Content $log
    }

    Log ">>> $ds $name+aug : DONE"
  }
}

Log "============================================================"
Log "BASELINE AUGMENTATION PIPELINE DONE"
Log "============================================================"
