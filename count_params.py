import sys, os
os.environ['CUDA_VISIBLE_DEVICES'] = ''

from libcity.config import ConfigParser
from libcity.data import get_dataset
from libcity.utils import get_model

models = ['GRU', 'STGCN', 'DCRNN', 'GWNET', 'AGCRN', 'ASTGCN']
datasets = ['METR_LA', 'PEMS_BAY']

results = {}
for ds in datasets:
    for m in models:
        try:
            config = ConfigParser('traffic_state_pred', m, ds,
                                  config_file=None, saved_model=False, train=False,
                                  other_args={'gpu': False})
            dataset_obj = get_dataset(config)
            _, _, _ = dataset_obj.get_data()
            data_feature = dataset_obj.get_data_feature()
            model_obj = get_model(config, data_feature)
            n_params = sum(p.numel() for p in model_obj.parameters() if p.requires_grad)
            results[(m, ds)] = n_params
            print(f'{m:8s} {ds:8s}: {n_params:,}')
        except Exception as e:
            print(f'{m:8s} {ds:8s}: ERROR - {e}')
