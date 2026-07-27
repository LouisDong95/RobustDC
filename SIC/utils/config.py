"""
Forked from SCAN (https://github.com/wvangansbeke/Unsupervised-Classification).
"""
import os
import yaml
from easydict import EasyDict
from utils.utils import mkdir_if_missing


# TAC-style --dataset names -> SIC experiment configs (mirrors run_attack.py). Lets knn.py /
# sic.py / the attack share one dataset name; --config_exp still overrides anything not here.
DATASET_CONFIG = {
    'CIFAR-10': 'configs/clustering/cifar10.yml',
    'CIFAR-20': 'configs/clustering/cifar20.yml',
    'STL-10': 'configs/clustering/stl10.yml',
    'ImageNet-10': 'configs/clustering/imagenet_10.yml',
    'ImageNet-Dogs': 'configs/clustering/imagenet_dog.yml',
    'Tiny-ImageNet-200': 'configs/clustering/imagenet_tiny.yml',
}


def resolve_config(dataset, config_exp='configs/clustering/cifar10.yml'):
    """Map a TAC-style --dataset name to its SIC config file (falls back to config_exp)."""
    return DATASET_CONFIG.get(dataset, config_exp)


def create_config(config_file_env, config_file_exp, topk, checkpoint='checkpoint.pth.tar'):
    # Config for environment path
    with open(config_file_env, 'r') as stream:
        root_dir = yaml.safe_load(stream)['root_dir']

    with open(config_file_exp, 'r') as stream:
        config = yaml.safe_load(stream)

    cfg = EasyDict()

    # Copy
    for k, v in config.items():
        cfg[k] = v

    cfg['num_neighbors'] = topk
    cfg['backbone'] = 'ViT-B/32'

    # Both stages (knn.py and sic.py) write into ONE per-dataset directory
    # results/<train_db_name>/sic/.
    base_dir = os.path.join(root_dir, cfg['train_db_name'])
    sic_dir = os.path.join(base_dir, 'sic')
    mkdir_if_missing(base_dir)
    mkdir_if_missing(sic_dir)

    # knn indices (knn.py)
    cfg['top{}_neighbors_train_path'.format(cfg['num_neighbors'])] = os.path.join(sic_dir,
                                                    'top{}-train-neighbors.npy'.format(cfg['num_neighbors']))
    cfg['topk_neighbors_val_path'] = os.path.join(sic_dir, 'topk-val-neighbors.npy')

    # clustering outputs (sic.py): kmeans centers + checkpoint, same dir
    cfg['clustering_dir'] = sic_dir
    cfg['clustering_checkpoint'] = os.path.join(sic_dir, checkpoint)

    return cfg
