# Semantic-Enhanced Image Clustering (SIC)

This is the code for the paper "Semantic-Enhanced Image Clustering" (AAAI 2023)

<div align=center><img src="figures/framework.png" width = "70%"/></div>

# Installation
- Step 1. Create a conda environment and activate it.
```shell
conda create --name SIC python=3.7
conda activate SIC
```
- Step 2. pip 
```shell
pip install -r requirement.txt
```

## Configuration

Save in the ''configs'' directory.

## Train && Test

After setting the configuration, to start training.

firstly, run knn.py to get knn indices.
> python knn.py --config_env  configs/env.yml --config_exp configs/clustering/scan_cifar10.yml

then, run 
> python sic.py --config_env  configs/env.yml --config_exp configs/clustering/scan_cifar10.yml


# Adversarial attack

An AdvGAN-style attack on the final cluster assignment (ported from `TAC/`). It trains
a generator that adds a minimal perturbation to test images so their final cluster
assignment changes, dropping ACC/NMI/ARI. The target is the trained SIC checkpoint
(`results/<db>/clustering/<checkpoint>`); prediction uses the image head exactly as
SIC's evaluation does (`argmax(softmax(cluster_head_i(CLIP(x))))`).

```
attack/
  gan_attack_sic.py  # GANAttackSIC (generator + discriminator + losses), adapted to SIC
  models_adv.py      # Generator / Discriminator (shared with TAC)
run_attack.py        # train the generator, validate the attack each epoch (fixed head)
utils/paths.py       # DATA_DIR (shared repo-root data/) + results/<db>/attack_<method> helper
```

Train SIC first (`knn.py` then `sic.py`), then:

```bash
# repr: maximize ||c(x+δ)-c(x)||^2 on the cluster softmax (output -> results/<db>/attack_repr)
python run_attack.py --config_exp configs/clustering/cifar10.yml --epochs 20
# anticon: anti-contrastive scatter on the CLIP feature
python run_attack.py --config_exp configs/clustering/cifar10.yml --method anticon --pert_lambda 0
```

# Dataset

Datasets live in the shared repo-root `data/` dir (resolved by `utils/paths.DATA_DIR`,
used by `utils/mypath.MyPath`), shared with the other projects in this repo.
CIFAR-10, CIFAR-100, STL-10 will be automatically downloaded by Pytorch.

**ImageNet-10 / ImageNet-Dogs** (`train_db_name: imagenet_10` / `imagenet_dog`, configs
`configs/clustering/imagenet_10.yml` etc.) are read from the flat `data/ImageNet-10/<wnid>/*`
and `data/ImageNet-Dogs/<wnid>/*` ImageFolders via `data.imagenet.ImageNetFlat`, which
carves a deterministic class-stratified 90/10 train/val split (`train_ratio=0.9, seed=0`)
**identical to TAC's**, so both projects evaluate on the exact same test set. (The other
`imagenet_*` subsets still use `ImageNetSubset` on a full ILSVRC2012 tree.) Tiny-ImageNet can be downloaded from http://cs231n.stanford.edu/tiny-imagenet-200.zip. For ImageNet-10 and ImageNet-dogs, we provided their description in the "dataset" folder.

# Citation

If you find SIC useful in your research, please cite:
```

@inproceedings{cai2023semantic,
author       = {Shaotian Cai and
          Liping Qiu and
          Xiaojun Chen and
          Qin Zhang and
          Longteng Chen},
title        = {Semantic-Enhanced Image Clustering},
booktitle    = {Proceedings of the AAAI Conference on Artificial Intelligence 2023},
pages        = {6869--6878},
year         = {2023}
}

```

