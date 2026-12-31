# Detect, Purify, Correct: Robust Deep Clustering Against Separability Attacks

## 1. Overview

### Abstract

Externally guided deep clustering attains near-supervised accuracy by matching images against text in a frozen vision–language embedding space, yet this accuracy rests on two fragile properties: representation discriminability and cluster separability. We show that attacks targeting both properties sharply degrade three mainstream methods on all five benchmarks, with perturbations imperceptible to the human eye. Existing robust clustering methods barely improve over no defense, because their robustness mechanisms depend on a sample's neighborhood, which is exactly what the attack corrupts. Our key observation is a modality asymmetry in the attack, which can only perturb the images and never touches the text, so the text prototypes, together with the feature subspace established during training, remain clean. Anchoring on these, we propose RobustDC, a three-stage detect–purify–correct defense requiring neither labels nor attack examples, which first detects tampered inputs by their energy outside the clean subspace, then denoises them, and finally rectifies the remaining erroneous assignments by re-aligning samples with the clean text prototypes through cross-modal optimal transport. Across fifteen configurations, RobustDC consistently provides the most robust defense, improving the accuracy of attacked ImageNet-10 from 51.0% to 93.3%.

### Main results

Clustering accuracy (ACC, %) reported in the paper. The defended setting applies DiffPure to all attacked images before cross-modal OT.

| Model | Setting | CIFAR-10 | CIFAR-20 | STL-10 | ImageNet-10 | ImageNet-Dogs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TAC | Clean | 91.7 | 58.5 | 98.3 | 99.5 | 84.0 |
| TAC | Attacked | 16.9 | 11.6 | 36.4 | 51.0 | 25.2 |
| TAC | **Defended** | **82.5** | **43.1** | **80.1** | **93.3** | **58.0** |
| SIC | Clean | 71.4 | 48.5 | 85.9 | 99.7 | 53.3 |
| SIC | Attacked | 16.1 | 9.6 | 38.4 | 63.7 | 13.0 |
| SIC | **Defended** | **69.1** | **39.2** | **69.8** | **91.8** | **41.0** |
| CPP | Clean | 80.4 | 44.6 | 93.8 | 98.2 | 33.4 |
| CPP | Attacked | 13.3 | 10.4 | 31.2 | 43.2 | 10.8 |
| CPP | **Defended** | **73.2** | **35.6** | **76.2** | **93.2** | **31.5** |

## 2. Running RobustDC

### Environment

Use [uv](https://docs.astral.sh/uv/) on Linux with an NVIDIA GPU and a CUDA 11.8-compatible driver.

```bash
git clone https://github.com/LouisDong95/RobustDC.git
cd RobustDC
uv venv --python 3.10
source .venv/bin/activate
uv pip install --torch-backend cu118 -r requirements.txt
```

### Pretrained models

```bash
# CLIP ViT-B/32
python -c "import clip; clip.load('ViT-B/32', device='cpu')"

# DiffPure for ImageNet-10, ImageNet-Dogs and STL-10
python -c "from huggingface_hub import snapshot_download; snapshot_download('lukasz-staniszewski/adm-imagenet-256x256-unconditional', allow_patterns=['unet/*', 'scheduler/*'])"

# DiffPure for CIFAR-10 and CIFAR-20 only
python -c "from huggingface_hub import snapshot_download; snapshot_download('google/ddpm-cifar10-32')"
```

### Run experiments

**TAC on ImageNet-10** requires `data/ImageNet-10/` and `data/WordNetNouns.csv`. The pipeline purifies only flagged images, so results may differ from the table.

```bash
# 1. Train TAC
python run_tac.py --dataset ImageNet-10

# 2. Train the attack generator
python run_attack.py --model tac --dataset ImageNet-10

# 3. Detect, selectively purify, and correct with OT
python run_robust.py --model tac --dataset ImageNet-10 --stage pipeline
```
