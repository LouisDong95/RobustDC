# RobustDC — Adversarial Attacks and Defenses for CLIP-based Deep Clustering

Two-phase study on CLIP-based deep clustering:

1. **Attack (Phase 1)** — a shared AdvGAN generator learns a minimal image perturbation that flips the *final* cluster assignment of a frozen victim, dropping ACC/NMI/ARI.
2. **Defense (Phase 2)** — retrain-free robustness for the clustering setting: DiffPure purification, a tail-leverage detector, and the main contribution — a **set-level cross-modal Optimal-Transport (OT) consensus** that transports attacked features onto clean CLIP text prototypes.

Three victims share one attack/defense harness, selected with `--model {tac,sic,cpp}`:

| Victim | Method | Backbone |
|--------|--------|----------|
| **TAC** | Text-Aided Clustering (noun retrieval + cluster head) | CLIP ViT-B/32 |
| **SIC** | Semantic Invariance Clustering (kNN graph + head) | CLIP ViT-B/32 |
| **CPP** | Rate-reduction (MCR²/MLC) clustering | CLIP ViT-B/32 |

## Repository layout

```
run_tac.py / run_sic.py / run_cpp.py   # train each victim (attack-free)
run_attack.py                          # unified AdvGAN attack on any victim
run_robust.py                          # defense driver: score / dump / purify
attack/                                # shared attack + victims + defenses
TAC/  SIC/  CPP/                        # per-victim source + configs
experiments/                           # baseline ports (RUC/ALRDC/CDC), tables, figures
data/                                  # raw datasets + WordNetNouns.csv (shared)
results/{tac,sic,cpp}/                 # per-victim artifacts (netG.pth, logs, features)
AAAI/                                  # paper source
environment.yml / requirements.txt     # conda / pip environment
```

Datasets live in `data/` (shared across victims): `CIFAR-10`, `CIFAR-20`, `STL-10`, `ImageNet-10`, `ImageNet-Dogs`, `Tiny-ImageNet-200`, plus `WordNetNouns.csv` for TAC noun retrieval.

## Environment

A **single** env — **`robustdc`** (Python 3.10, PyTorch 2.0.1 + CUDA 11.8) — runs everything, including DiffPure. No second environment is needed.

```bash
# Option A — conda (recommended)
conda env create -f environment.yml
conda activate robustdc

# Option B — pip into a fresh Python 3.10 env
pip install -r requirements.txt
```

Notes:
- The PyTorch wheels are CUDA-11.8 builds (`torch==2.0.1+cu118`). If pip cannot resolve them, add the index:
  `pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --index-url https://download.pytorch.org/whl/cu118`
- CLIP is installed from source (OpenAI git ref), already pinned in both files.
- DiffPure uses `diffusers==0.30.0` — the newest release that coexists with the victim stack (transformers 4.31, huggingface_hub 0.36) on torch 2.0. Newer diffusers eagerly import `bitsandbytes`/`peft` (neither used here), so those are intentionally not installed.

## Usage

Run everything from the repo root. `--gpu` selects the CUDA device.

### 1. Train the victim (attack-free)

```bash
python run_tac.py  --dataset ImageNet-10                 # full TAC pipeline (steps 1→2→3)
python run_tac.py  --dataset ImageNet-10 --steps 23      # re-run only step2+step3

python run_sic.py  --dataset ImageNet-10                 # SIC: knn → sic head
python run_sic.py  --dataset ImageNet-10 --steps s       # re-train head, reuse kNN

python run_cpp.py  --dataset ImageNet-10                 # CPP: train ViT-B/32 + distill
```

### 2. Attack (Phase 1)

Trains an AdvGAN generator against the built victim; writes `netG.pth` + `run.log` to `results/<model>/<dataset>/attack_<method>/`.

```bash
python run_attack.py --model tac --dataset ImageNet-10 --method anticon --entropy_lambda 2.0
python run_attack.py --model sic --dataset ImageNet-10 --method anticon --entropy_lambda 1.0
python run_attack.py --model cpp --dataset ImageNet-10 --method anticon

# evaluate an already-trained generator (no training), fixed-head read-out:
python run_attack.py --model tac --dataset ImageNet-10 --method anticon --eval_only

# honest transductive metric: re-cluster attacked features with K-means + Hungarian
python run_attack.py --model tac --dataset ImageNet-10 --method anticon --eval_only --recompute
```

Key flags: `--eps 0.07` (L∞ budget), `--epochs 10`, `--batch_size 128`, `--method {anticon,anticon_entropy,repr,...}`.

### 3. Defense (Phase 2)

`run_robust.py --stage score` (default) computes clean/adv features on the fly and reports each defense level.

```bash
# cross-modal OT consensus (main defense) — no DiffPure cache needed:
python run_robust.py --model sic --dataset ImageNet-10 --method anticon --xmodal_ot
python run_robust.py --model tac --dataset ImageNet-10 --method anticon --xmodal_ot

# tail-leverage detector (detection rate + gated purification):
python run_robust.py --model tac --dataset ImageNet-10 --method anticon --detect
```

DiffPure (one-off image cache under `results_diffpure_cache/`), then score — all in `robustdc`:

```bash
python run_robust.py --stage dump   --model tac --dataset ImageNet-10 --method anticon
python run_robust.py --stage purify --model tac --dataset ImageNet-10 --method anticon \
      --diffpure_model lukasz-staniszewski/adm-imagenet-256x256-unconditional \
      --diffpure_subfolder unet --diffpure_sched_subfolder scheduler \
      --diffpure_time_embedding positional --diffpure_tag adm_t150_ddim20 \
      --diffpure_tstar 150 --diffpure_sampler ddim --diffpure_steps 20 --diffpure_max_bs 8
python run_robust.py --model tac --dataset ImageNet-10 --method anticon \
      --diffpure_tag adm_t150_ddim20 --detect --xmodal_ot
```

### 4. Baselines / tables

Robust-clustering baselines (RUC, ALRDC, CDC) are retrain-free reimplementations under `experiments/`, evaluated through the victim head:

```bash
python experiments/eval_head_defenses.py   # baseline / RUC / ALRDC / CDC / OT / Purify(+OT)
python experiments/make_tables.py          # paper tables
```

## Typical end-to-end

```bash
conda activate robustdc
python run_tac.py    --dataset ImageNet-10                       # 1. victim
python run_attack.py --model tac --dataset ImageNet-10 --method anticon   # 2. attack
python run_robust.py --model tac --dataset ImageNet-10 --method anticon --xmodal_ot  # 3. defend
```
