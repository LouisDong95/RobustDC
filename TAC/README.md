# TAC + Adversarial Attack

Image clustering with CLIP external guidance (TAC), plus an AdvGAN-style adversarial
attack on the final cluster assignment. Run all scripts from this project root so the
relative `./data` and `./results` paths resolve.

## Layout

```
run_pipeline.py      # single entry point: run TAC step1 -> step2 -> step3
run_attack.py        # train an AdvGAN generator, validate attack each epoch (fixed head)
run_recompute.py     # full-pipeline recompute attack (perturb -> rerun step1/2/3)

tac/                 # TAC method
  step1.py           #   image + text (WordNet noun) embeddings
  step2.py           #   filter nouns (image centers) + retrieve text counterparts
  step3.py           #   train the cluster head
  models.py          #   CLIPModel, ClusterHead

attack/              # attack implementation (library)
  gan_attack_tac.py  #   GANAttackTAC (generator + discriminator + losses)
  models_adv.py      #   Generator / Discriminator

utils/               # shared helpers
  paths.py           #   results/<dataset>/{tac,attack} path helpers
  data_utils.py      #   loaders, CLIP transforms, deterministic train/val split
  eval_utils.py      #   clustering metrics (ACC/NMI/ARI)
  loss_utils.py      #   distillation / consistency / entropy losses

data/                # symlinks to the datasets
results/<dataset>/
  tac/               #   pipeline artifacts (embeddings, retrieved text, cluster_head.pth)
  attack/            #   generators (netG_<mode>.pth), logs, recompute outputs
```

## Usage

```bash
# 1) TAC pipeline (set the dataset; --steps lets you re-run a subset)
python run_pipeline.py --dataset CIFAR-10            # runs step1+2+3
python run_pipeline.py --dataset ImageNet-10 --steps 23

# 2) Adversarial attack on the trained cluster head (needs results/<ds>/tac/cluster_head.pth)
python run_attack.py --mode repr --epochs 20         # Robustness-faithful reproduction
python run_attack.py --mode match_targeted --epochs 20

# 3) Full-pipeline recompute attack (uses the generator saved by run_attack)
python run_recompute.py --mode repr
```

## Datasets

CIFAR-10/-20 and STL-10 download automatically. ImageNet-10 and ImageNet-Dogs are
flat `<dataset>/<class>/*` ImageFolders (symlinked under `data/`); they are split into
train/val with a deterministic, class-stratified 90/10 split shared by the pipeline and
the attack (`utils/data_utils.stratified_split`, `TRAIN_RATIO` / `SPLIT_SEED`).
