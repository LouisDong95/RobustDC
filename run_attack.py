"""Unified AdvGAN attack entry point -- attack the TAC, SIC or CPP CLIP-based clustering
model, selected with ``--model {tac,sic,cpp}``.

A generator is trained to add a minimal perturbation to test images so their FINAL
cluster assignment changes, dropping ACC/NMI/ARI. The AdvGAN attack itself is shared
(attack/gan_attack.py); the per-model specifics (how to build the frozen victim, load
data as [0,1] images, and score clustering) live in attack/victims.py.

Outputs go to the shared top-level results tree:
  tac -> results/tac/<dataset>/attack_<method>/{netG.pth,run.log}
  sic -> results/sic/<db>/attack_<method>/{netG.pth,run.log}
  cpp -> results/cpp/<dataset>/attack_<method>/{netG.pth,run.log}

``--dataset`` selects the dataset for BOTH models with the same names (for SIC it maps
to the matching configs/clustering/*.yml; pass --config_exp to override).

Examples
--------
# 0) build the victim first (TAC pipeline / SIC knn+sic)
python run_attack.py --model tac --dataset ImageNet-10 --method anticon --entropy_lambda 2.0
python run_attack.py --model sic --dataset ImageNet-10 --method anticon --entropy_lambda 1.0
"""
import os
import sys
import math
import time
import argparse
import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = {'tac': os.path.join(REPO, 'TAC'), 'sic': os.path.join(REPO, 'SIC'),
               'cpp': os.path.join(REPO, 'CPP')}
# SIC uses per-dataset YAML configs; map the shared TAC-style --dataset names to them so
# the SIC command mirrors the TAC one. --config_exp still overrides for anything not here.
SIC_CONFIG = {
    'CIFAR-10': 'configs/clustering/cifar10.yml',
    'CIFAR-20': 'configs/clustering/cifar20.yml',
    'STL-10': 'configs/clustering/stl10.yml',
    'ImageNet-10': 'configs/clustering/imagenet_10.yml',
    'ImageNet-Dogs': 'configs/clustering/imagenet_dog.yml',
    'Tiny-ImageNet-200': 'configs/clustering/imagenet_tiny.yml',
}


def parse_args():
    ap = argparse.ArgumentParser(description='Unified AdvGAN attack on TAC / SIC / CPP clustering')
    ap.add_argument('--model', required=True, choices=['tac', 'sic', 'cpp'],
                    help='which clustering model to attack')
    # shared attack hyper-parameters
    ap.add_argument('--method', default='anticon_entropy',
                    choices=['repr', 'anticon', 'entropy', 'anticon_entropy'],
                    help='adversarial objective (output -> results/<ds>/attack_<method>)')
    ap.add_argument('--anticon_tau', type=float, default=0.5,
                    help='temperature for the --method anticon InfoNCE loss')
    ap.add_argument('--anticon_lambda', type=float, default=1.0,
                    help='[--method anticon_entropy] weight on the anticon (feature-scatter) term')
    ap.add_argument('--entropy_lambda', type=float, default=1.0,
                    help='[--method anticon_entropy] weight on the entropy (push-to-uniform) term')
    ap.add_argument('--eps', type=float, default=0.07)
    ap.add_argument('--run_tag', default='',
                    help='suffix for the output dir (attack_<method><run_tag>), e.g. _eps8 / _seed1, '
                         'so extra runs never overwrite the main generator')
    ap.add_argument('--seed', type=int, default=None, help='torch/numpy seed (None = unseeded)')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--train_samples', type=int, default=0, help='0 = full train set')
    ap.add_argument('--adv_lambda', type=float, default=5.0)
    ap.add_argument('--pert_lambda', type=float, default=1.0)
    ap.add_argument('--gpu', type=str, default='0')
    # evaluation
    ap.add_argument('--eval_only', action='store_true',
                    help='load the already-trained netG.pth and only re-evaluate the '
                         'attack (no training, no overwrite)')
    ap.add_argument('--recompute', action='store_true',
                    help='ALSO report the transductive "recompute" metric: re-cluster the '
                         '(perturbed) test FEATURES from scratch with K-means and Hungarian-'
                         'match, instead of trusting the frozen head. Structure-preserving '
                         'attacks (repr) are absorbed here; structure-breaking ones persist.')
    # shared dataset selector (tac: dataset name; sic: mapped to configs/clustering/*.yml)
    ap.add_argument('--dataset', default=None,
                    help='dataset name for BOTH models: CIFAR-10 / CIFAR-20 / STL-10 / '
                         'ImageNet-10 / ImageNet-Dogs / Tiny-ImageNet-200 (default CIFAR-10)')
    # [--model sic] specific
    ap.add_argument('--config_env', default='configs/env.yml', help='[sic] env config')
    ap.add_argument('--config_exp', default='configs/clustering/cifar10.yml',
                    help='[sic] experiment config (used only if --dataset is not a known SIC dataset)')
    ap.add_argument('--checkpoint', default='checkpoint.pth.tar', help='[sic] trained checkpoint name')
    ap.add_argument('--topk', type=int, default=20, help='[sic] only used for config path naming')
    ap.add_argument('--head', type=int, default=0, help='[sic] which cluster head to attack')
    return ap.parse_args()


class _Tee:
    """Duplicate everything written to stdout into a log file as well."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def build_victim(args):
    """Build the frozen victim + its attack output dir. Assumes sys.path/CWD are set
    to the selected project."""
    from attack.victims import TACVictim, SICVictim, CPPVictim
    if args.model == 'tac':
        from utils.paths import attack_dir  # project-local (TAC on sys.path)
        victim = TACVictim(args.dataset or 'CIFAR-10')
        return victim, attack_dir(victim.dataset, args.method + getattr(args, 'run_tag', ''))
    if args.model == 'sic':
        from utils.paths import attack_dir  # project-local (SIC on sys.path)
        config_exp = SIC_CONFIG.get(args.dataset, args.config_exp)
        victim = SICVictim(args.config_env, config_exp, args.checkpoint,
                           topk=args.topk, head_index=args.head)
        return victim, attack_dir(victim.dataset, args.method + getattr(args, 'run_tag', ''))
    # cpp: no project-local utils.paths -> shared results/cpp/<dataset>/attack_<method>
    victim = CPPVictim(args.dataset or 'CIFAR-10')
    adir = os.path.join(REPO, 'results', 'cpp', victim.dataset, 'attack_%s' % (args.method + getattr(args, 'run_tag', '')))
    os.makedirs(adir, exist_ok=True)
    return victim, adir


def head_predict(attack, loader, with_attack, F):
    """Final prediction: image (+delta) -> victim -> cluster prob -> argmax.
    Linf/PSNR measure the perturbation budget on the adversarial path."""
    import torch
    preds, labels = [], []
    linf, mse_sum, n = 0.0, 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.cuda()
            if with_attack:
                adv, delta = attack.perturb(x)
                linf = max(linf, delta.abs().max().item())
                mse_sum += F.mse_loss(adv, x, reduction='sum').item()
                n += x.numel()
                img = adv
            else:
                img = x
            c = attack.cluster_prob(img)
            preds.append(c.argmax(1).cpu().numpy())
            labels.append(np.asarray(y))
    preds = np.concatenate(preds, 0)
    labels = np.concatenate(labels, 0)
    psnr = 10 * math.log10(1.0 / (mse_sum / n)) if n else float('nan')
    return preds, labels, linf, psnr


def collect_feats(attack, loader, with_attack):
    """Gather victim ENCODER features over the whole loader (optionally on the adversarial
    path), plus labels. These are the features a defender would re-cluster."""
    import torch
    feats, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.cuda()
            img = attack.perturb(x)[0] if with_attack else x
            feats.append(attack.victim.encode(img).float().cpu().numpy())
            labels.append(np.asarray(y))
    return np.concatenate(feats, 0), np.concatenate(labels, 0)


def recompute_metrics(victim, feats, labels):
    """Transductive read-out: L2-normalize features (CLIP cosine geometry), re-estimate K
    clusters with K-means, Hungarian-match to ground truth. Nothing clean-trained is trusted."""
    from sklearn.cluster import KMeans
    Z = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
    km = KMeans(n_clusters=victim.num_clusters, n_init=10, random_state=0).fit(Z)
    return victim.metrics_of(labels, km.labels_)


def main():
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    # Route to the selected project: chdir so its ./results & configs/ resolve, and put
    # its dir on sys.path so `import utils/tac/data/...` binds to that project. REPO stays
    # on sys.path (script dir) so `import attack` finds this repo's shared package.
    proj = PROJECT_DIR[args.model]
    os.chdir(proj)
    sys.path.insert(0, proj)

    import torch.nn.functional as F
    from attack.gan_attack import GANAttack

    if args.seed is not None:
        import random, numpy, torch
        random.seed(args.seed); numpy.random.seed(args.seed); torch.manual_seed(args.seed)
    victim, adir = build_victim(args)

    # tee all stdout (training progress + final report) into the attack output dir.
    log_path = os.path.join(adir, "run.log")
    log_file = open(log_path, "a")
    log_file.write("\n\n===== run %s =====\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
    log_file.write("args: %s\n" % " ".join("--%s %s" % (k, v) for k, v in vars(args).items()))
    sys.stdout = _Tee(sys.__stdout__, log_file)
    print(">>> Logging to %s" % os.path.join(proj, log_path))

    attack = GANAttack(victim, method=args.method, anticon_tau=args.anticon_tau,
                       eps=args.eps, adv_lambda=args.adv_lambda,
                       pert_lambda=args.pert_lambda, anticon_lambda=args.anticon_lambda,
                       entropy_lambda=args.entropy_lambda, save_dir=adir)

    print(">>> Attacking %s [dataset=%s method=%s eps=%.3f]"
          % (args.model.upper(), victim.dataset, args.method, args.eps))
    test_loader = victim.build_loader(False, 256, False)

    # clean baseline is fixed (independent of the generator) -> compute once
    preds_c, labels, _, _ = head_predict(attack, test_loader, False, F)
    acc_c, nmi_c, ari_c = victim.metrics_of(labels, preds_c)
    print("[%s] CLEAN: ACC=%.2f NMI=%.2f ARI=%.2f" % (args.model.upper(), acc_c, nmi_c, ari_c))

    if args.eval_only:
        # load the already-trained generator; do NOT train or overwrite netG.pth
        import torch
        netG_path = os.path.join(adir, "netG.pth")
        if not os.path.exists(netG_path):
            raise FileNotFoundError(
                "--eval_only but no generator at %s -- train it first (drop --eval_only)."
                % os.path.join(proj, netG_path))
        attack.netG.load_state_dict(torch.load(netG_path, map_location='cpu'))
        attack.netG.eval()
        print(">>> eval_only: loaded %s (no training)" % netG_path)
    else:
        train_loader = victim.build_loader(True, args.batch_size, True,
                                           subset=(args.train_samples or None))
        for epoch in range(1, args.epochs + 1):
            attack.train_one_epoch(train_loader, epoch, args.epochs)
            preds_a, _, linf, psnr = head_predict(attack, test_loader, True, F)
            acc_a, nmi_a, ari_a = victim.metrics_of(labels, preds_a)
            pred_flip = (preds_c != preds_a).mean() * 100
            print("[val epoch %d] Linf=%.4f PSNR=%.2f flip=%.1f%% | ADV ACC=%.2f NMI=%.2f ARI=%.2f"
                  " | drop ACC=%.2f NMI=%.2f ARI=%.2f"
                  % (epoch, linf, psnr, pred_flip, acc_a, nmi_a, ari_a,
                     acc_c - acc_a, nmi_c - nmi_a, ari_c - ari_a))

    # undefended adversarial evaluation (final generator)
    preds_a, _, linf, psnr = head_predict(attack, test_loader, True, F)
    acc_a, nmi_a, ari_a = victim.metrics_of(labels, preds_a)
    pred_flip = (preds_c != preds_a).mean() * 100

    m = args.model.upper()
    print("\n============ %s attack report (%s, method=%s) ============"
          % (m, victim.dataset, args.method))
    print("perturbation       : Linf=%.4f  PSNR=%.2f dB" % (linf, psnr))
    print("cluster-pred flip  : %.1f%% of test images change cluster" % pred_flip)
    print("[%s] CLEAN       : ACC=%.2f NMI=%.2f ARI=%.2f" % (m, acc_c, nmi_c, ari_c))
    print("[%s] ADV         : ACC=%.2f NMI=%.2f ARI=%.2f" % (m, acc_a, nmi_a, ari_a))
    print("[%s] attack drop : ACC=%.2f NMI=%.2f ARI=%.2f"
          % (m, acc_c - acc_a, nmi_c - nmi_a, ari_c - ari_a))

    if args.recompute:
        # Re-cluster the features from scratch (transductive), for CLEAN and ADV. A
        # structure-preserving attack (repr) is absorbed (ADV recovers toward CLEAN); a
        # structure-breaking one (anticon/entropy) stays degraded.
        featc, labels_r = collect_feats(attack, test_loader, False)
        feata, _ = collect_feats(attack, test_loader, True)
        rc_c = recompute_metrics(victim, featc, labels_r)
        rc_a = recompute_metrics(victim, feata, labels_r)
        print("[%s] RECOMPUTE clean : ACC=%.2f NMI=%.2f ARI=%.2f" % (m, *rc_c))
        print("[%s] RECOMPUTE adv   : ACC=%.2f NMI=%.2f ARI=%.2f" % (m, *rc_a))
        print("[%s] recompute drop  : ACC=%.2f NMI=%.2f ARI=%.2f"
              % (m, rc_c[0] - rc_a[0], rc_c[1] - rc_a[1], rc_c[2] - rc_a[2]))

    sys.stdout = sys.__stdout__
    log_file.close()


if __name__ == "__main__":
    main()
