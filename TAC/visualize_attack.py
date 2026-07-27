"""Visualize the adversarial perturbation: original vs. perturbed images.

Loads a trained generator (results/<dataset>/attack/netG_<mode>.pth) and, for a
selectable number of samples, plots three columns:
  original | perturbed (x+delta) | perturbation (signed, amplified)
Each row is annotated with its Linf and whether the final cluster prediction flips.

Run from the project root.

Examples
--------
python visualize_attack.py --dataset ImageNet-10 --num 8
python visualize_attack.py --dataset ImageNet-10 --num 12 --seed 1 --output myvis.png
"""
import os
import sys
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)   # repo root, for the shared attack/ package

from attack.gan_attack import GANAttack
from attack.victims import TACVictim
from utils.paths import attack_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ImageNet-10")
    ap.add_argument("--method", default="repr",
                    choices=["repr", "anticon", "entropy", "anticon_entropy"])
    ap.add_argument("--num", type=int, default=8, help="number of samples to visualize")
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0, help="which random samples to pick")
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--netG", default=None, help="generator .pth (default: results/<ds>/attack_<method>/netG.pth)")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    ds = args.dataset
    adir = attack_dir(ds, args.method)
    netG_path = args.netG or os.path.join(adir, "netG.pth")
    if not os.path.exists(netG_path):
        raise FileNotFoundError(
            "%s not found -- train it first: python run_attack.py --model tac --dataset %s --method %s"
            % (netG_path, ds, args.method))

    # frozen TAC victim (CLIP + trained head) + trained generator (reuse the attack object)
    victim = TACVictim(ds)
    attack = GANAttack(victim, method=args.method, eps=args.eps, save_dir=adir)
    attack.netG.load_state_dict(torch.load(netG_path, map_location="cpu"))
    attack.netG.eval()

    # grab `num` random samples from the requested split
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    loader = victim.build_loader(train=(args.split == "train"),
                                 batch_size=args.num, shuffle=True)
    x, y = next(iter(loader))
    x = x.cuda()

    with torch.no_grad():
        adv, delta = attack.perturb(x)
        pred_clean = attack.cluster_prob(x).argmax(1).cpu().numpy()
        pred_adv = attack.cluster_prob(adv).argmax(1).cpu().numpy()

    x_np = x.cpu().numpy().transpose(0, 2, 3, 1)          # [N,H,W,3] in [0,1]
    adv_np = adv.cpu().numpy().transpose(0, 2, 3, 1)
    d_np = delta.cpu().numpy().transpose(0, 2, 3, 1)
    d_vis = np.clip(d_np / (2 * args.eps) + 0.5, 0, 1)    # signed perturbation, gray=0

    n = args.num
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = axes[None, :]
    col_titles = ["original", "perturbed (x+δ)", "perturbation (×%.0f, signed)" % (1 / args.eps)]
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=11)
    for i in range(n):
        linf = np.abs(d_np[i]).max()
        flipped = pred_clean[i] != pred_adv[i]
        for j, img in enumerate((x_np[i], adv_np[i], d_vis[i])):
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
        tag = "FLIP %d→%d" % (pred_clean[i], pred_adv[i]) if flipped else "same (%d)" % pred_clean[i]
        axes[i, 0].set_ylabel("Linf=%.3f\n%s" % (linf, tag),
                              color=("red" if flipped else "black"), fontsize=9)

    flips = int((pred_clean != pred_adv).sum())
    fig.suptitle("%s  %s  eps=%.3f  |  %d/%d cluster preds flipped"
                 % (ds, args.method, args.eps, flips, n), fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.99])

    out = args.output or os.path.join(adir, "vis_n%d.png" % n)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print("saved %s  (%d/%d flipped)" % (out, flips, n))


if __name__ == "__main__":
    main()
