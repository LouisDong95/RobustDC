"""run_sic.py -- run the SIC base-model pipeline (knn -> sic) for one dataset.

Single entry point mirroring TAC's ``run_tac.py``: it runs ``SIC/knn.py`` (mine the
top-k nearest-neighbour indices) and then ``SIC/sic.py`` (train the clustering head
``cluster_head_i``) back-to-back. Both scripts parse args at import time and resolve
relative ``configs/`` paths, so they are invoked as subprocesses with CWD = SIC.

The shared ``--dataset`` name (TAC-style, e.g. ImageNet-10) is passed straight through;
SIC's ``resolve_config`` maps it to ``configs/clustering/*.yml``. SIC training
hyper-parameters are forwarded ONLY when you set them explicitly, so ``sic.py``'s own
per-dataset defaults still apply otherwise (see SIC Table 2 for the tuned values).

Examples
--------
python run_sic.py --dataset ImageNet-10
python run_sic.py --dataset STL-10 --gpu 0 --lr 1e-4 --entropy_weight 5.0
python run_sic.py --dataset ImageNet-10 --steps s      # only re-train (reuse knn indices)
"""
import os
import sys
import argparse
import subprocess

REPO = os.path.dirname(os.path.abspath(__file__))
SIC_DIR = os.path.join(REPO, 'SIC')


def parse_args():
    ap = argparse.ArgumentParser(description='Run the SIC base-model pipeline (knn -> sic)')
    ap.add_argument('--dataset', default='ImageNet-10',
                    help='CIFAR-10 / CIFAR-20 / STL-10 / ImageNet-10 / ImageNet-Dogs / '
                         'Tiny-ImageNet-200 (mapped to a SIC config)')
    ap.add_argument('--steps', default='ks',
                    help="which stages to run: 'ks' (knn then sic, default), 'k' (knn only), "
                         "'s' (sic only)")
    ap.add_argument('--gpu', type=str, default='0')
    ap.add_argument('--topk', type=int, default=20, help='k for the kNN graph (both stages)')
    ap.add_argument('--config_env', default='configs/env.yml')
    ap.add_argument('--config_exp', default='configs/clustering/cifar10.yml',
                    help='used only if --dataset is not a known SIC dataset')
    # SIC training hyper-parameters -- forwarded ONLY if set (None = keep sic.py's default)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--gamma_u', type=float, default=None)
    ap.add_argument('--gamma_r', type=int, default=None)
    ap.add_argument('--xi_c', type=str, default=None)
    ap.add_argument('--xi_a', type=int, default=None)
    ap.add_argument('--entropy_weight', type=float, default=None)
    ap.add_argument('--ce_weight', type=float, default=None)
    ap.add_argument('--center_init', action='store_true', help='k-means init for the fc layer')
    ap.add_argument('--checkpoint', type=str, default='checkpoint.pth.tar')
    return ap.parse_args()


def _run(script, extra):
    cmd = [sys.executable, script,
           '--dataset', args.dataset, '--gpu', args.gpu, '--topk', str(args.topk),
           '--config_env', args.config_env, '--config_exp', args.config_exp] + extra
    print('\n>>> [%s] %s' % (SIC_DIR, ' '.join(cmd)))
    r = subprocess.run(cmd, cwd=SIC_DIR)
    if r.returncode != 0:
        sys.exit('!!! %s failed (exit %d) -- aborting pipeline' % (script, r.returncode))


if __name__ == '__main__':
    args = parse_args()
    if not os.path.isdir(SIC_DIR):
        sys.exit('SIC project dir not found: %s' % SIC_DIR)

    if 'k' in args.steps:
        print('==== stage knn: mine top-%d nearest-neighbour indices ====' % args.topk)
        _run('knn.py', [])

    if 's' in args.steps:
        print('==== stage sic: train clustering head cluster_head_i ====')
        opt = []
        for name in ('lr', 'gamma_u', 'gamma_r', 'xi_c', 'xi_a', 'entropy_weight', 'ce_weight'):
            v = getattr(args, name)
            if v is not None:
                opt += ['--%s' % name, str(v)]
        if args.center_init:
            opt.append('--center_init')
        opt += ['--checkpoint', args.checkpoint]
        _run('sic.py', opt)

    print('\n==== SIC pipeline done (%s) -> results/sic/<db>/sic/ ====' % args.dataset)
