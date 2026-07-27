"""Run the full TAC pipeline (step1 -> step2 -> step3) for one dataset.

This is the single entry point for the (attack-free) TAC method; the per-step
logic lives in the ``tac`` package (under ``TAC/``). Run from the repo root -- the
script inserts ``TAC/`` on the path and chdir's into it; data/results resolve via
absolute paths (``data/`` and ``results/tac/``) in ``TAC/utils/paths.py``.

Examples
--------
python run_tac.py --dataset CIFAR-10
python run_tac.py --dataset ImageNet-10 --steps 23   # only re-run step2+step3
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))          # repo root
sys.path.insert(0, os.path.join(HERE, "TAC"))              # so ``tac`` / ``utils`` resolve
os.chdir(os.path.join(HERE, "TAC"))                        # TAC code's historical CWD (results are absolute)

from tac import step1, step2, step3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CIFAR-10",
                    help="CIFAR-10 | CIFAR-20 | STL-10 | ImageNet-10 | ImageNet-Dogs | "
                         "Tiny-ImageNet-200 | ...")
    ap.add_argument("--steps", default="123",
                    help="which steps to run, e.g. '123' (all), '1', '23'")
    args = ap.parse_args()
    ds = args.steps

    if "1" in ds:
        print("==== step1: image + text embedding ====")
        step1.image_embedding(args.dataset)
        step1.text_embedding()
    if "2" in ds:
        print("==== step2: filter nouns + retrieve text ====")
        filtered = step2.filter_nouns(args.dataset)
        step2.retrieve_text(args.dataset, filtered)
    if "3" in ds:
        print("==== step3: train cluster head ====")
        step3.train_head(args.dataset)


if __name__ == "__main__":
    main()
