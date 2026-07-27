import os

# Repo-root ``data/`` dir (one level above SIC/), shared across projects (TAC/SIC/...).
# Resolve from this file's location rather than the current working directory.
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(_REPO, "data")
# All generated artifacts (knn indices, clustering checkpoints, attack outputs) live in the
# shared top-level results tree ``<repo>/results/sic`` (moved out of SIC/ so results/{tac,sic,
# cpp} sit side by side). Absolute -> resolves regardless of CWD; keep configs/env.yml
# (root_dir) pointing at the same place.
RESULTS_DIR = os.path.join(_REPO, "results", "sic")


def result_dir(dataset):
    """Return (and create) the per-dataset results directory ``./results/<dataset>``."""
    d = os.path.join(RESULTS_DIR, dataset)
    os.makedirs(d, exist_ok=True)
    return d


def attack_dir(dataset, method="repr"):
    """Return (and create) the per-method attack artifact dir
    ``./results/<dataset>/attack_<method>`` (sibling of clustering/): trained
    generator (netG.pth) and run logs for that attack."""
    d = os.path.join(RESULTS_DIR, dataset, "attack_%s" % method)
    os.makedirs(d, exist_ok=True)
    return d
