import os

# Raw datasets and source resources (e.g. WordNetNouns.csv) live here. They sit
# in the repo-root ``data/`` dir (one level above TAC/), shared across projects,
# so resolve it from this file's location rather than the current directory.
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(_REPO, "data")
# All generated artifacts (embeddings, indices, clustering results) live in the shared
# top-level results tree ``<repo>/results/tac`` (moved out of TAC/ so results/{tac,sic,cpp}
# sit side by side). Absolute -> resolves regardless of CWD.
RESULTS_DIR = os.path.join(_REPO, "results", os.environ.get("TAC_VARIANT", "tac"))
# Dataset-independent noun (text space) embeddings. The text encoder is never swapped,
# so robust-encoder variants (TAC_VARIANT) share the standard noun embeddings.
NOUNS_DIR = os.path.join(_REPO, "results", "tac", "nouns")


def result_dir(dataset):
    """Return (and create) the per-dataset results directory ``./results/<dataset>``."""
    d = os.path.join(RESULTS_DIR, dataset)
    os.makedirs(d, exist_ok=True)
    return d


def tac_dir(dataset):
    """Return (and create) the TAC pipeline artifact dir ``./results/<dataset>/tac``.

    step1/step2/step3 write only what the next step needs here.
    """
    d = os.path.join(RESULTS_DIR, dataset, "tac")
    os.makedirs(d, exist_ok=True)
    return d


def attack_dir(dataset, method="repr"):
    """Return (and create) the per-method attack artifact dir
    ``./results/<dataset>/attack_<method>`` (sibling of tac/): trained generator,
    logs, and full-pipeline recompute outputs for that attack."""
    d = os.path.join(RESULTS_DIR, dataset, "attack_%s" % method)
    os.makedirs(d, exist_ok=True)
    return d


def nouns_dir():
    """Return (and create) the shared noun-embedding directory ``./results/nouns``."""
    os.makedirs(NOUNS_DIR, exist_ok=True)
    return NOUNS_DIR
