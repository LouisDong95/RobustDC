"""Step 1: feature extraction with frozen CLIP.

Merges the former ``image_embedding.py`` and ``text_embedding.py``:
  * image_embedding(dataset): encode train/test images -> image_embedding_*.npy, labels_*.txt
  * text_embedding()       : encode the WordNet nouns (dataset-independent) -> shared noun space
"""
import os
import copy
import clip
import torch
import numpy as np
import pandas as pd
from utils import data_utils
from tac.models import CLIPModel
from utils.paths import DATA_DIR, tac_dir, nouns_dir

# a much smaller subset of prompts
# from https://github.com/openai/CLIP/blob/main/notebooks/Prompt_Engineering_for_ImageNet.ipynb
SIMPLE_IMAGENET_TEMPLATES = (
    lambda c: f"itap of a {c}.",
    lambda c: f"a bad photo of the {c}.",
    lambda c: f"a origami {c}.",
    lambda c: f"a photo of the large {c}.",
    lambda c: f"a {c} in a video game.",
    lambda c: f"art of the {c}.",
    lambda c: f"a photo of the small {c}.",
)

CIFAR20_COARSE_LABEL = [
    [72, 4, 95, 30, 55], [73, 32, 67, 91, 1], [92, 70, 82, 54, 62], [16, 61, 9, 10, 28],
    [51, 0, 53, 57, 83], [40, 39, 22, 87, 86], [20, 25, 94, 84, 5], [14, 24, 6, 7, 18],
    [43, 97, 42, 3, 88], [37, 17, 76, 12, 68], [49, 33, 71, 23, 60], [15, 21, 19, 31, 38],
    [75, 63, 66, 64, 34], [77, 26, 45, 99, 79], [11, 2, 35, 46, 98], [29, 93, 27, 78, 44],
    [65, 50, 74, 36, 80], [56, 52, 47, 59, 96], [8, 58, 90, 13, 48], [81, 69, 41, 89, 85],
]


def image_embedding(dataset):
    RESULT_DIR = tac_dir(dataset)
    dataloader_train, dataloader_test = data_utils.get_dataloader(
        dataset=dataset, batch_size=1024
    )
    model = CLIPModel(model_name="ViT-B/32").cuda()
    model.eval()

    def encode_loader(loader, tag):
        features, labels = [], []
        print(f"Inferring {tag} image features and labels...")
        for iteration, (x, y) in enumerate(loader):
            x = x.cuda()
            with torch.no_grad():
                feature = model.encode_image(x)
            features.append(feature.cpu().numpy())
            labels.append(y.numpy())
            if iteration % 10 == 0:
                print(f"[Iter {iteration}/{len(loader)}]")
        features = np.concatenate(features, axis=0)
        labels = np.concatenate(labels, axis=0)
        print("Feature shape:", features.shape, "Label shape:", labels.shape)
        return features, labels

    features, labels = encode_loader(dataloader_train, "train")
    features_test, labels_test = encode_loader(dataloader_test, "test")

    if dataset == "CIFAR-20":
        labels_copy = copy.deepcopy(labels)
        labels_test_copy = copy.deepcopy(labels_test)
        for i in range(20):
            for j in CIFAR20_COARSE_LABEL[i]:
                labels[labels_copy == j] = i
                labels_test[labels_test_copy == j] = i

    # Only what downstream needs: train+test embeddings (step2/step3) and test
    # labels (step3 eval). labels_train is never read downstream, so it is dropped.
    np.save(os.path.join(RESULT_DIR, "image_embedding_train.npy"), features)
    np.save(os.path.join(RESULT_DIR, "image_embedding_test.npy"), features_test)
    np.savetxt(os.path.join(RESULT_DIR, "labels_test.txt"), labels_test)


CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def _raw_loader(dataset, train, batch_size=512):
    """[0,1] images at 224x224 (no CLIP normalization), matching the space the
    adversarial generator was trained in (see attack/run_attack_tac.build_loader)."""
    import torchvision
    from utils import data_utils
    tf = data_utils.get_transforms(dataset, normalize=False)
    if dataset == "CIFAR-10":
        ds = torchvision.datasets.CIFAR10(root=DATA_DIR, train=train, download=True, transform=tf)
    elif dataset == "STL-10":
        ds = torchvision.datasets.STL10(root=DATA_DIR, split="train" if train else "test",
                                        download=True, transform=tf)
    elif dataset in ("ImageNet-10", "ImageNet-Dogs"):
        full = torchvision.datasets.ImageFolder(os.path.join(DATA_DIR, dataset), transform=tf)
        tr_idx, va_idx = data_utils.stratified_split(full.targets)
        ds = torch.utils.data.Subset(full, tr_idx if train else va_idx)
    else:
        raise NotImplementedError(dataset)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False,
                                       num_workers=8, drop_last=False)


@torch.no_grad()
def adv_image_embedding(dataset, generator, rdir, eps=0.07, perturb="both", batch_size=512):
    """Step 1 under attack: encode generator-perturbed images with frozen CLIP.

    The perturbation delta = clamp(generator(x), +-eps) is added in [0,1] pixel space
    (then clamped to [0,1]); CLIP normalization is applied afterwards in-graph, exactly
    as during attack training. Embeddings/labels are written to ``rdir`` so that step2
    and step3 can be re-run on the perturbed data.

    perturb: which split to perturb -- "both" (default), "train", or "test".
    """
    os.makedirs(rdir, exist_ok=True)
    mean, std = CLIP_MEAN.cuda(), CLIP_STD.cuda()
    model = CLIPModel(model_name="ViT-B/32").cuda()
    model.eval()
    generator = generator.cuda().eval()

    def encode_split(train, do_perturb, tag):
        feats, labs = [], []
        loader = _raw_loader(dataset, train, batch_size)
        print(f"Inferring {tag} image features (perturb={do_perturb})...")
        for it, (x, y) in enumerate(loader):
            x = x.cuda()
            if do_perturb:
                delta = torch.clamp(generator(x), -eps, eps)
                x = torch.clamp(x + delta, 0.0, 1.0)
            feat = model.encode_image((x - mean) / std)
            feats.append(feat.cpu().numpy())
            labs.append(y.numpy())
            if it % 10 == 0:
                print(f"[Iter {it}/{len(loader)}]")
        return np.concatenate(feats, 0), np.concatenate(labs, 0)

    feats_tr, labs_tr = encode_split(True, perturb in ("both", "train"), "train")
    feats_te, labs_te = encode_split(False, perturb in ("both", "test"), "test")

    np.save(os.path.join(rdir, "image_embedding_train.npy"), feats_tr)
    np.save(os.path.join(rdir, "image_embedding_test.npy"), feats_te)
    np.savetxt(os.path.join(rdir, "labels_test.txt"), labs_te)
    print("Perturbed embeddings written to", rdir)


def get_prompt(words, index, device="cuda"):
    prompt = [SIMPLE_IMAGENET_TEMPLATES[index](word) for word in words]
    text = clip.tokenize(prompt, truncate=True).to(device)
    return text


def text_embedding(batch_size=2048):
    """Encode the WordNet nouns into the shared (dataset-independent) text space."""
    NOUNS_DIR = nouns_dir()
    ensemble_path = os.path.join(NOUNS_DIR, "nouns_embedding_ensemble.npy")
    if os.path.exists(ensemble_path):
        print("Noun text space already exists, skip text_embedding:", ensemble_path)
        return

    nouns = pd.read_csv(os.path.join(DATA_DIR, "WordNetNouns.csv")).values
    nouns_num = nouns.shape[0]
    model = CLIPModel(model_name="ViT-B/32").cuda()
    model.eval()

    # Accumulate the multi-prompt ensemble in memory (no per-prompt files saved).
    embeddings = np.zeros((nouns_num, 512))
    for index in range(len(SIMPLE_IMAGENET_TEMPLATES)):
        features = []
        print("Inferring text features for index", index)
        for i in range(nouns_num // batch_size + 1):
            start = i * batch_size
            end = min(start + batch_size, nouns_num)
            nouns_batch = nouns[start:end]
            with torch.no_grad():
                prompt = get_prompt(nouns_batch[:, 0], index)
                feature = model.encode_text(prompt)
                features.append(feature.cpu().numpy())
            if i % 50 == 0:
                print(f"[Completed {i * batch_size}/{nouns_num}]")
        features = np.concatenate(features, axis=0)
        print("Feature shape:", features.shape)
        embeddings += features

    # Multi-prompt ensemble (average over templates); only the ensemble is saved.
    embeddings = embeddings / len(SIMPLE_IMAGENET_TEMPLATES)
    np.save(ensemble_path, embeddings)
