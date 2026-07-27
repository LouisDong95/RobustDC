import os

import faiss
import torchvision
import numpy as np
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import InterpolationMode
from torchvision.datasets import CIFAR10, CIFAR100, STL10, ImageFolder

from utils.paths import DATA_DIR


BICUBIC = InterpolationMode.BICUBIC
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# Datasets stored as a flat ImageFolder (<dataset>/<class>/*) with no train/val
# split. We carve out a deterministic, class-stratified split shared by the TAC
# pipeline (data_utils) and the attack loaders so their test sets match exactly.
FLAT_IMAGEFOLDER = ("ImageNet-10", "ImageNet-Dogs")
TRAIN_RATIO = 0.9
SPLIT_SEED = 0


def _convert_image_to_rgb(image):
    return image.convert("RGB")


def stratified_split(targets, train_ratio=TRAIN_RATIO, seed=SPLIT_SEED):
    """Deterministic per-class train/val index split over a flat ImageFolder."""
    targets = np.asarray(targets)
    rng = np.random.RandomState(seed)
    train_idx, val_idx = [], []
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        n_tr = int(round(len(idx) * train_ratio))
        train_idx.extend(idx[:n_tr].tolist())
        val_idx.extend(idx[n_tr:].tolist())
    return np.array(sorted(train_idx)), np.array(sorted(val_idx))


def get_transforms(dataset="CIFAR-10", normalize=True):
    """CLIP preprocessing. ``normalize=False`` omits the final Normalize so the
    attack can keep images in [0,1] and apply CLIP normalization in-graph."""
    resize = 256 if dataset in ("ImageNet-10", "ImageNet-Dogs", "ImageNet") else 224
    ops = [
        torchvision.transforms.Resize(resize, interpolation=BICUBIC),
        torchvision.transforms.CenterCrop(224),
        _convert_image_to_rgb,
        torchvision.transforms.ToTensor(),
    ]
    if normalize:
        ops.append(torchvision.transforms.Normalize(CLIP_MEAN, CLIP_STD))
    return torchvision.transforms.Compose(ops)


def get_dataloader(dataset="CIFAR-10", batch_size=4096):
    transforms = get_transforms(dataset)
    if dataset == "CIFAR-10":
        data_train = CIFAR10(
            root=DATA_DIR, train=True, download=True, transform=transforms
        )
        data_test = CIFAR10(
            root=DATA_DIR, train=False, download=True, transform=transforms
        )
    elif dataset == "CIFAR-20":
        data_train = CIFAR100(
            root=DATA_DIR, train=True, download=True, transform=transforms
        )
        data_test = CIFAR100(
            root=DATA_DIR, train=False, download=True, transform=transforms
        )
    elif dataset == "STL-10":
        data_train = STL10(
            root=DATA_DIR, split="train", download=True, transform=transforms
        )
        data_test = STL10(
            root=DATA_DIR, split="test", download=True, transform=transforms
        )
    elif dataset in FLAT_IMAGEFOLDER:
        # flat <dataset>/<class>/* folder -> deterministic class-stratified split
        full = ImageFolder(os.path.join(DATA_DIR, dataset), transform=transforms)
        tr_idx, va_idx = stratified_split(full.targets)
        data_train = Subset(full, tr_idx)
        data_test = Subset(full, va_idx)
    elif dataset == "Tiny-ImageNet-200":
        # nested <dataset>/train/<wnid>/images/* (200 classes) -> same stratified split
        full = ImageFolder(os.path.join(DATA_DIR, dataset, "train"), transform=transforms)
        tr_idx, va_idx = stratified_split(full.targets)
        data_train = Subset(full, tr_idx)
        data_test = Subset(full, va_idx)
    elif dataset == "DTD":
        data_train = ImageFolder(os.path.join(DATA_DIR, "DTD", "trainval"), transform=transforms)
        data_test = ImageFolder(os.path.join(DATA_DIR, "DTD", "test"), transform=transforms)
    elif dataset == "UCF101":
        data_train = ImageFolder(os.path.join(DATA_DIR, "UCF101", "train"), transform=transforms)
        data_test = ImageFolder(os.path.join(DATA_DIR, "UCF101", "val"), transform=transforms)
    elif dataset == "ImageNet":
        data_train = ImageFolder(os.path.join(DATA_DIR, "ImageNet", "train"), transform=transforms)
        data_test = ImageFolder(os.path.join(DATA_DIR, "ImageNet", "val"), transform=transforms)
    else:
        raise NotImplementedError

    dataloader_train = DataLoader(
        data_train, batch_size=batch_size, shuffle=False, drop_last=False
    )
    dataloader_test = DataLoader(
        data_test, batch_size=batch_size, shuffle=False, drop_last=False
    )

    return dataloader_train, dataloader_test


def mine_nearest_neighbors(features, topk=50):
    print("Computing nearest neighbors...")
    features = features.astype(np.float32)
    n, dim = features.shape[0], features.shape[1]
    index = faiss.IndexFlatIP(dim)
    index = faiss.index_cpu_to_all_gpus(index)
    index.add(features)
    distances, indices = index.search(features, topk + 1)  # Sample itself is included
    print("Nearest neighbors computed.")
    return indices[:, 1:]


class NeighborsDataset(Dataset):
    def __init__(self, dataset_text, dataset_image, indices_text, indices_image):
        super(NeighborsDataset, self).__init__()

        self.dataset_text = dataset_text
        self.dataset_image = dataset_image
        self.indices_text = indices_text
        self.indices_image = indices_image
        assert self.indices_text.shape[0] == len(self.indices_text)
        assert self.indices_image.shape[0] == len(self.indices_image)

    def __len__(self):
        return len(self.dataset_text)

    def __getitem__(self, index):
        anchor_text = self.dataset_text.__getitem__(index)
        anchor_image = self.dataset_image.__getitem__(index)
        neighbor_index_text = np.random.choice(self.indices_text[index], 1)[0]
        neighbor_text = self.dataset_text.__getitem__(neighbor_index_text)
        neighbor_index_image = np.random.choice(self.indices_image[index], 1)[0]
        neighbor_image = self.dataset_image.__getitem__(neighbor_index_image)

        return anchor_text, anchor_image, neighbor_text, neighbor_image
