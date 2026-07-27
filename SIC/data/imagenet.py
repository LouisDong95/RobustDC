"""
Author: Wouter Van Gansbeke, Simon Vandenhende
Licensed under the CC BY-NC 4.0 license (https://creativecommons.org/licenses/by-nc/4.0/)
"""
import os
import torch
import numpy as np
import torchvision.datasets as datasets
import torch.utils.data as data
from PIL import Image
from utils.mypath import MyPath
from torchvision import transforms as tf
from torchvision.datasets import ImageFolder as _TVImageFolder
from glob import glob


# Datasets shipped as a flat <db>/<wnid>/*.JPEG ImageFolder (no train/val split).
# These live directly under the shared repo-root data/ dir (see utils.paths.DATA_DIR).
FLAT_FOLDER = {'imagenet_10': 'ImageNet-10', 'imagenet_dog': 'ImageNet-Dogs',
               # Tiny-ImageNet-200 is nested (train/<wnid>/images/*.JPEG); point at train/
               # and let ImageFolder recurse -> 200 classes, same stratified split as TAC.
               'imagenet_tiny': 'Tiny-ImageNet-200/train'}
TRAIN_RATIO = 0.9
SPLIT_SEED = 0


def stratified_split(targets, train_ratio=TRAIN_RATIO, seed=SPLIT_SEED):
    """Deterministic per-class train/val index split over a flat ImageFolder.

    Identical to TAC/utils/data_utils.stratified_split (train_ratio=0.9, seed=0) so
    SIC and TAC carve out the exact same test set on ImageNet-10 / ImageNet-Dogs."""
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


class ImageNetFlat(data.Dataset):
    """Flat <db>/<wnid>/*.JPEG ImageFolder (ImageNet-10 / ImageNet-Dogs) with the
    deterministic class-stratified split above. ``split`` in {'train', 'val'}.

    Returns the same sample dict as the other SIC datasets so it drops into the
    neighbors/augmented wrappers and collate_custom unchanged."""

    def __init__(self, db_name, split='train', transform=None, root=None,
                 train_ratio=TRAIN_RATIO, seed=SPLIT_SEED):
        super(ImageNetFlat, self).__init__()
        if root is None:
            root = MyPath.db_root_dir(db_name)
        folder = os.path.join(root, FLAT_FOLDER[db_name])
        base = _TVImageFolder(folder)   # sorted wnid dirs -> deterministic class ids
        all_targets = [t for _, t in base.samples]
        tr_idx, va_idx = stratified_split(all_targets, train_ratio, seed)
        keep = tr_idx if split == 'train' else va_idx
        self.samples = [base.samples[i] for i in keep]
        self.targets = [t for _, t in self.samples]
        self.classes = base.classes
        self.transform = transform
        self.split = split
        self.resize = tf.Resize(256)

    def __len__(self):
        return len(self.samples)

    def get_image(self, index):
        path, _ = self.samples[index]
        with open(path, 'rb') as f:
            img = Image.open(f).convert('RGB')
        return self.resize(img)

    def __getitem__(self, index):
        path, target = self.samples[index]
        with open(path, 'rb') as f:
            img = Image.open(f).convert('RGB')
        im_size = img.size
        class_name = self.classes[target]
        if self.transform is not None:
            img = self.transform(img)
        return {'image': img, 'target': target, 'index': index,
                'meta': {'im_size': im_size, 'index': index, 'class_name': class_name}}


class ImageNet(datasets.ImageFolder):
    def __init__(self, root=MyPath.db_root_dir('imagenet'), split='train', transform=None):
        super(ImageNet, self).__init__(root=os.path.join(root, 'ILSVRC2012_img_%s' %(split)),
                                         transform=None)
        self.transform = transform 
        self.split = split
        self.resize = tf.Resize(256)
    
    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, index):
        path, target = self.imgs[index]
        with open(path, 'rb') as f:
            img = Image.open(f).convert('RGB')
        im_size = img.size
        img = self.resize(img)

        if self.transform is not None:
            img = self.transform(img)

        out = {'image': img, 'target': target, 'meta': {'im_size': im_size, 'index': index}}

        return out

    def get_image(self, index):
        path, target = self.imgs[index]
        with open(path, 'rb') as f:
            img = Image.open(f).convert('RGB')
        img = self.resize(img) 
        return img


class ImageNetSubset(data.Dataset):
    def __init__(self, subset_file, root=MyPath.db_root_dir('imagenet'), split='train', 
                    transform=None):
        super(ImageNetSubset, self).__init__()

        self.root = os.path.join(root, 'ILSVRC2012/%s' %(split))

        self.transform = transform
        self.split = split

        # Read the subset of classes to include (sorted)
        with open(subset_file, 'r') as f:
            result = f.read().splitlines()
        subdirs, class_names = [], []
        for line in result:
            subdir, class_name = line.split(' ', 1)
            subdirs.append(subdir)
            class_names.append(class_name)

        # Gather the files (sorted)
        imgs = []
        targets = []
        if 'imagenet_tiny' in subset_file and split == 'train':
            self.root = 'path/to/tiny-imagenet-200/train'
            for i, subdir in enumerate(subdirs):
                files = sorted(glob(os.path.join(self.root, subdir, 'images','*.JPEG')))
                for f in files:
                    imgs.append((f, i))
                    targets.append(i)
        else:
            for i, subdir in enumerate(subdirs):
                files = sorted(glob(os.path.join(self.root, subdir, '*.JPEG')))
                for f in files:
                    imgs.append((f, i))
                    targets.append(i)
        self.imgs = imgs
        self.targets = targets
        self.classes = class_names
    
	# Resize
        self.resize = tf.Resize(256)

    def get_image(self, index):
        path, target = self.imgs[index]
        with open(path, 'rb') as f:
            img = Image.open(f).convert('RGB')
        img = self.resize(img) 
        return img

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, index):
        path, target = self.imgs[index]
        with open(path, 'rb') as f:
            img = Image.open(f).convert('RGB')
        im_size = img.size
        img = self.resize(img) 
        class_name = self.classes[target]

        if self.transform is not None:
            img = self.transform(img)

        out = {'image': img, 'target': target, 'meta': {'im_size': im_size, 'index': index, 'class_name': class_name}}

        return out
