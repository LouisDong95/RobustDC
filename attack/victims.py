"""TAC / SIC victim adapters for the unified GANAttack (attack/gan_attack.py).

Each victim wraps a frozen CLIP-based clustering model and exposes the minimal
interface the attack needs (``encode`` / ``probs_from_feat`` / ``cluster_prob``,
``queries``) plus that project's data loaders and clustering metrics. Both feed the
CLIP backbone images normalized with the CLIP mean/std; the attack keeps images in
[0,1] and normalization happens in-graph inside ``encode``.

Project modules (``tac.*`` / ``utils.*`` / ``data.*``) are imported lazily so this
file is import-safe before the runner sets things up. The runner (run_attack.py) must
have (a) inserted the chosen project dir on sys.path and (b) chdir'd into it, so the
project's ``utils`` package and its relative ``./results`` / ``configs/`` resolve.
"""
import os
import math
import numpy as np
import torch
import torch.nn.functional as F

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
# repo root (attack/victims.py -> RobustDC) -> shared top-level results tree
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# fine CIFAR-100 label (0-99) -> coarse CIFAR-20 superclass (0-19). Mirrors
# tac.step1.CIFAR20_COARSE_LABEL EXACTLY so the attack's eval labels match the trained
# 20-way head and TAC's results/CIFAR-20/tac/labels_test.txt.
_CIFAR20_GROUPS = [
    [72, 4, 95, 30, 55], [73, 32, 67, 91, 1], [92, 70, 82, 54, 62], [16, 61, 9, 10, 28],
    [51, 0, 53, 57, 83], [40, 39, 22, 87, 86], [20, 25, 94, 84, 5], [14, 24, 6, 7, 18],
    [43, 97, 42, 3, 88], [37, 17, 76, 12, 68], [49, 33, 71, 23, 60], [15, 21, 19, 31, 38],
    [75, 63, 66, 64, 34], [77, 26, 45, 99, 79], [11, 2, 35, 46, 98], [29, 93, 27, 78, 44],
    [65, 50, 74, 36, 80], [56, 52, 47, 59, 96], [8, 58, 90, 13, 48], [81, 69, 41, 89, 85],
]
_CIFAR20_COARSE_LUT = {j: i for i, g in enumerate(_CIFAR20_GROUPS) for j in g}


class TACVictim:
    """TAC victim: frozen CLIP image encoder + trained ClusterHead (step3).

    Prediction path = ClusterHead.cluster_head_image(L2norm(CLIP(x))) -- the head
    already applies softmax over clusters. Requires TAC on sys.path + CWD=TAC."""

    CLUSTER_NUM = {"CIFAR-10": 10, "CIFAR-20": 20, "STL-10": 10,
                   "ImageNet-10": 10, "ImageNet-Dogs": 15, "Tiny-ImageNet-200": 200}

    def __init__(self, dataset, device='cuda'):
        from tac.models import CLIPModel
        from utils.paths import tac_dir
        self.device = device
        self.dataset = dataset
        self.num_clusters = self.CLUSTER_NUM[dataset]
        self.mean = CLIP_MEAN.to(device)
        self.std = CLIP_STD.to(device)
        self.queries = 0

        self.clip = CLIPModel("ViT-B/32").float().to(device).eval()
        for p in self.clip.parameters():
            p.requires_grad_(False)
        self.head = self._load_head(tac_dir(dataset), self.num_clusters)

    def _load_head(self, rdir, k):
        from tac.models import ClusterHead
        ckpt = os.path.join(rdir, "cluster_head.pth")
        if not os.path.exists(ckpt):
            raise FileNotFoundError(
                "cluster_head.pth not found in %s -- run the TAC pipeline (step3) first." % rdir)
        blob = torch.load(ckpt, map_location="cpu")
        state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
        head = ClusterHead(in_dim=512, num_clusters=k).to(self.device)
        head.load_state_dict(state)
        head.eval()
        for p in head.parameters():
            p.requires_grad_(False)
        return head

    def encode(self, x01):
        x = (x01 - self.mean) / self.std
        z = self.clip.encode_image(x)
        self.queries += 1
        return F.normalize(z.float(), dim=1)

    def probs_from_feat(self, z):
        return self.head.cluster_head_image(z)

    def cluster_prob(self, x01):
        return self.probs_from_feat(self.encode(x01))

    def build_loader(self, train, batch_size, shuffle, subset=None):
        # [0,1] images (CLIP normalization applied in-graph in encode); same
        # resize/crop and the same deterministic split as the TAC pipeline.
        import torchvision
        from utils import data_utils
        from utils.paths import DATA_DIR
        tf = data_utils.get_transforms(self.dataset, normalize=False)
        ds = self.dataset
        if ds == "CIFAR-10":
            d = torchvision.datasets.CIFAR10(root=DATA_DIR, train=train, download=True, transform=tf)
        elif ds == "CIFAR-20":
            # CIFAR-100 images with the 20 coarse superclass labels (same remap as tac.step1)
            d = torchvision.datasets.CIFAR100(root=DATA_DIR, train=train, download=True, transform=tf)
            d.targets = [_CIFAR20_COARSE_LUT[t] for t in d.targets]
        elif ds == "STL-10":
            d = torchvision.datasets.STL10(root=DATA_DIR, split="train" if train else "test",
                                           download=True, transform=tf)
        elif ds in ("ImageNet-10", "ImageNet-Dogs"):
            full = torchvision.datasets.ImageFolder(os.path.join(DATA_DIR, ds), transform=tf)
            tr_idx, va_idx = data_utils.stratified_split(full.targets)
            d = torch.utils.data.Subset(full, tr_idx if train else va_idx)
        elif ds == "Tiny-ImageNet-200":
            full = torchvision.datasets.ImageFolder(os.path.join(DATA_DIR, ds, "train"), transform=tf)
            tr_idx, va_idx = data_utils.stratified_split(full.targets)
            d = torch.utils.data.Subset(full, tr_idx if train else va_idx)
        else:
            raise NotImplementedError(ds)
        if subset is not None and subset < len(d):
            idx = np.random.RandomState(0).choice(len(d), subset, replace=False)
            d = torch.utils.data.Subset(d, idx)
        return torch.utils.data.DataLoader(d, batch_size=batch_size, shuffle=shuffle,
                                           num_workers=8, drop_last=False)

    def metrics_of(self, labels, preds):
        """ACC (hungarian via get_y_preds) / NMI / ARI in %."""
        from sklearn import metrics as skm
        from utils.eval_utils import get_y_preds
        k = self.num_clusters
        nmi = skm.normalized_mutual_info_score(labels, preds)
        ari = skm.adjusted_rand_score(labels, preds)
        acc = skm.accuracy_score(get_y_preds(labels, preds, k), labels)
        return acc * 100, nmi * 100, ari * 100


class SICVictim:
    """SIC victim: frozen CLIP backbone + trained cluster_head_i (from a checkpoint).

    Prediction path = softmax(cluster_head_i[h](CLIP(x))) on the RAW (un-normalized)
    CLIP feature -- SIC's head is a bare Linear with softmax applied externally.
    Requires SIC on sys.path + CWD=SIC."""

    def __init__(self, config_env, config_exp, checkpoint='checkpoint.pth.tar',
                 topk=20, head_index=0, device='cuda'):
        from utils.config import create_config
        self.device = device
        self.head_index = head_index
        self.mean = CLIP_MEAN.to(device)
        self.std = CLIP_STD.to(device)
        self.queries = 0

        self.p = create_config(config_env, config_exp, topk, checkpoint)
        self.dataset = self.p['train_db_name']
        self.num_clusters = self.p['num_classes']
        self.model = self._load_model(self.p, self.p['clustering_checkpoint'])

    def _load_model(self, p, ckpt_path):
        from utils.common_config import get_model
        model, _ = get_model(p)
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                "SIC checkpoint not found: %s -- train SIC first (knn.py then sic.py)." % ckpt_path)
        blob = torch.load(ckpt_path, map_location='cpu')
        state = blob['model'] if isinstance(blob, dict) and 'model' in blob else blob
        state = {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}
        model.load_state_dict(state)
        model = model.to(self.device).eval()
        for pr in model.parameters():
            pr.requires_grad_(False)
        return model

    def encode(self, x01):
        x = (x01 - self.mean) / self.std
        z = self.model.backbone.encode_image(x)
        self.queries += 1
        return z.float()

    def probs_from_feat(self, z):
        logits = self.model.cluster_head_i[self.head_index](z)
        return F.softmax(logits, dim=1)

    def cluster_prob(self, x01):
        return self.probs_from_feat(self.encode(x01))

    @staticmethod
    def _no_norm_transform():
        # CLIP preprocessing WITHOUT the final Normalize: keep images in [0,1].
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode
        return transforms.Compose([
            transforms.Resize(224, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            lambda im: im.convert("RGB"),
            transforms.ToTensor(),
        ])

    @staticmethod
    def _collate(batch):
        imgs = torch.stack([b['image'] for b in batch])
        tgts = torch.tensor([int(b['target']) for b in batch])
        return imgs, tgts

    def build_loader(self, train, batch_size, shuffle, subset=None):
        tf = self._no_norm_transform()
        db = self.p['train_db_name'] if train else self.p['val_db_name']
        if db == 'cifar-10':
            from data.cifar import CIFAR10
            ds = CIFAR10(train=train, transform=tf, download=True)
        elif db == 'cifar-20':
            from data.cifar import CIFAR20
            ds = CIFAR20(train=train, transform=tf, download=True)
        elif db == 'stl-10':
            from data.stl import STL10
            ds = STL10(split='train' if train else 'test', transform=tf, download=True)
        elif db in ('imagenet_10', 'imagenet_dog'):
            from data.imagenet import ImageNetFlat
            ds = ImageNetFlat(db, split='train' if train else 'val', transform=tf)
        elif db in ('imagenet_tiny', 'imagenet_50', 'imagenet_100', 'imagenet_200'):
            from data.imagenet import ImageNetSubset
            subset_file = './data/imagenet_subsets/%s.txt' % db
            ds = ImageNetSubset(subset_file=subset_file,
                                split='train' if train else 'val', transform=tf)
        else:
            raise NotImplementedError(db)
        if subset is not None and subset < len(ds):
            idx = np.random.RandomState(0).choice(len(ds), subset, replace=False)
            ds = torch.utils.data.Subset(ds, idx)
        return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                                           num_workers=8, drop_last=False, collate_fn=self._collate)

    def metrics_of(self, labels, preds):
        """ACC (SIC's hungarian matching) / NMI / ARI in %."""
        from sklearn import metrics as skm
        from utils.evaluate_utils import _hungarian_match
        k = self.num_clusters
        match = _hungarian_match(torch.from_numpy(preds), torch.from_numpy(labels),
                                 preds_k=k, targets_k=k)
        mapping = {int(o): int(g) for o, g in match}
        reordered = np.array([mapping[int(pp)] for pp in preds])
        acc = (reordered == labels).mean()
        nmi = skm.normalized_mutual_info_score(labels, preds)
        ari = skm.adjusted_rand_score(labels, preds)
        return acc * 100, nmi * 100, ari * 100


def _stratified_split(targets, train_ratio=0.9, seed=0):
    """Class-stratified train/val index split -- identical convention to TAC/SIC (seed=0,
    ratio=0.9) so CPP's test set is per-sample consistent with the other two victims."""
    targets = np.asarray(targets)
    rng = np.random.RandomState(seed)
    tr, va = [], []
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        n_tr = int(round(len(idx) * train_ratio))
        tr.extend(idx[:n_tr].tolist()); va.extend(idx[n_tr:].tolist())
    return sorted(tr), sorted(va)


class CPPVictim:
    """CPP victim (Chu et al., rate-reduction clustering) -- frozen CLIP ViT-B/32 + a trained
    CPPNet head (``pre_feature`` -> ``cluster`` -> 128-d L2-normalized embedding).

    CPP assigns clusters TRANSDUCTIVELY: it spectral-clusters the |logits @ logits.T| affinity
    of a whole batch -- there is no per-image K-way head. To fit the evasion-victim interface
    (a fixed predictor the attack must cross) we FREEZE an inductive proxy: K prototypes =
    K-means centroids of the CLEAN-TRAIN CPP cluster-embeddings; each image is then assigned by
    cosine-softmax (temperature ``tau``) to those prototypes. ``encode`` returns the RAW ViT-B/32
    CLIP feature (CPP feeds the backbone output straight into ``pre_feature``, no normalization).

    NOTE: needs a trained ViT-B/32 CPP checkpoint (CPP has none shipped -> train via
    ``CPP/main.py --backbone ViT-B/32``). Requires CPP on sys.path + CWD=CPP. Prototypes are
    built once from the clean train set and cached to ``results/<dataset>/cpp/prototypes.npy``.
    """

    CLUSTER_NUM = {"CIFAR-10": 10, "CIFAR-20": 20, "STL-10": 10,
                   "ImageNet-10": 10, "ImageNet-Dogs": 15, "Tiny-ImageNet-200": 200}

    def __init__(self, dataset, ckpt=None, hidden_dim=4096, z_dim=128, tau=0.5,
                 data_dir=None, device='cuda'):
        import clip
        from model.CPP_model import CPPNet
        self.device = device
        self.dataset = dataset
        self.num_clusters = self.CLUSTER_NUM[dataset]
        self.mean = CLIP_MEAN.to(device)
        self.std = CLIP_STD.to(device)
        self.tau = float(tau)
        self.queries = 0
        # shared data root (same images/split as TAC/SIC) -> repo-level ./data by default
        self.data_dir = data_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')

        self.clip = clip.load('ViT-B/32', device=device)[0].float().eval()
        for p in self.clip.parameters():
            p.requires_grad_(False)
        self.head = CPPNet(input_dim=512, hidden_dim=hidden_dim, z_dim=z_dim).to(device).eval()
        self._load_head(ckpt or os.path.join(_REPO, 'results', 'cpp', dataset, 'cpp', 'model.pt'))
        # Prefer the DISTILLED inductive head (K-way linear on the cluster-embedding, trained on
        # CPP's spectral pseudo-labels): a faithful per-image softmax so entropy/repr apply
        # natively. Fall back to the K-means-centroid proxy only if head.pt is absent.
        import torch.nn as nn
        self.clf, self.prototypes = None, None
        clf_path = os.path.join(_REPO, 'results', 'cpp', dataset, 'cpp', 'head.pt')
        if os.path.exists(clf_path):
            self.clf = nn.Linear(hidden_dim, self.num_clusters).to(device).eval()  # reads pre_feature
            self.clf.load_state_dict(torch.load(clf_path, map_location='cpu'))
            for p in self.clf.parameters():
                p.requires_grad_(False)
        else:
            self.prototypes = self._load_or_build_prototypes(z_dim)  # [K, z_dim] fallback proxy

    def _load_head(self, ckpt):
        if not os.path.exists(ckpt):
            raise FileNotFoundError(
                'CPP checkpoint not found: %s -- train it first:\n  cd CPP && python main.py '
                '--backbone ViT-B/32 --data %s --n_clusters %d' % (ckpt, self.dataset, self.num_clusters))
        blob = torch.load(ckpt, map_location='cpu')
        state = blob['state_dict'] if isinstance(blob, dict) and 'state_dict' in blob else blob
        state = {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}
        state = {k: v for k, v in state.items() if not k.startswith('backbone.')}  # CPPNet is backbone-free
        self.head.load_state_dict(state, strict=False)
        for p in self.head.parameters():
            p.requires_grad_(False)

    def encode(self, x01):
        # RAW ViT-B/32 CLIP feature (CPP's pre_feature consumes the un-normalized backbone output)
        x = (x01 - self.mean) / self.std
        z = self.clip.encode_image(x)
        self.queries += 1
        return z.float()

    def _cluster_embed(self, z):
        # CPPNet.forward returns (Z_subspace, logits); the affinity/assignment uses ``logits``
        _, logits = self.head(z)
        return F.normalize(logits.float(), dim=1)

    def probs_from_feat(self, z):
        if self.clf is not None:                         # distilled per-image head on pre_feature
            return F.softmax(self.clf(self.head.pre_feature(z)), dim=1)
        e = self._cluster_embed(z)                       # [B, z_dim] normalized (fallback proxy)
        return F.softmax((e @ self.prototypes.t()) / self.tau, dim=1)

    def cluster_prob(self, x01):
        return self.probs_from_feat(self.encode(x01))

    def _load_or_build_prototypes(self, z_dim):
        cache = os.path.join(_REPO, 'results', 'cpp', self.dataset, 'cpp', 'prototypes.npy')
        if os.path.exists(cache):
            P = np.load(cache).astype(np.float32)
            return F.normalize(torch.from_numpy(P).to(self.device), dim=1)
        # build once: cluster-embed the clean TRAIN set, K-means -> K prototypes (CPP's own
        # spectral clustering is O(N^2) and batch-wise; K-means on the embeddings is the
        # scalable inductive stand-in that fixes a per-image predictor).
        from sklearn.cluster import KMeans
        loader = self.build_loader(True, 256, False)
        embs = []
        with torch.no_grad():
            for x, _ in loader:
                embs.append(self._cluster_embed(self.encode(x.to(self.device))).cpu())
        E = torch.cat(embs).numpy()
        km = KMeans(n_clusters=self.num_clusters, n_init=10, random_state=0).fit(E)
        P = km.cluster_centers_.astype(np.float32)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.save(cache, P)
        return F.normalize(torch.from_numpy(P).to(self.device), dim=1)

    def build_loader(self, train, batch_size, shuffle, subset=None):
        # same images + CLIP transforms + stratified split (seed=0) as TACVictim
        import torchvision
        from torchvision.transforms import InterpolationMode
        tf = torchvision.transforms.Compose([
            torchvision.transforms.Resize(224, interpolation=InterpolationMode.BICUBIC),
            torchvision.transforms.CenterCrop(224),
            lambda im: im.convert('RGB'),
            torchvision.transforms.ToTensor(),
        ])
        ds = self.dataset
        DATA = self.data_dir
        if ds == 'CIFAR-10':
            d = torchvision.datasets.CIFAR10(root=DATA, train=train, download=True, transform=tf)
        elif ds == 'CIFAR-20':
            d = torchvision.datasets.CIFAR100(root=DATA, train=train, download=True, transform=tf)
            d.targets = [_CIFAR20_COARSE_LUT[t] for t in d.targets]
        elif ds == 'STL-10':
            d = torchvision.datasets.STL10(root=DATA, split='train' if train else 'test',
                                           download=True, transform=tf)
        elif ds in ('ImageNet-10', 'ImageNet-Dogs'):
            full = torchvision.datasets.ImageFolder(os.path.join(DATA, ds), transform=tf)
            tr_idx, va_idx = _stratified_split(full.targets)
            d = torch.utils.data.Subset(full, tr_idx if train else va_idx)
        elif ds == 'Tiny-ImageNet-200':
            full = torchvision.datasets.ImageFolder(os.path.join(DATA, ds, 'train'), transform=tf)
            tr_idx, va_idx = _stratified_split(full.targets)
            d = torch.utils.data.Subset(full, tr_idx if train else va_idx)
        else:
            raise NotImplementedError(ds)
        if subset is not None and subset < len(d):
            idx = np.random.RandomState(0).choice(len(d), subset, replace=False)
            d = torch.utils.data.Subset(d, idx)
        return torch.utils.data.DataLoader(d, batch_size=batch_size, shuffle=shuffle,
                                           num_workers=8, drop_last=False)

    def metrics_of(self, labels, preds):
        """ACC (hungarian) / NMI / ARI in %."""
        from sklearn import metrics as skm
        from scipy.optimize import linear_sum_assignment
        k = self.num_clusters
        w = np.zeros((k, k), dtype=np.int64)
        for p, t in zip(preds.astype(int), labels.astype(int)):
            w[p, t] += 1
        r, c = linear_sum_assignment(-w)
        mapping = {int(ri): int(ci) for ri, ci in zip(r, c)}
        reordered = np.array([mapping[int(pp)] for pp in preds])
        acc = (reordered == labels).mean()
        nmi = skm.normalized_mutual_info_score(labels, preds)
        ari = skm.adjusted_rand_score(labels, preds)
        return acc * 100, nmi * 100, ari * 100
