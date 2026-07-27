"""run_cpp.py -- train a CPP clustering head (ViT-B/32 backbone) on the SHARED train split.

CPP (Chu et al., rate-reduction clustering) ships no checkpoint and its own data pipeline
uses a different split than TAC/SIC. This driver trains a backbone-free ``CPPNet`` on CLIP
ViT-B/32 features of the SAME stratified test/train split TAC/SIC use, so CPP becomes a third
victim consistent with the other two (see attack/victims.py::CPPVictim). It reuses CPP's own
MLC / Sinkhorn training loop (CPP/loss, CPP/model), only swapping in our data.

Output: results/cpp/<dataset>/cpp/model.pt  (loaded by CPPVictim).

Example
-------
python run_cpp.py --dataset ImageNet-10 --epochs 50 --warmup 20
"""
import os
import sys
import argparse
import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
CPP_DIR = os.path.join(REPO, 'CPP')
CLUSTER_NUM = {"CIFAR-10": 10, "CIFAR-20": 20, "STL-10": 10,
               "ImageNet-10": 10, "ImageNet-Dogs": 15, "Tiny-ImageNet-200": 200}


def parse_args():
    ap = argparse.ArgumentParser(description='Train CPP (ViT-B/32) on the shared split')
    ap.add_argument('--dataset', default='ImageNet-10')
    ap.add_argument('--n_clusters', type=int, default=None, help='default: per-dataset K')
    ap.add_argument('--hidden_dim', type=int, default=4096)
    ap.add_argument('--z_dim', type=int, default=128)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--warmup', type=int, default=20, help='warmup STEPS (coding-rate expansion)')
    ap.add_argument('--bs', type=int, default=2000)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--lr_c', type=float, default=2e-3)
    ap.add_argument('--eps', type=float, default=0.1, help='eps^2 for the MCR2/MLC objective')
    ap.add_argument('--pieta', type=float, default=0.175)
    ap.add_argument('--piiter', type=int, default=5)
    ap.add_argument('--pigam', type=float, default=0.05)
    ap.add_argument('--wd1', type=float, default=1e-4)
    ap.add_argument('--wd2', type=float, default=5e-3)
    ap.add_argument('--gpu', type=str, default='0')
    ap.add_argument('--seed', type=int, default=42)
    # distillation: CPP spectral clustering (pseudo-labels) -> inductive K-way head
    ap.add_argument('--distill_sub', type=int, default=6000,
                    help='#samples for CPP spectral clustering that produces pseudo-labels')
    ap.add_argument('--distill_epochs', type=int, default=400)
    return ap.parse_args()


def _hungarian_acc(pred, labels, k):
    from scipy.optimize import linear_sum_assignment
    pred = np.asarray(pred).astype(int); labels = np.asarray(labels).astype(int)
    w = np.zeros((k, k), np.int64)
    for p, t in zip(pred, labels):
        w[p, t] += 1
    r, c = linear_sum_assignment(-w)
    m = {int(ri): int(ci) for ri, ci in zip(r, c)}
    return float((np.array([m[int(p)] for p in pred]) == labels).mean()) * 100


def main():
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    K = args.n_clusters or CLUSTER_NUM[args.dataset]
    os.chdir(CPP_DIR)
    sys.path.insert(0, CPP_DIR)
    sys.path.insert(0, REPO)

    import torch
    import torch.optim as optim
    import torch.nn.functional as F
    import clip
    from model.CPP_model import CPPNet
    from model.sink_distance import SinkhornDistance
    from loss.loss_fn import MLCLoss, TotalCodingRate
    from metrics.clustering import spectral_clustering_metrics
    from attack.victims import CPPVictim, CLIP_MEAN, CLIP_STD, _stratified_split  # shared loader helpers

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = 'cuda'
    mean, std = CLIP_MEAN.to(dev), CLIP_STD.to(dev)
    clip_model = clip.load('ViT-B/32', device=dev)[0].float().eval()
    for p in clip_model.parameters():
        p.requires_grad_(False)

    # ---- extract RAW ViT-B/32 CLIP features on the shared split (same as CPPVictim.encode) ----
    #   reuse CPPVictim.build_loader purely as a dataset builder (no ckpt needed)
    def extract(train):
        loader = CPPVictim.build_loader(_LoaderCfg(args.dataset), train, 256, False)
        feats, ys = [], []
        with torch.no_grad():
            for x, y in loader:
                z = clip_model.encode_image((x.to(dev) - mean) / std).float()
                feats.append(z.cpu()); ys.append(np.asarray(y))
        return torch.cat(feats), np.concatenate(ys)
    X, Y = extract(True)
    print('[cpp-train] %s: extracted train features %s, K=%d' % (args.dataset, tuple(X.shape), K))

    # ---- CPP training loop (backbone-free CPPNet on features); mirrors CPP/main.py ----
    model = CPPNet(input_dim=X.shape[1], hidden_dim=args.hidden_dim, z_dim=args.z_dim).to(dev).train()
    criterion = MLCLoss(eps=args.eps, gamma=1.0)
    warmup_criterion = TotalCodingRate(eps=args.eps)
    opt = optim.SGD(list(model.pre_feature.parameters()) + list(model.subspace.parameters()),
                    lr=args.lr, momentum=0.9, weight_decay=args.wd1)
    optc = optim.SGD(model.cluster.parameters(), lr=args.lr_c, momentum=0.9, weight_decay=args.wd2)
    sink = SinkhornDistance(args.pieta, max_iter=args.piiter)

    ds = torch.utils.data.TensorDataset(X, torch.from_numpy(Y))
    dl = torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=True, drop_last=True)
    step = 0
    for epoch in range(args.epochs):
        for x, y in dl:
            x = x.to(dev)
            z, logits = model(x)
            self_coeff = (logits @ logits.t()).abs().unsqueeze(0)
            Pi = sink(self_coeff)[0]; Pi = (Pi * Pi.shape[-1])[0]
            if step <= args.warmup:
                loss = warmup_criterion(z)
            else:
                loss, _ = criterion(z, Pi)
                loss = loss + args.pigam * 0.5 * Pi.norm() ** 2
            opt.zero_grad(); optc.zero_grad(); loss.backward(); opt.step(); optc.step()
            if step == args.warmup:
                model = update_pi_from_z(model)
            step += 1
        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            with torch.no_grad():
                _, lg = model(x)
                Pi_np = sink((lg @ lg.t()).abs().unsqueeze(0))[0][0].cpu().numpy()
            acc, nmi, _, _, _ = spectral_clustering_metrics(Pi_np, K, y.numpy())
            print('[cpp-train] epoch %d/%d loss=%.3f | batch spectral ACC=%.2f NMI=%.2f'
                  % (epoch + 1, args.epochs, loss.item(), np.mean(acc) * 100, np.mean(nmi) * 100))

    # ---- DISTILL: CPP's transductive spectral clustering -> inductive per-image head ----
    # Pseudo-labels come from CPP's OWN spectral clustering on a subsample (tractable, high
    # quality, aligned within the subset); a K-way linear readout on the cluster-embedding is
    # then trained with cross-entropy. Reusing CPP's network (pre_feature->cluster) as the
    # feature extractor keeps CPP's structure while giving a faithful per-image softmax, so
    # entropy/repr attacks apply natively (unlike the earlier K-means-centroid proxy).
    import torch.nn as nn
    model.eval()

    def embed(feats, which):
        # 'logit' = sign-ambiguous cluster-embedding (for CPP's own spectral affinity);
        # 'pre'   = pre_feature representation (4096-d, discriminative, no sign ambiguity) --
        #           the head reads off THIS so a linear classifier can separate the clusters.
        outs = []
        with torch.no_grad():
            for i in range(0, feats.shape[0], 4096):
                b = feats[i:i + 4096].to(dev)
                if which == 'logit':
                    _, lg = model(b); outs.append(F.normalize(lg.float(), dim=1).cpu())
                else:
                    outs.append(model.pre_feature(b).float().cpu())
        return torch.cat(outs)

    rng = np.random.RandomState(args.seed)
    sub = min(X.shape[0], args.distill_sub)
    sidx = rng.choice(X.shape[0], sub, replace=False)
    Es = embed(X[sidx], 'logit').to(dev)                      # CPP cluster-embeddings for spectral
    Pi_s = sink((Es @ Es.t()).abs().unsqueeze(0))[0][0].detach().cpu().numpy()
    tr_acc, _, _, _, pl = spectral_clustering_metrics(Pi_s, K, Y[sidx])
    pl = torch.from_numpy(np.asarray(pl[0])).long().to(dev)   # pred_lst is a list over restarts
    print('[cpp-distill] subsample(%d) spectral ACC=%.2f -> pseudo-labels' % (sub, np.mean(tr_acc) * 100))

    Ps = embed(X[sidx], 'pre').to(dev)                        # pre_feature embeddings (head input)
    head = nn.Linear(Ps.shape[1], K).to(dev)
    hopt = optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(args.distill_epochs):
        hopt.zero_grad()
        F.cross_entropy(head(Ps), pl).backward()
        hopt.step()

    # CLEAN test accuracy with the distilled head (Hungarian vs true test labels)
    Xte, Yte = extract(False)
    P_te = embed(Xte, 'pre')
    with torch.no_grad():
        pred = head(P_te.to(dev)).argmax(1).cpu().numpy()
    from sklearn.metrics import normalized_mutual_info_score
    clean_acc = _hungarian_acc(pred, Yte, K)
    clean_nmi = normalized_mutual_info_score(Yte, pred) * 100
    print('[cpp-distill] CLEAN test ACC/NMI (distilled head) = %.2f / %.2f' % (clean_acc, clean_nmi))

    out = os.path.join(REPO, 'results', 'cpp', args.dataset, 'cpp')
    os.makedirs(out, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out, 'model.pt'))
    torch.save(head.state_dict(), os.path.join(out, 'head.pt'))
    print('[cpp] saved model.pt + head.pt -> %s  | CLEAN test ACC/NMI=%.2f/%.2f'
          % (out, clean_acc, clean_nmi))


def update_pi_from_z(net):
    """Copy the trained ``subspace`` weights into the ``cluster`` head (CPP/utils.py, inlined
    to avoid CPP's seaborn import)."""
    import copy
    md = net.state_dict()
    save = copy.deepcopy(md)
    for key in [k for k in save if 'subspace' in k]:
        pre, post = key.split('subspace')
        save[pre + 'cluster' + post] = save.pop(key)
    md.update(save)
    net.load_state_dict(md)
    return net


class _LoaderCfg:
    """Minimal stand-in so CPPVictim.build_loader (an instance method) can run without a
    trained checkpoint: it only reads self.dataset / self.data_dir."""
    def __init__(self, dataset):
        self.dataset = dataset
        self.data_dir = os.path.join(REPO, 'data')


if __name__ == '__main__':
    main()
