"""run_robust.py -- the single robustness / defense driver (step3).

The sole defense entry point (``run_defense.py`` was folded in here). The default
``--stage score`` runs everything in the plain robustdc env and computes clean/adv features
on the fly from the test set + the trained generator:

    TEST SET + NOISE (trained netG)  ->  load the victim's IMAGE BRANCH only  ->  defenses

DiffPure alone needs a modern ``diffusers`` that conflicts with the victim env, so it is
built once into an on-disk image cache (``results_diffpure_cache/``) via two extra stages,
then ``score`` just reads the purified images back:

    --stage dump    [robustdc]   save clean/adv test images + labels to the cache
    --stage purify  [torch2.5]   load them -> DiffPure -> save clean_pure/adv_pure (victim-free)
    --stage score   [robustdc]   default: report all defense levels (purified imgs from cache)

It also builds K clean noun-centroid TEXT PROTOTYPES from TAC's ``retrieved_nouns_embedding.npy``
(shared for TAC and SIC, same CLIP ViT-B/32 space), used as the routing targets for the
set-level cross-modal OT consensus.

Defense levels (score stage):
    DATA       : DiffPure     (purified images from cache; needs --diffpure_tag)
    DETECTOR   : --detect      tail-leverage detector (detection rate + gated purification)
    STRUCTURE  : --xmodal_ot   set-level cross-modal OT consensus on the N x K assignment
                               (balanced optimal transport to K clean text prototypes; the
                               clustering-specific defense -- stacks on DiffPure if cached)

Examples
--------
# one-off DiffPure cache build (two envs), then score:
DUMP=/home/dsh/anaconda3/envs/robustdc/bin/python
PURE=/home/dsh/anaconda3/envs/torch2.5/bin/python
$DUMP run_robust.py --stage dump   --model tac --dataset ImageNet-10 --method anticon
$PURE run_robust.py --stage purify --model tac --dataset ImageNet-10 --method anticon \
      --diffpure_model lukasz-staniszewski/adm-imagenet-256x256-unconditional \
      --diffpure_subfolder unet --diffpure_sched_subfolder scheduler \
      --diffpure_time_embedding positional --diffpure_tag adm_t150_ddim20 \
      --diffpure_tstar 150 --diffpure_sampler ddim --diffpure_steps 20 --diffpure_max_bs 8
$DUMP run_robust.py --model tac --dataset ImageNet-10 --method anticon \
      --diffpure_tag adm_t150_ddim20 --detect --xmodal_ot

# no DiffPure needed (detector / OT consensus run cache-free):
python run_robust.py --model sic --dataset ImageNet-10 --method anticon --xmodal_ot
"""
import os
import sys
import argparse
import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = {'tac': os.path.join(REPO, 'TAC'), 'sic': os.path.join(REPO, 'SIC'),
               'cpp': os.path.join(REPO, 'CPP')}
sys.path.insert(0, REPO)
from run_attack import SIC_CONFIG          # shared TAC-style --dataset -> SIC config map

# Ground-truth class names per dataset (label index order), for the --fc_text classname ORACLE:
# real class names -> CLIP text encoder -> K clean prototypes. ImageNet uses sorted-wnid order.
CLASS_NAMES = {
    'CIFAR-10': ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse',
                 'ship', 'truck'],
    'STL-10': ['airplane', 'bird', 'car', 'cat', 'deer', 'dog', 'horse', 'monkey', 'ship', 'truck'],
    'CIFAR-20': ['aquatic mammal', 'fish', 'flower', 'food container', 'fruit or vegetable',
                 'household electrical device', 'household furniture', 'insect', 'large carnivore',
                 'large man-made outdoor thing', 'large natural outdoor scene',
                 'large omnivore or herbivore', 'medium-sized mammal', 'non-insect invertebrate',
                 'person', 'reptile', 'small mammal', 'tree', 'vehicle', 'large vehicle'],
    'ImageNet-10': ['king penguin', 'Maltese dog', 'snow leopard', 'airliner', 'airship',
                    'container ship', 'soccer ball', 'sports car', 'trailer truck', 'orange'],
    'ImageNet-Dogs': ['Maltese dog', 'Blenheim spaniel', 'basset hound', 'Norwegian elkhound',
                      'giant schnauzer', 'golden retriever', 'Brittany spaniel', 'clumber spaniel',
                      'Welsh springer spaniel', 'groenendael', 'kelpie', 'Shetland sheepdog',
                      'Doberman', 'pug', 'chow chow'],
}


def parse_args():
    ap = argparse.ArgumentParser(description='Robust-clustering defense driver (dump/purify/score)')
    ap.add_argument('--stage', default='score', choices=['score', 'dump', 'purify', 'pipeline'],
                    help="pipeline (detect -> selective DiffPure -> OT) | score (default, robustdc) | dump clean/adv images (robustdc) | "
                         "DiffPure the dumped images (torch2.5/diffusers, victim-free)")
    ap.add_argument('--model', required=True, choices=['tac', 'sic', 'cpp'])
    ap.add_argument('--method', default='anticon_entropy',
                    choices=['repr', 'anticon', 'entropy', 'anticon_entropy'],
                    help='which trained generator to defend against (results/<ds>/attack_<method>/netG.pth)')
    ap.add_argument('--dataset', default=None,
                    help='CIFAR-10 / STL-10 / ImageNet-10 / ImageNet-Dogs / Tiny-ImageNet-200')
    ap.add_argument('--eps', type=float, default=0.07)
    ap.add_argument('--run_tag', default='', help='generator dir suffix (see run_attack.py --run_tag)')
    ap.add_argument('--batch_size', type=int)
    ap.add_argument('--subset', type=int, default=0,
                    help='evaluate on a fixed seed-0 subset of N test images (0=full). Defense is '
                         'eval-only, so a subset (e.g. 1000) cuts DiffPure cost on big test sets '
                         '(STL/CIFAR); dump and score use the SAME subset so features/cache align')
    ap.add_argument('--gpu', type=str, default='0')
    # DiffPure cache (built by --stage dump then --stage purify)
    ap.add_argument('--cache_root', default=os.path.join(REPO, 'results_diffpure_cache'))
    ap.add_argument('--diffpure_tag', default=None,
                    help='purified cache tag, e.g. adm_t150_ddim20 (omit at score = no DiffPure)')
    # [purify] DiffPure hyper-parameters (torch2.5 env)
    ap.add_argument('--diffpure_model', default=None)
    ap.add_argument('--diffpure_subfolder', default=None)
    ap.add_argument('--diffpure_sched_subfolder', default=None)
    ap.add_argument('--diffpure_time_embedding', default=None,
                    help="override UNet time_embedding_type ('positional' for ADM ImageNet-256 ports)")
    ap.add_argument('--diffpure_tstar', type=int, default=150)
    ap.add_argument('--diffpure_steps', type=int, default=None)
    ap.add_argument('--diffpure_sampler', default='ddpm', choices=['ddpm', 'ddim'])
    ap.add_argument('--diffpure_res', type=int, default=None)
    ap.add_argument('--diffpure_max_bs', type=int)
    # [sic] config plumbing (mirrors run_attack.py)
    ap.add_argument('--config_env', default='configs/env.yml')
    ap.add_argument('--config_exp', default='configs/clustering/imagenet_10.yml')
    ap.add_argument('--checkpoint', default='checkpoint.pth.tar')
    ap.add_argument('--topk', type=int, default=20)
    ap.add_argument('--head', type=int, default=0)
    # DETECTOR level
    ap.add_argument('--detect', action='store_true',
                    help='tail-leverage detector gates selective DiffPure under partial poisoning')
    ap.add_argument('--detect_fpr', type=float, default=0.05)
    ap.add_argument('--rho', type=float, nargs='+', default=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument('--detect_seeds', type=int, default=5)
    # STRUCTURE level: set-level cross-modal OT consensus (direction C, on the N x K assignment)
    ap.add_argument('--xmodal_ot', action='store_true',
                    help='set-level cross-modal consensus: balanced optimal transport of image '
                         'features to K clean text prototypes on the N x K assignment (vs per-image '
                         'argmax). Runs on raw-adv and, if --diffpure_tag, on DiffPure`d features')
    ap.add_argument('--ot_protos', default='noun', choices=['noun', 'classname'],
                    help="text prototypes: 'noun' (clean-bootstrap noun centroids, deployable) or "
                         "'classname' (true class names -> CLIP text encoder, ORACLE upper bound)")
    ap.add_argument('--ot_eps', type=float, default=0.05, help='entropic OT temperature')
    ap.add_argument('--ot_iters', type=int, default=200)
    args = ap.parse_args()
    if args.batch_size is None:
        args.batch_size = 16 if args.stage == 'pipeline' else 256
    if args.diffpure_max_bs is None:
        args.diffpure_max_bs = 4 if args.stage == 'pipeline' else 16
    return args


def _auroc(pos, neg):
    """AUROC that 'pos' scores rank above 'neg' (tie-corrected, no sklearn)."""
    allv = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    avg = (np.cumsum(cnt) - cnt / 2.0 + 0.5)[inv]
    rp = avg[:len(pos)].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def cache_dir(args, make=True):
    """The DiffPure image cache dir, resolvable WITHOUT building a victim (needed by the
    victim-free purify stage). TAC uses the --dataset name; SIC uses its config basename --
    same string as ``victim.dataset``, so score/load_purified and purify agree."""
    if args.model in ('tac', 'cpp'):
        ds = args.dataset or 'ImageNet-10'
    else:
        cfg = SIC_CONFIG.get(args.dataset, args.config_exp)
        ds = os.path.splitext(os.path.basename(cfg))[0]
    d = os.path.join(args.cache_root, '%s_%s_%s' % (args.model, ds, args.method + args.run_tag))
    if make:
        os.makedirs(d, exist_ok=True)
    return d


def stage_purify(args):
    """DiffPure the dumped clean/adv images (torch2.5/diffusers env, victim-free)."""
    import torch
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    from attack.defense import DiffPure
    if not args.diffpure_model:
        raise ValueError('--diffpure_model required for --stage purify')
    if not args.diffpure_tag:
        raise ValueError('--diffpure_tag required for --stage purify (names the cache)')
    cdir = cache_dir(args)
    cpath, apath = os.path.join(cdir, 'clean.pt'), os.path.join(cdir, 'adv.pt')
    if not (os.path.exists(cpath) and os.path.exists(apath)):
        raise FileNotFoundError('no dumped images in %s -- run --stage dump first' % cdir)
    clean, adv = torch.load(cpath).float(), torch.load(apath).float()

    overrides = ({'time_embedding_type': args.diffpure_time_embedding}
                 if args.diffpure_time_embedding else None)
    dp = DiffPure.from_pretrained(
        model=args.diffpure_model, tstar=args.diffpure_tstar, steps=args.diffpure_steps,
        sampler=args.diffpure_sampler, res=args.diffpure_res, max_bs=args.diffpure_max_bs,
        device='cuda', subfolder=args.diffpure_subfolder,
        scheduler_subfolder=args.diffpure_sched_subfolder, unet_overrides=overrides)
    print('[purify] %s  N=%d  %s' % (args.diffpure_model, clean.shape[0], dp))

    def purify_all(imgs, chunk=128):
        outs = []
        for i in range(0, imgs.shape[0], chunk):
            outs.append(dp(imgs[i:i + chunk]).half().cpu())
            print('  purified %d/%d' % (min(i + chunk, imgs.shape[0]), imgs.shape[0]), flush=True)
        return torch.cat(outs)

    torch.manual_seed(0)
    print(' clean ->'); cp = purify_all(clean)
    print(' adv   ->'); ap = purify_all(adv)
    torch.save(cp, os.path.join(cdir, 'clean_pure_%s.pt' % args.diffpure_tag))
    torch.save(ap, os.path.join(cdir, 'adv_pure_%s.pt' % args.diffpure_tag))
    print('[purify] saved *_pure_%s.pt to %s' % (args.diffpure_tag, cdir))


class RobustVictim:
    """Thin wrapper: the victim's IMAGE BRANCH + the trained generator (noise) + clean text
    prototypes. Everything step3 needs, nothing it doesn't."""

    def __init__(self, args):
        import torch
        from run_attack import build_victim
        from attack.models_adv import Generator
        self.args = args
        self.victim, self.adir = build_victim(args)     # image-branch predictor (attack/victims.py)
        self.num_clusters = self.victim.num_clusters
        self.dataset = self.victim.dataset

        netG_path = os.path.join(self.adir, 'netG.pth')
        if not os.path.exists(netG_path):
            raise FileNotFoundError(
                'no generator at %s -- train it first:\n  python run_attack.py --model %s '
                '--dataset %s --method %s' % (netG_path, args.model, args.dataset, args.method))
        self.netG = Generator(3, 3).cuda()
        self.netG.load_state_dict(torch.load(netG_path, map_location='cpu'))
        self.netG.eval()

        # K clean TEXT prototypes (from TAC's noun codebook, shared by both victims -- same CLIP
        # ViT-B/32 space): the routing targets for the cross-modal OT consensus (--xmodal_ot).
        self.text_centroids = None        # [K, 512] clean-bootstrap noun centroids
        self._load_text_prototypes()

    def perturb(self, x):
        import torch
        delta = torch.clamp(self.netG(x), -self.args.eps, self.args.eps)
        return torch.clamp(x + delta, 0.0, 1.0)

    def _load_text_prototypes(self):
        """Build K clean noun-centroid TEXT prototypes from TAC's retrieved-noun codebook: group
        the per-train noun embeddings by the clean head's cluster prediction on the train images,
        average per cluster. TAC and SIC share the CLIP ViT-B/32 space, so this TAC-built codebook
        anchors SIC too (located by the TAC-style ``--dataset`` name regardless of victim)."""
        import torch
        import torch.nn.functional as F
        d = os.path.join(REPO, 'results', os.environ.get('TAC_VARIANT', 'tac'), self.args.dataset or '', 'tac')
        p = os.path.join(d, 'retrieved_nouns_embedding.npy')
        tr = os.path.join(d, 'image_embedding_train.npy')
        if not (os.path.exists(p) and os.path.exists(tr)):
            print('[text-prototypes] TAC noun codebook not found under %s -> xmodal_ot disabled' % d)
            return
        Tn = np.load(p).astype(np.float32)
        Tn = Tn / (np.linalg.norm(Tn, axis=1, keepdims=True) + 1e-12)
        V = np.load(tr).astype(np.float32)                 # RAW CLIP train image embeddings
        if Tn.shape[0] != V.shape[0]:
            print('[text-prototypes] text/image row mismatch -> xmodal_ot disabled'); return
        if self.args.stage == 'pipeline':
            from attack.defense import TailLeverageDetector
            self.detector = TailLeverageDetector(self.num_clusters).fit(
                F.normalize(torch.from_numpy(V), dim=1), fpr=self.args.detect_fpr)
        Vt = torch.from_numpy(V).cuda()
        feats = F.normalize(Vt, dim=1) if self.args.model == 'tac' else Vt
        with torch.no_grad():
            pred = self.victim.probs_from_feat(feats).argmax(1).cpu().numpy()
        K = self.num_clusters
        cent = np.zeros((K, Tn.shape[1]), np.float32)
        for k in range(K):
            m = pred == k
            if m.any():
                cent[k] = Tn[m].mean(0)
        cent /= (np.linalg.norm(cent, axis=1, keepdims=True) + 1e-12)
        self.text_centroids = torch.from_numpy(cent)
        print('[text-prototypes] %s (%s): %d noun-centroid prototypes for xmodal_ot'
              % (self.args.dataset, self.args.model.upper(), K))

    # ---- feature/prob extraction over the image branch ----
    def _fp(self, imgs):
        import torch
        zs, ss = [], []
        with torch.no_grad():
            for i in range(0, len(imgs), self.args.batch_size):
                z = self.victim.encode(imgs[i:i + self.args.batch_size].cuda()).float()
                zs.append(z.cpu()); ss.append(self.victim.probs_from_feat(z).cpu())
        return torch.cat(zs), torch.cat(ss)

    def dump_raw(self):
        """Stream the test set + noise -> clean/adv features, probs, preds, labels. No images
        are retained (only features), so it scales to the large val sets."""
        import torch
        loader = self.victim.build_loader(False, self.args.batch_size, False, subset=(self.args.subset or None))
        Zc, Sc, Za, Sa, ys = [], [], [], [], []
        with torch.no_grad():
            for x, y in loader:
                x = x.cuda()
                zc = self.victim.encode(x).float()
                Zc.append(zc.cpu()); Sc.append(self.victim.probs_from_feat(zc).cpu())
                za = self.victim.encode(self.perturb(x)).float()
                Za.append(za.cpu()); Sa.append(self.victim.probs_from_feat(za).cpu())
                ys.append(np.asarray(y))
        return (torch.cat(Zc), torch.cat(Sc), torch.cat(Za), torch.cat(Sa),
                np.concatenate(ys))

    def dump_images(self):
        """Save clean/adv test IMAGES (fp16) + labels to the cache, for the purify stage. Unlike
        dump_raw (features only), the purifier needs pixels, so images are retained here."""
        import torch
        cdir = cache_dir(self.args)
        loader = self.victim.build_loader(False, self.args.batch_size, False, subset=(self.args.subset or None))
        cleans, advs, labels = [], [], []
        linf = 0.0
        with torch.no_grad():
            for x, y in loader:
                x = x.cuda()
                adv = self.perturb(x)
                linf = max(linf, (adv - x).abs().max().item())
                cleans.append(x.half().cpu()); advs.append(adv.half().cpu())
                labels.append(torch.as_tensor(np.asarray(y)))
        clean, adv, lab = torch.cat(cleans), torch.cat(advs), torch.cat(labels)
        torch.save(clean, os.path.join(cdir, 'clean.pt'))
        torch.save(adv, os.path.join(cdir, 'adv.pt'))
        torch.save(lab, os.path.join(cdir, 'labels.pt'))
        print('[dump] %s %s/%s : N=%d  Linf=%.4f -> %s'
              % (self.args.model, self.dataset, self.args.method, clean.shape[0], linf, cdir))

    def load_purified(self, tag):
        """Load DiffPure'd clean/adv images from cache -> features/probs. Returns None if the
        cache for this tag is absent (then DiffPure-dependent reports are skipped)."""
        import torch
        cdir = cache_dir(self.args, make=False)
        cp = os.path.join(cdir, 'clean_pure_%s.pt' % tag)
        ap = os.path.join(cdir, 'adv_pure_%s.pt' % tag)
        if not (os.path.exists(cp) and os.path.exists(ap)):
            print('[diffpure] no cache for tag=%s at %s -> skipping purified report' % (tag, cdir))
            return None
        Zcp, Scp = self._fp(torch.load(cp).float())
        Zap, Sap = self._fp(torch.load(ap).float())
        return Zcp, Scp, Zap, Sap


def run_pipeline(rv):
    """Detect on attacked inputs, purify flagged rows, then solve one dataset-wide OT."""
    import torch
    from attack.defense import DiffPure, crossmodal_ot

    args = rv.args
    if rv.text_centroids is None:
        raise RuntimeError(f"Missing TAC features. Run python run_tac.py --dataset {args.dataset} --steps 12")
    victim = rv.victim
    loader = victim.build_loader(False, args.batch_size, False, subset=args.subset or None)
    purifier = None
    features, labels, predictions = [], [], []
    flagged = 0
    with torch.no_grad():
        for x, y in loader:
            adv = rv.perturb(x.cuda())
            z = victim.encode(adv).float()
            predictions.append(victim.probs_from_feat(z).argmax(1).cpu())
            mask = rv.detector.flag(z)
            if mask.any():
                if purifier is None:
                    cifar = rv.dataset.startswith('CIFAR')
                    model = ('google/ddpm-cifar10-32' if cifar else
                             'lukasz-staniszewski/adm-imagenet-256x256-unconditional')
                    options = dict(res=32) if cifar else dict(
                        subfolder='unet', scheduler_subfolder='scheduler',
                        unet_overrides={'time_embedding_type': 'positional'})
                    purifier = DiffPure.from_pretrained(
                        args.diffpure_model or model, tstar=100 if cifar else 150,
                        steps=20, sampler='ddim', max_bs=args.diffpure_max_bs, **options)
                flagged += int(mask.sum())
                mask = mask.to(z.device)
                z[mask] = victim.encode(purifier.purify(adv[mask])).float()
            features.append(z.cpu())
            labels.append(np.asarray(y))

        y = np.concatenate(labels)
        pred, _ = crossmodal_ot(torch.cat(features), rv.text_centroids,
                               eps=args.ot_eps, iters=args.ot_iters)
        print(f'Detected and purified: {flagged}/{len(y)}')
        for name, output in [('ADV', torch.cat(predictions)), ('DEFENDED', pred)]:
            acc, nmi, ari = victim.metrics_of(y, output.numpy())
            print(f'{name}: ACC={acc:.2f} NMI={nmi:.2f} ARI={ari:.2f}')


def main():
    args = parse_args()
    if args.stage == 'purify':          # victim-free, torch2.5/diffusers env
        stage_purify(args)
        return

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    proj = PROJECT_DIR[args.model]
    os.chdir(proj)
    sys.path.insert(0, proj)

    import torch  # noqa: F401  (ensures CUDA context before victim build)
    rv = RobustVictim(args)
    if args.stage == "pipeline":
        return run_pipeline(rv)
    if args.stage == 'dump':            # save clean/adv images for a later purify
        rv.dump_images()
        return

    victim = rv.victim
    acc = lambda p: victim.metrics_of(labels, p)[0]

    print('\n===== run_robust: %s / %s / attack=%s =====' % (args.model.upper(), rv.dataset, args.method))
    Zc, Sc, Za, Sa, labels = rv.dump_raw()
    pc, pa = Sc.argmax(1).numpy(), Sa.argmax(1).numpy()
    acc_c, acc_a = acc(pc), acc(pa)
    print('CLEAN        : ACC=%.2f' % acc_c)
    print('ADV (no def) : ACC=%.2f   (attack drop %.2f)' % (acc_a, acc_c - acc_a))

    pur = rv.load_purified(args.diffpure_tag) if args.diffpure_tag else None
    if pur is not None:
        Zcp, Scp, Zap, Sap = pur
        pcp, pap = Scp.argmax(1).numpy(), Sap.argmax(1).numpy()
        acc_cd, acc_ad = acc(pcp), acc(pap)
        print('CLEAN + DiffPure : ACC=%.2f   (clean cost %.2f)' % (acc_cd, acc_c - acc_cd))
        print('ADV   + DiffPure : ACC=%.2f   (recovered %.2f, residual gap %.2f)'
              % (acc_ad, acc_ad - acc_a, acc_cd - acc_ad))

    # ---- DETECTOR: tail-leverage-gated selective purification (needs purified for gating) ----
    if args.detect:
        from attack.defense import TailLeverageDetector
        det = TailLeverageDetector(rv.num_clusters).fit(Zc, fpr=args.detect_fpr)
        s_clean, s_adv = det.score(Zc).numpy(), det.score(Za).numpy()
        f_clean, f_adv = s_clean > det.thr, s_adv > det.thr
        print('\n----- tail-leverage DETECTOR (clean-bootstrap, fpr=%.2f) -----' % args.detect_fpr)
        print('operating point: thr=%.4f | TPR=%.1f%% | FPR=%.1f%% | AUROC=%.3f'
              % (det.thr, 100 * f_adv.mean(), 100 * f_clean.mean(), _auroc(s_adv, s_clean)))
        if pur is not None:
            N = len(labels)
            print('%6s %10s %12s %12s %12s' % ('rho', 'no-def', 'purify-all', 'gated', 'purify-rate'))
            for rho in args.rho:
                nd, ba, ga, pr = [], [], [], []
                for sd in range(args.detect_seeds):
                    pois = np.random.RandomState(sd).random(N) < rho
                    raw = np.where(pois, pa, pc)
                    blind = np.where(pois, pap, pcp)
                    flg = np.where(pois, f_adv, f_clean)
                    gated = np.where(flg, np.where(pois, pap, pcp), np.where(pois, pa, pc))
                    nd.append(acc(raw)); ba.append(acc(blind)); ga.append(acc(gated))
                    pr.append(100 * flg.mean())
                print('%6.2f %10.2f %12.2f %12.2f %11.1f%%'
                      % (rho, np.mean(nd), np.mean(ba), np.mean(ga), np.mean(pr)))
        else:
            print('(no DiffPure cache -> detector operating point only, no gated comparison)')

    # ---- STRUCTURE: set-level cross-modal OT consensus (direction C: N x K, not N x d) ----
    # Balanced optimal transport of image features to K clean text prototypes on the assignment
    # matrix. The set-level cluster-size prior (balanced column marginal) restores structure the
    # per-image argmax cannot. Runs on raw-adv and, if a DiffPure cache exists, STACKED on it.
    if args.xmodal_ot:
        from attack.defense import crossmodal_ot
        if args.ot_protos == 'classname' and CLASS_NAMES.get(rv.dataset):
            import clip as oc
            cm = oc.load('ViT-B/32', device='cuda')[0].float().eval()
            with torch.no_grad():
                tok = oc.tokenize(['a photo of a %s.' % n for n in CLASS_NAMES[rv.dataset]]).cuda()
                Tk = torch.nn.functional.normalize(cm.encode_text(tok).float(), dim=1).cpu()
            src = 'classname(oracle)'
        else:
            Tk, src = rv.text_centroids, 'noun-centroid(clean-bootstrap)'
        if Tk is None:
            print('\n[xmodal-OT] no text prototypes for %s -> skipped' % rv.dataset)
        else:
            print('\n----- STRUCTURE level: cross-modal OT consensus (%s, K=%d, eps=%.3f) -----'
                  % (src, Tk.shape[0], args.ot_eps))
            print('%-16s %12s %13s %13s' % ('input', 'image-head', 'text-argmax', 'balanced-OT'))
            rows = [('CLEAN', Zc, acc_c), ('ADV', Za, acc_a)]
            if pur is not None:                               # STACK on DiffPure
                rows += [('ADV + DiffPure', Zap, acc_ad)]
            for name, Z, base in rows:
                ot_lab, am_lab = crossmodal_ot(Z, Tk, eps=args.ot_eps, iters=args.ot_iters)
                print('%-16s %12.2f %13.2f %13.2f'
                      % (name, base, acc(am_lab.numpy()), acc(ot_lab.numpy())))


if __name__ == '__main__':
    main()
