"""Robust-clustering defense pipeline (threat model: **clean training, poisoned test**).

The victim is a CLIP-based clustering model trained on clean data; at inference the test
images may be adversarially perturbed (AdvGAN, headline attack ``anticon`` -- scatters each
image's embedding off its cluster, destroying separability). We do not know which test
images are attacked, so every defense is applied blindly to all of them.

Three composable levels (all evaluated in ``run_robust.py``):

  DETECTOR    -- ``TailLeverageDetector``: the one spectral idea that survived measurement.
      Fits a K-dim "head" subspace on clean features; flags test samples whose feature energy
      leaks into the tail (AUROC 0.97-0.99 vs the AdvGAN attacks). Gates SELECTIVE purification
      so the clean majority skips the purifier's clean-cost -- the net win under partial
      poisoning (``run_robust.py --detect``).

  DATA level  -- input purification ``f(x01)->x01`` on [0,1] [B,3,224,224] images:
      ``DiffPure`` (workhorse; noise to t* then reverse-denoise back onto the clean image
      manifold -- the one purifier that removes anticon at its pixel root) and the cheap
      baselines ``jpeg`` / ``blur`` (near-useless vs anticon, kept for comparison). DiffPure is
      a strong but GENERIC input defense -- not clustering-specific.

  STRUCTURE level -- ``crossmodal_ot``: the clustering-specific defense. Works on the N x K
      ASSIGNMENT (not the N x d features): balanced entropic OPTIMAL TRANSPORT of the (attacked)
      image features to K clean text prototypes, with a set-level cluster-size prior (balanced
      column marginal) that restores structure the per-image argmax cannot. Exploits the three
      things unique to clustering -- attack-invariant text modality, re-estimatable assignment,
      and a global size prior. Deployable (clean-bootstrap noun centroids, no labels); beats the
      per-image argmax everywhere and beats DiffPure/feat_correct on fine-grained data.

Removed (superseded by crossmodal_ot -- both only helped at wide margin and hurt on fine/small
margin): the FEATURE-level per-image ``feat_correct`` (retrieval reconstruction on N x d) and
the ASSIGNMENT-level ``label_spread`` (kNN label propagation). Earlier dead ends: text-branch
``cluster_head_text`` anchor, purified-anchor cross-modal, self-supervised subspace removal.

NOTE: numbers here are for a *static* attack (generator trained on the undefended victim);
a faithful robustness claim needs an *adaptive* attack (BPDA/EOT through the defense).
"""
import io
import numpy as np
import torch
import torch.nn.functional as F


# ======================================================================================
# DATA LEVEL -- input purification.  f(x01)->x01, [0,1] [B,3,224,224].
# ======================================================================================
class Defense:
    """Base: subclasses implement ``purify``. Callable and ``str``-able."""
    name = "base"

    @torch.no_grad()
    def __call__(self, x01):
        return self.purify(x01)

    def purify(self, x01):
        raise NotImplementedError

    def __str__(self):
        return self.name


class Identity(Defense):
    name = "none"

    def purify(self, x01):
        return x01


class JPEGDefense(Defense):
    """JPEG compress/decompress each image (via PIL) at the given quality."""

    def __init__(self, quality=75):
        from PIL import Image  # noqa: F401  (fail early if Pillow missing)
        self.quality = int(quality)
        self.name = "jpeg(q=%d)" % self.quality

    def purify(self, x01):
        from PIL import Image
        dev = x01.device
        arr = (x01.detach().clamp(0, 1) * 255).round().byte().cpu().permute(0, 2, 3, 1).numpy()
        out = []
        for im in arr:
            buf = io.BytesIO()
            Image.fromarray(im).save(buf, format="JPEG", quality=self.quality)
            buf.seek(0)
            out.append(np.asarray(Image.open(buf).convert("RGB")))
        t = torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float() / 255.0
        return t.to(dev)


class BlurDefense(Defense):
    """Gaussian low-pass blur (torchvision functional)."""

    def __init__(self, sigma=1.0, kernel_size=None):
        self.sigma = float(sigma)
        # a ~3-sigma odd kernel unless overridden
        self.kernel_size = int(kernel_size) if kernel_size else (int(self.sigma * 6) | 1)
        self.name = "blur(sigma=%.2f)" % self.sigma

    def purify(self, x01):
        from torchvision.transforms.functional import gaussian_blur
        return gaussian_blur(x01, kernel_size=self.kernel_size, sigma=self.sigma).clamp(0, 1)


class DiffPure(Defense):
    """DiffPure (Nie et al., ICML'22): forward-noise to ``t*`` then reverse-denoise with a
    pretrained diffusion UNet, projecting the (possibly perturbed) image back onto the clean
    manifold.

    Parameters
    ----------
    model      : diffusers model id / local path of an *unconditional* pixel-space
                 UNet2DModel (e.g. ``google/ddpm-cifar10-32`` for 32px, or an
                 ImageNet-256 unconditional model for 224px inputs).
    tstar      : forward diffusion timestep to noise up to (out of the model's T).
                 Larger removes stronger perturbations but erases more content; for
                 the L-inf eps=0.07 attack here start around 150 (T=1000).
    steps      : number of reverse steps. If < tstar, uniformly strided DDIM
                 (deterministic) is used for speed; otherwise full ancestral DDPM.
    sampler    : 'ddpm' (ancestral, stochastic, faithful) or 'ddim' (strided, fast).
    res        : purification resolution (default = UNet sample_size).
    max_bs     : cap the per-forward batch (256px UNet is memory-heavy).
    """

    def __init__(self, unet, betas, res, tstar=150, steps=None, sampler="ddpm",
                 max_bs=32, device="cuda"):
        """Backend-agnostic. ``unet(x, t_long)`` must return the predicted noise
        (either a tensor or an object with a ``.sample`` tensor, as diffusers does);
        ``betas`` is the 1-D training noise schedule; ``res`` the model's resolution.
        Use :meth:`from_pretrained` to build these from a diffusers model id."""
        self.device = device
        self.unet = unet
        betas = betas.float()
        alphas = 1.0 - betas
        self.betas = betas.to(device)
        self.alphas = alphas.to(device)
        self.alphas_cumprod = torch.cumprod(alphas, 0).to(device)
        self.T = betas.numel()
        self.tstar = int(tstar)
        assert 0 < self.tstar < self.T, "tstar must be in (0, %d)" % self.T
        self.steps = int(steps) if steps else self.tstar
        self.sampler = sampler
        self.res = int(res)
        self.max_bs = int(max_bs)
        self.name = "diffpure(t*=%d,steps=%d,%s,res=%d)" % (
            self.tstar, self.steps, self.sampler, self.res)

    @classmethod
    def from_pretrained(cls, model, tstar=150, steps=None, sampler="ddpm", res=None,
                        max_bs=32, device="cuda", subfolder=None, scheduler_subfolder=None,
                        unet_overrides=None):
        """Build from a diffusers unconditional pixel-space UNet id/path.

        ``subfolder`` / ``scheduler_subfolder`` point at the ``unet`` / ``scheduler``
        sub-dirs of a pipeline-style repo (e.g. the ADM ImageNet-256 ports); pass
        None for a bare UNet repo. ADM UNets output 6 channels (eps + learned var);
        ``_eps`` slices back to the image channels. ``unet_overrides`` are config
        kwargs forwarded to ``UNet2DModel.from_pretrained`` -- the ADM ports were
        saved with a fork's ``time_embedding_type='adm'`` (unknown to mainline
        diffusers, which needs the dimensionally-identical ``'positional'``)."""
        try:
            from diffusers import UNet2DModel, DDPMScheduler
        except Exception as e:  # pragma: no cover - import guard
            raise ImportError(
                "DiffPure.from_pretrained needs the 'diffusers' package "
                "(pip install diffusers). Original error: %r" % e)
        unet = UNet2DModel.from_pretrained(
            model, subfolder=subfolder, **(unet_overrides or {})).to(device).eval()
        for p in unet.parameters():
            p.requires_grad_(False)
        try:
            betas = DDPMScheduler.from_pretrained(
                model, subfolder=scheduler_subfolder).betas.clone().float()
        except Exception:
            betas = torch.linspace(1e-4, 2e-2, 1000).float()  # linear DDPM fallback
        res = res if res else int(unet.config.sample_size)
        return cls(unet, betas, res, tstar=tstar, steps=steps, sampler=sampler,
                   max_bs=max_bs, device=device)

    def _eps(self, x, t):
        ts = torch.full((x.size(0),), int(t), device=x.device, dtype=torch.long)
        out = self.unet(x, ts)
        eps = out.sample if hasattr(out, "sample") else out
        if eps.shape[1] > x.shape[1]:      # ADM learn_sigma -> [eps | var]; keep eps
            eps = eps[:, :x.shape[1]]
        return eps

    def _ddpm_reverse(self, x_t):
        # full ancestral sampling from tstar down to 0
        for i in range(self.tstar, -1, -1):
            eps = self._eps(x_t, i)
            a_bar = self.alphas_cumprod[i]
            beta, alpha = self.betas[i], self.alphas[i]
            mean = (x_t - beta / torch.sqrt(1 - a_bar) * eps) / torch.sqrt(alpha)
            if i > 0:
                a_bar_prev = self.alphas_cumprod[i - 1]
                var = beta * (1 - a_bar_prev) / (1 - a_bar)
                x_t = mean + torch.sqrt(var) * torch.randn_like(x_t)
            else:
                x_t = mean
        return x_t

    def _ddim_reverse(self, x_t):
        # deterministic strided sampling (eta=0) over `steps` timesteps
        seq = torch.linspace(self.tstar, 0, self.steps + 1).round().long().tolist()
        for cur, nxt in zip(seq[:-1], seq[1:]):
            eps = self._eps(x_t, cur)
            a_bar = self.alphas_cumprod[cur]
            a_bar_next = self.alphas_cumprod[nxt] if nxt >= 0 else torch.ones_like(a_bar)
            x0 = (x_t - torch.sqrt(1 - a_bar) * eps) / torch.sqrt(a_bar)
            x0 = x0.clamp(-1, 1)
            x_t = torch.sqrt(a_bar_next) * x0 + torch.sqrt(1 - a_bar_next) * eps
        return x_t

    def _purify_native(self, x):
        # x in [-1,1] at self.res -> forward to tstar -> reverse -> [-1,1]
        a_bar_t = self.alphas_cumprod[self.tstar]
        x_t = torch.sqrt(a_bar_t) * x + torch.sqrt(1 - a_bar_t) * torch.randn_like(x)
        if self.sampler == "ddim" and self.steps < self.tstar:
            x0 = self._ddim_reverse(x_t)
        else:
            x0 = self._ddpm_reverse(x_t)
        return x0.clamp(-1, 1)

    def purify(self, x01):
        outs = []
        for i in range(0, x01.size(0), self.max_bs):
            chunk = x01[i:i + self.max_bs].to(self.device)
            x = F.interpolate(chunk, size=self.res, mode="bicubic", align_corners=False)
            x = (x.clamp(0, 1) * 2 - 1)
            x0 = self._purify_native(x)
            x0 = (x0 + 1) / 2
            x0 = F.interpolate(x0, size=chunk.shape[-1], mode="bicubic", align_corners=False)
            outs.append(x0.clamp(0, 1))
        return torch.cat(outs, 0).to(x01.device)


def build_defense(name, device="cuda", **kw):
    """Data-level purifier factory. ``kw`` forwarded to the chosen defense (extras ignored)."""
    name = (name or "none").lower()
    if name == "none":
        return Identity()
    if name == "jpeg":
        return JPEGDefense(quality=kw.get("jpeg_quality", 75))
    if name == "blur":
        return BlurDefense(sigma=kw.get("blur_sigma", 1.0))
    if name == "diffpure":
        model = kw.get("diffpure_model")
        if not model:
            raise ValueError("--defense diffpure requires --diffpure_model "
                             "(diffusers UNet id/path, e.g. google/ddpm-cifar10-32)")
        return DiffPure.from_pretrained(
            model=model, tstar=kw.get("diffpure_tstar", 150),
            steps=kw.get("diffpure_steps"), sampler=kw.get("diffpure_sampler", "ddpm"),
            res=kw.get("diffpure_res"), max_bs=kw.get("diffpure_max_bs", 32),
            device=device, subfolder=kw.get("diffpure_subfolder"),
            scheduler_subfolder=kw.get("diffpure_sched_subfolder"),
            unet_overrides=kw.get("diffpure_unet_overrides"))
    raise ValueError("unknown defense %r" % name)


# ======================================================================================
# ASSIGNMENT LEVEL -- set-level cross-modal structure consensus (clustering-specific).
# ======================================================================================
@torch.no_grad()
def crossmodal_ot(z_img, text_protos, col_marginal=None, eps=0.05, iters=200, device="cuda"):
    """Set-level cross-modal consensus on the N x K ASSIGNMENT (not the N x d features).

    Clustering is defined by set-level structure, and the text modality is attack-invariant.
    We assign the (attacked) image features ``z_img`` [N,d] to K clean text prototypes
    ``text_protos`` [K,d] by ENTROPIC OPTIMAL TRANSPORT with a balanced column marginal
    (each cluster gets ~1/K of the mass) -- a global cluster-size prior that regularizes the
    assignment even when individual features are scrambled. This is the clustering-specific
    part: per-image argmax (no marginal) collapses under anticon; the balanced OT plan uses the
    whole set's structure to spread samples back across the K clusters.

    Returns (ot_labels [N], argmax_labels [N]) -- argmax_labels is the per-image (no-structure)
    baseline for comparison.  All inputs L2-normalized internally; cost = 1 - cosine.
    """
    z = F.normalize(z_img.to(device).float(), dim=1)
    T = F.normalize(text_protos.to(device).float(), dim=1)
    sim = z @ T.t()                                   # [N,K] cosine
    argmax_labels = sim.argmax(1).cpu()
    N, K = sim.shape
    C = 1.0 - sim                                     # transport cost
    Kmat = torch.exp(-C / eps)                        # [N,K]
    a = torch.full((N,), 1.0 / N, device=device)      # each image equal mass
    b = (col_marginal.to(device) if col_marginal is not None
         else torch.full((K,), 1.0 / K, device=device))   # balanced clusters (set-level prior)
    b = b / b.sum()
    u = torch.ones(N, device=device) / N
    for _ in range(iters):
        v = b / (Kmat.t() @ u).clamp_min(1e-12)
        u = a / (Kmat @ v).clamp_min(1e-12)
    P = u.unsqueeze(1) * Kmat * v.unsqueeze(0)        # transport plan [N,K]
    return P.argmax(1).cpu(), argmax_labels


# ======================================================================================
# DETECTOR -- tail-leverage attack detector (feature level, clean-bootstrap anchor).
# ======================================================================================
# The ONLY spectral idea that survived measurement (spectral_probe.py): plan.md's original
# story -- clean assignment matrix A is low-rank, attack FLATTENS its spectrum -- is false
# (clean A is already near-full-rank; the attack CONCENTRATES it). But in FEATURE space the
# attack does leak energy out of the clean top-K subspace, and that is cleanly detectable.
#
# Fit a K-dim "head" subspace on a CLEAN feature bootstrap (granted by the clean-train
# threat model). A sample's tail-leverage = fraction of its (centered) feature energy OUTSIDE
# that subspace. Clean samples sit mostly in-subspace; attacked ones light up the tail
# (verified separability AUROC 0.97-0.99 vs the AdvGAN attacks). Threshold at the clean
# (1-fpr) quantile so at most ~fpr of clean samples are flagged. Used to GATE selective
# purification: only flagged samples are purified, so the clean majority never pays the
# purifier's clean-cost (the win shows up under partial poisoning; see run_robust.py --detect).
#
# NOTE: this detects the *current, non-adaptive* attack. An adaptive attacker who constrains
# the perturbation to the head subspace would evade it -- but that subspace is only K-dim and
# margin-protected, which is exactly the "two-dilemma" corner plan.md §6 argues for.
class TailLeverageDetector:
    """Feature-space tail-leverage detector. ``fit`` on clean features, ``flag`` test features."""

    def __init__(self, num_clusters):
        self.k = int(num_clusters)
        self.mean = None      # [1,d] clean feature mean
        self.head = None      # [d,K] top-K clean right-singular directions
        self.thr = None       # tail-leverage threshold (clean quantile)

    def fit(self, clean_feats, fpr=0.05):
        Z = clean_feats.detach().float()
        self.mean = Z.mean(0, keepdim=True)
        Zc = Z - self.mean
        Vh = torch.linalg.svd(Zc, full_matrices=False).Vh    # [min(N,d), d]
        self.head = Vh[:self.k].t().contiguous()             # [d, K]
        s = self.score(Z)
        self.thr = float(torch.quantile(s, 1.0 - fpr))
        return self

    def score(self, feats):
        """Per-sample tail-leverage l_i = ||P_tail (z-mean)||^2 / ||z-mean||^2 in [0,1]."""
        Zc = feats.detach().float().to(self.mean.device) - self.mean
        proj = Zc @ self.head                                # head-subspace coords
        tot = (Zc ** 2).sum(1)
        tail = (tot - (proj ** 2).sum(1)).clamp(min=0)
        return (tail / (tot + 1e-12)).cpu()

    def flag(self, feats):
        """Boolean mask: True = suspected adversarial (tail-leverage over threshold)."""
        return self.score(feats) > self.thr
