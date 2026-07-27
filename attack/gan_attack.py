"""Unified AdvGAN attack on a CLIP-based clustering model's final assignment.

Consolidates the former TAC (``gan_attack_tac``) and SIC (``gan_attack_sic``) attacks
into a single victim-agnostic implementation. The AdvGAN recipe (generator +
discriminator + three-part generator loss) is identical for both methods; only how a
cluster assignment is produced from an image differs, and that lives behind the
``victim`` object (see ``attack/victims.py``):

  * victim.encode(x01)         -> feature embedding (TAC L2-normalizes, SIC keeps raw)
  * victim.probs_from_feat(z)  -> cluster softmax probs [B, K] from a feature
  * victim.cluster_prob(x01)   -> probs_from_feat(encode(x01)) convenience
  * victim.queries             -> forward-pass counter (reset each epoch)

Generator loss = adv (repr/anticon) + pert_lambda*||delta||_2 + GAN. ``method``:
  repr     : maximize ||c(x+δ)-c(x)||^2 on the cluster softmax (boundary-crossing),
             summed over the batch (mean collapses the generator to delta~0).
  anticon  : anti-contrastive InfoNCE (flipped sign) on the L2-normalized feature --
             each adv sample flees its own clean identity and scatters onto other anchors.
  entropy  : maximize per-sample entropy of the cluster softmax -> push each prediction
             to the UNIFORM distribution (max uncertainty). Bounded (saturates at log K).
  anticon_entropy : gradient-norm-balanced, weighted sum of anticon + entropy
             (anticon_lambda / entropy_lambda). Balancing stops the bounded entropy term
             from being braked in a raw sum; it BEATS anticon alone on wide/medium-margin
             data (entropy covers the confident-correct residual anticon can't scatter),
             but is redundant on fine-grained data where anticon already near-saturates.
"""
import os
import torch
import torch.nn.functional as F

from attack.models_adv import Generator, Discriminator, weights_init


class GANAttack:
    def __init__(self, victim, method='repr', anticon_tau=0.5, image_nc=3,
                 box_min=0.0, box_max=1.0, eps=0.07, adv_lambda=5.0, pert_lambda=1.0,
                 anticon_lambda=1.0, entropy_lambda=1.0,
                 device='cuda', save_dir='./attack/ckpt'):
        assert method in ('repr', 'anticon', 'entropy', 'anticon_entropy')
        self.victim = victim
        self.device = device
        self.method = method
        self.anticon_tau = anticon_tau
        self.anticon_lambda = anticon_lambda
        self.entropy_lambda = entropy_lambda
        self.eps = eps
        self.box_min = box_min
        self.box_max = box_max
        self.adv_lambda = adv_lambda
        self.pert_lambda = pert_lambda
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        self.netG = Generator(image_nc, image_nc).to(device)
        self.netDisc = Discriminator(image_nc).to(device)
        self.netG.apply(weights_init)
        self.netDisc.apply(weights_init)
        self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=1e-3)
        self.optimizer_D = torch.optim.Adam(self.netDisc.parameters(), lr=1e-3)

    def cluster_prob(self, x01):
        return self.victim.cluster_prob(x01)

    def perturb(self, x):
        delta = torch.clamp(self.netG(x), -self.eps, self.eps)
        adv = torch.clamp(x + delta, self.box_min, self.box_max)
        return adv, delta

    # ---- attack loss (already signed so we MINIMIZE it; summed over the batch) ----
    def _loss(self, x, adv_x):
        z = self.victim.encode(adv_x)
        # Each part = (weight, "attack strength" quantity to MAXIMIZE).
        parts = []
        # cluster-STRUCTURE term (repr): maximize ||c(adv)-c(clean)||^2 on the cluster
        # softmax -> scrambles assignments across boundaries. Summed over the batch.
        if self.method == 'repr':
            c = self.victim.probs_from_feat(z)
            with torch.no_grad():
                c0 = self.victim.cluster_prob(x)
            parts.append((0.5, ((c - c0) ** 2).sum()))
        # FEATURE term (anticon): anti-contrastive InfoNCE with flipped sign -- minimize
        # each adv's similarity to its OWN clean embedding while pulling it toward OTHER
        # samples, so each image scatters onto a different anchor. Features are
        # L2-normalized here so the cosine similarities are well-scaled for both victims.
        if self.method in ('anticon', 'anticon_entropy'):
            zc = F.normalize(z, dim=1)
            with torch.no_grad():
                z0 = F.normalize(self.victim.encode(x), dim=1)
            sim = (zc @ z0.t()) / self.anticon_tau
            labels = torch.arange(zc.size(0), device=zc.device)
            parts.append((self.anticon_lambda, F.cross_entropy(sim, labels, reduction='sum')))
        # ENTROPY term: maximize per-sample entropy H(c(adv)) = -sum c log c of the cluster
        # softmax -> pushes every prediction toward the UNIFORM distribution (max uncertainty).
        # Bounded by log K (saturates once ~uniform).
        if self.method in ('entropy', 'anticon_entropy'):
            c = self.victim.probs_from_feat(z)
            ent = -(c * torch.log(c + 1e-12)).sum(1)      # [B] per-sample entropy
            parts.append((self.entropy_lambda, ent.sum()))

        # Single-objective run (repr / anticon / entropy): plain weighted term.
        if len(parts) == 1:
            w, term = parts[0]
            return -w * term
        # Combined (anticon_entropy): the two terms live on different scales and the bounded
        # entropy term would otherwise be braked by / brake anticon in a raw sum. Gradient-norm
        # balance each term w.r.t. the shared embedding z so both exert a comparable pull, THEN
        # apply the user weights (anticon_lambda / entropy_lambda).
        loss = z.new_zeros(())
        for w, term in parts:
            g = torch.autograd.grad(term, z, retain_graph=True)[0].norm().detach()
            loss = loss - w * term / g.clamp(min=1e-8)
        return loss

    def train_batch(self, x):
        adv_images, perturbation = self.perturb(x)

        # ---- (3) GAN loss: optimize D to tell x+delta from x ----
        self.optimizer_D.zero_grad()
        pred_real = self.netDisc(x)
        loss_D_real = F.mse_loss(pred_real, torch.ones_like(pred_real))
        pred_fake = self.netDisc(adv_images.detach())
        loss_D_fake = F.mse_loss(pred_fake, torch.zeros_like(pred_fake))
        loss_D = loss_D_real + loss_D_fake
        loss_D.backward()
        self.optimizer_D.step()

        # ---- optimize G: adv + perturb + GAN ----
        self.optimizer_G.zero_grad()
        pred_fake = self.netDisc(adv_images)
        loss_G_fake = F.mse_loss(pred_fake, torch.ones_like(pred_fake))            # (3)
        loss_perturb = torch.mean(
            torch.norm(perturbation.view(perturbation.shape[0], -1), 2, dim=1))     # (2)
        loss_adv = self._loss(x, adv_images)                                        # (1)
        loss_G = loss_G_fake + self.pert_lambda * loss_perturb + self.adv_lambda * loss_adv
        loss_G.backward()
        self.optimizer_G.step()
        return loss_D.item(), loss_G_fake.item(), loss_perturb.item(), loss_adv.item()

    def train_one_epoch(self, dataloader, epoch, epochs):
        if epoch in (epochs // 2, int(epochs * 0.8)):
            for g in self.optimizer_G.param_groups:
                g['lr'] *= 0.1
            for g in self.optimizer_D.param_groups:
                g['lr'] *= 0.1
        sums = [0.0, 0.0, 0.0, 0.0]
        n = 0
        self.victim.queries = 0
        for x, _ in dataloader:
            x = x.to(self.device)
            out = self.train_batch(x)
            sums = [s + v for s, v in zip(sums, out)]
            n += 1
        print("[epoch %d] loss_D=%.4f loss_G_fake=%.4f loss_perturb=%.4f loss_adv=%.4f | fwd=%d"
              % (epoch, sums[0]/n, sums[1]/n, sums[2]/n, sums[3]/n, self.victim.queries))
        torch.save(self.netG.state_dict(), os.path.join(self.save_dir, "netG.pth"))

    def train(self, dataloader, epochs):
        for epoch in range(1, epochs + 1):
            self.train_one_epoch(dataloader, epoch, epochs)
        return self.netG
