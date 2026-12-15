"""ProtoTail part branch (shared by the SimGCD and SelEx ports; math from BaCon/model/part_modules.py).

Same math and defaults as the BaCon v1 implementation (branch prototail_v1,
commit 8fc987f): latent slots, class x slot prototype bank (EMA buffers),
class-specific gates, gate binarization loss and the tail-aware
(distribution-adaptive) capacity loss.

DESIGN (auxiliary formulation):
  * The host's native losses are untouched.
  * The part branch only adds an auxiliary fused CE on labeled samples:
        fused = global_evidence + part_lambda * g_part
    (SimGCD: global = projector logits; SelEx: cosine to SelEx's own level-0
    SS-K-means prototypes, see selex_bridge.py).
  * Tail-aware capacity: gate sum per class is pulled toward a target
    M_c in [1, M] that grows with the estimated class frequency pi_hat
    (compute_target_capacity / compute_dist_adaptive_gate_loss), exactly as
    in BaCon. pi_hat comes from dist_est.py (K-means cluster sizes).

Gradient channels of the auxiliary fused CE (see v7 diagnosis, P1):
  * global evidence not detached (default, v1-faithful): extra Known-class CE
    reaches the backbone through the CLS token ("dlogit" channel).
  * patches not detached (default, v1-faithful): slot gradients reach the
    trainable ViT blocks through the patch tokens ("dpatch" channel).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentPartModule(nn.Module):
    def __init__(self, dim, num_slots=3, temperature=0.07):
        super().__init__()
        self.num_slots = num_slots
        self.dim = dim
        self.temperature = temperature
        self.queries = nn.Parameter(torch.empty(num_slots, dim))
        nn.init.orthogonal_(self.queries)

    def forward(self, patch_tokens):
        """patch_tokens: (B, N, d) -> r_norm (B, M, d), A (B, M, N)."""
        B, N, d = patch_tokens.shape
        logits = torch.einsum('md,bnd->bmn', self.queries, patch_tokens) / (
            math.sqrt(d) * self.temperature)
        A = F.softmax(logits, dim=-1)
        r = torch.einsum('bmn,bnd->bmd', A, patch_tokens)
        return F.normalize(r, dim=-1), A


class PartPrototypeBank(nn.Module):
    def __init__(self, num_classes, num_slots, dim):
        super().__init__()
        self.num_classes = num_classes
        self.num_slots = num_slots
        self.dim = dim
        proto = torch.empty(num_classes * num_slots, dim)
        nn.init.orthogonal_(proto)
        self.register_buffer('prototypes', proto.view(num_classes, num_slots, dim))
        self.gate_logits = nn.Parameter(torch.zeros(num_classes, num_slots))

    def get_gates(self):
        return torch.sigmoid(self.gate_logits)

    def get_prototypes(self):
        return F.normalize(self.prototypes, dim=-1)

    def forward(self, r_norm):
        """r_norm: (B, M, d) -> g_part (B, C), s (B, C, M), a (C, M)."""
        P = self.get_prototypes()
        a = self.get_gates()
        s = torch.einsum('bmd,cmd->bcm', r_norm, P)
        g_part = (s * a.unsqueeze(0)).sum(dim=-1) / (a.sum(dim=-1).unsqueeze(0) + 1e-6)
        return g_part, s, a

    @torch.no_grad()
    def update_ema(self, r_norm, labels, momentum=0.99):
        P = self.prototypes
        for c in torch.unique(labels):
            mask = (labels == c)
            if mask.sum() == 0:
                continue
            r_c = r_norm[mask].mean(dim=0)
            P[c] = F.normalize(momentum * P[c] + (1 - momentum) * r_c, dim=-1)
        self.prototypes.copy_(P)

    @torch.no_grad()
    def update_ema_novel(self, r_norm, pseudo_labels, w, threshold=0.7, momentum=0.99):
        P = self.prototypes
        for c in torch.unique(pseudo_labels):
            mask = (pseudo_labels == c) & (w > threshold)
            if mask.sum() == 0:
                continue
            w_c = w[mask].view(-1, 1, 1)
            r_c = (r_norm[mask] * w_c).sum(dim=0) / (w_c.sum(dim=0) + 1e-6)
            P[c] = F.normalize(momentum * P[c] + (1 - momentum) * r_c, dim=-1)
        self.prototypes.copy_(P)


def compute_gate_reg_loss(a, M_min=1.0, lambda_bound=0.05):
    """Binarize gates + keep >= M_min slots open per class (BaCon, same math)."""
    loss_bin = (a * (1 - a)).mean()
    loss_bound = F.relu(M_min - a.sum(dim=-1)).mean()
    return loss_bin + lambda_bound * loss_bound, loss_bin, loss_bound


def compute_target_capacity(pi_hat, M):
    """Tail-aware target capacity (BaCon, same math).

    pi_hat: (C,) estimated class frequencies (counts are fine: only log-ratios
    matter). Returns M_c in [1, M]: rarest class -> 1 slot, most frequent -> M.
    """
    pi_hat = pi_hat.float()
    pi_min = pi_hat.min()
    pi_max = pi_hat.max()
    if pi_max <= pi_min:
        return torch.ones_like(pi_hat) * M
    log_pi = torch.log(pi_hat + 1e-8)
    log_min = torch.log(pi_min + 1e-8)
    log_max = torch.log(pi_max + 1e-8)
    ratio = (log_pi - log_min) / (log_max - log_min + 1e-8)
    M_c = 1.0 + (M - 1.0) * ratio
    return torch.clamp(M_c, 1.0, float(M))


def compute_dist_adaptive_gate_loss(a, M_c_target):
    """MSE between per-class open-slot count and its tail-aware target."""
    return F.mse_loss(a.sum(dim=-1), M_c_target.to(a.device, a.dtype))
