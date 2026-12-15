"""Glue between SelEx (non-parametric, SS-K-means based) and the ProtoTail part branch.

SelEx has no classifier head. ProtoTail needs class-indexed "global evidence"
to fuse with the part evidence, and class-indexed pseudo-labels. Here both
come from SelEx's OWN level-0 SS-K-means prototypes (recomputed every epoch):
  * known clusters 0..NL-1 are seeded by the labelled class means, so their
    index IS the class label;
  * novel clusters NL..K-1 are re-initialised by k-means++ every epoch, so
    align_novel_clusters() permutes them to match the previous epoch
    (Hungarian on cosine) -> stable novel indices for the novel part
    prototypes and for novel pseudo-labels. SelEx's own losses are invariant
    to this permutation (cluster ids are only compared for equality).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def forward_tokens(model, images):
    """(cls, patches) from a SelEx ViT (DINO v1 vision_transformer or DINOv2
    vision_transformer2 with registers). cls == model(images)."""
    if hasattr(model, 'prepare_tokens_with_masks'):
        x = model.prepare_tokens_with_masks(images)
    else:
        x = model.prepare_tokens(images)
    for blk in model.blocks:
        x = blk(x)
    x = model.norm(x)
    n_reg = int(getattr(model, 'num_register_tokens', 0) or 0)
    return x[:, 0], x[:, 1 + n_reg:]


def uq_positions(uq_index, uq_idxs):
    """Position of each id of `uq_idxs` inside `uq_index` (unique ids, any order).

    Replaces SelEx's `np.argsort(uq_index)[uq_idxs]`, which is only right when
    the ids are exactly 0..N-1 (true for the SSB splits, false for long-tail
    subsets, where it silently picks wrong rows or goes out of range)."""
    uq_index = np.asarray(uq_index).astype(np.int64)
    q = np.asarray(uq_idxs.cpu() if torch.is_tensor(uq_idxs) else uq_idxs).astype(np.int64)
    order = np.argsort(uq_index, kind='stable')
    pos = np.searchsorted(uq_index[order], q)
    if np.any(pos >= len(order)) or np.any(uq_index[order][np.minimum(pos, len(order) - 1)] != q):
        raise KeyError('uq_positions: some ids are not in uq_index')
    return order[pos]


def align_novel_clusters(labels, protos, num_labeled, prev_novel=None):
    """Permute novel cluster ids (>= num_labeled) to best match `prev_novel`
    (previous epoch's novel prototypes, rows NL..K-1). Returns
    (labels', protos', novel_protos_for_next_epoch, mean cosine of the match)."""
    K = protos.shape[0]
    NL = int(num_labeled)
    cur = F.normalize(protos[NL:].float(), dim=-1)
    if prev_novel is None or prev_novel.shape != cur.shape:
        return labels, protos, cur.detach().clone(), float('nan')
    sim = (cur @ prev_novel.to(cur.device).T).cpu().numpy()          # (new j, old i)
    sim = np.nan_to_num(sim, nan=-1.0)
    rows, cols = linear_sum_assignment(-sim)
    old_of_new = np.empty(K - NL, dtype=np.int64)
    old_of_new[rows] = cols
    perm = torch.arange(K, device=labels.device)
    perm[NL:] = torch.from_numpy(old_of_new + NL).to(labels.device)   # new id -> aligned id
    labels2 = perm[labels.long()]
    protos2 = protos.clone()
    protos2[NL + torch.from_numpy(old_of_new).to(protos.device)] = protos[NL:]
    match = float(sim[rows, cols].mean())
    return labels2, protos2, F.normalize(protos2[NL:].float(), dim=-1).detach().clone(), match


class PrototypeHead(nn.Module):
    """Class-indexed 'global head' for SelEx: cosine to the (aligned) level-0
    prototypes divided by a temperature. Parameter-free; prototypes are a buffer
    refreshed every epoch with set_prototypes()."""

    def __init__(self, num_classes, dim, temperature=0.1):
        super().__init__()
        self.temperature = float(temperature)
        self.register_buffer('protos', torch.zeros(num_classes, dim))

    @torch.no_grad()
    def set_prototypes(self, protos):
        p = torch.nan_to_num(protos.float(), nan=0.0)
        self.protos.copy_(F.normalize(p, dim=-1).to(self.protos.device))

    def cosine(self, feats):
        return F.normalize(feats.float(), dim=-1) @ self.protos.T

    def forward(self, feats):
        return self.cosine(feats) / self.temperature


def resolve_schedule(args):
    """ProtoTail milestones were set for 200-epoch hosts (EMA from ep30, novel
    EMA until ep60, pseudo from ep30 every 10, novel door from ep50 every 10,
    pi_hat every 10). SelEx trains 20-50 epochs, so unset values keep the SAME
    FRACTION of training. Explicit CLI values win."""
    E = int(args.epochs)

    def frac(f):
        return max(1, int(round(f * E)))
    defaults = dict(proto_ema_start=frac(30 / 200), novel_ema_end=frac(60 / 200),
                    pseudo_warmup_epoch=frac(30 / 200), pseudo_update_freq=frac(10 / 200),
                    novel_warmup_epoch=frac(50 / 200), novel_update_freq=frac(10 / 200),
                    est_freq=frac(10 / 200))
    for k, v in defaults.items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    return {k: getattr(args, k) for k in defaults}
