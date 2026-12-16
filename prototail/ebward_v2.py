"""Pillar 1 + Pillar 2 v2 (EB-Ward / Cap-Ward) plug-and-play module for Alo_SelEx.

Implements:
  - Pillar 1: semantic_eb_ward (Cap-Ward / EB-Ward / Ward anchored merge) +
    eval_pillar1_split (Cap-Ward, EB-Ward, Ward, 10-NN Purity, Leak) + compute_effrank.
  - Pillar 2 v2:
      (A) EB-Hier: Drop-in replacement of level-0 SemiSupKMeans inside
          `extract_labeled_protos` with Semantic Cap-Ward/EB-Ward (exact 0..K-1 Known
          and K..C-1 Novel semantic indexing; feeds directly into SelEx's 65536-d
          projection-head hierarchical SupConLoss).
      (B) EB-FNM: Projection-space neutral False-Negative Masking inside SelEx's
          LabelSmoothingLoss InfoNCE (safely zeros masked entries in BOTH logits
          and smoothed target similarity so gradients on masked pairs are exactly 0).
"""
from __future__ import annotations

import random
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans


def _l2_norm_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


@contextmanager
def preserve_rng():
    """Preserve Python, NumPy, and PyTorch (CPU + CUDA) RNG states."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def compute_effrank(cls_features: torch.Tensor | np.ndarray) -> float:
    """Roy-Vetterli effective rank of mean-centered L2-normalized CLS features."""
    z = F.normalize(torch.as_tensor(cls_features, dtype=torch.float64), dim=-1)
    zc = z - z.mean(dim=0, keepdim=True)
    sigma = torch.linalg.svdvals(zc)
    total = sigma.sum()
    if float(total.item()) <= 0.0:
        return 0.0
    p = sigma / total
    p = p[p > 0]
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def semantic_eb_ward(
    xu: np.ndarray,
    xl: np.ndarray,
    yl: np.ndarray,
    num_classes: int,
    num_known: int,
    *,
    mode: str = "cap_ward",
    kappa: float = 1.5,
    overcluster_ratio: int = 2,
    seed: int = 0,
    n_init_fine: int = 2,
    fine_labels: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run anchored Cap-Ward / EB-Ward on unlabeled features `xu` + labeled anchors `(xl, yl)`."""
    xs_n = _l2_norm_np(xu)
    N, D = xs_n.shape
    C = int(num_classes)
    K_known = int(num_known)

    if fine_labels is None:
        k_fine = max(1, min(N, int(overcluster_ratio) * C))
        raw_fine = KMeans(
            n_clusters=k_fine,
            random_state=int(seed),
            n_init=int(n_init_fine),
        ).fit_predict(xs_n)
    else:
        raw_fine = np.asarray(fine_labels, dtype=np.int64)
    fine = np.unique(raw_fine, return_inverse=True)[1].reshape(-1).astype(np.int64)
    m = int(fine.max()) + 1

    yl_arr = np.asarray(yl, dtype=np.int64).reshape(-1)
    xl_n = _l2_norm_np(xl) if (xl is not None and len(yl_arr) > 0) else np.zeros((0, D), dtype=np.float32)
    anchored = len(yl_arr) > 0
    a_classes = np.unique(yl_arr) if anchored else np.zeros(0, dtype=np.int64)
    K = len(a_classes)
    n_nodes = m + K
    n_bar = np.float32(max(1.0, N / float(max(C, 1))))

    cnt = np.zeros(n_nodes, dtype=np.float32)
    tot = np.zeros((n_nodes, D), dtype=np.float32)
    np.add.at(cnt, fine, 1.0)
    np.add.at(tot, fine, xs_n)

    if anchored:
        a_idx = {int(c): m + j for j, c in enumerate(a_classes)}
        lab_node = np.asarray([a_idx[int(c)] for c in yl_arr], dtype=np.int64)
        np.add.at(cnt, lab_node, 1.0)
        np.add.at(tot, lab_node, xl_n)

    def _neff(c_arr: np.ndarray) -> np.ndarray:
        if mode == "cap_ward":
            return np.minimum(c_arr, n_bar)
        if mode == "eb_ward":
            s = np.float32(kappa) * n_bar
            return s * (c_arr / (c_arr + s))
        if mode == "ward":
            return c_arr
        raise ValueError(f"Unknown merge mode: {mode!r}")

    is_anchor = np.zeros(n_nodes, dtype=bool)
    is_anchor[m:] = True
    alive = cnt > 0
    allowed = alive[:, None] & alive[None, :] & ~(is_anchor[:, None] & is_anchor[None, :])
    np.fill_diagonal(allowed, False)

    safe = np.maximum(cnt, np.float32(1.0))
    mean = tot / safe[:, None]
    sq = np.sum(mean * mean, axis=1)
    d2 = np.maximum(np.float32(0.0), sq[:, None] + sq[None, :] - np.float32(2.0) * (mean @ mean.T))
    neff = _neff(cnt)
    w = (neff[:, None] * neff[None, :]) / np.maximum(neff[:, None] + neff[None, :], np.float32(1e-12))
    s_raw = np.where(allowed, -w * d2, np.float32(-np.inf))

    row_argmax = np.argmax(s_raw, axis=1)
    row_max = s_raw[np.arange(n_nodes), row_argmax]

    parent = np.arange(n_nodes, dtype=np.int64)
    groups = int(alive.sum())

    while groups > C:
        a = int(np.argmax(row_max))
        if not np.isfinite(row_max[a]):
            break
        b = int(row_argmax[a])
        if is_anchor[b] or (not is_anchor[a] and cnt[b] > cnt[a]):
            a, b = b, a
        cnt[a] += cnt[b]
        tot[a] += tot[b]
        parent[b] = a
        alive[b] = False
        allowed[b, :] = False
        allowed[:, b] = False
        s_raw[b, :] = -np.inf
        s_raw[:, b] = -np.inf
        row_max[b] = -np.inf
        safe[a] = max(cnt[a], np.float32(1.0))
        mean[a] = tot[a] / safe[a]
        sq[a] = float(mean[a] @ mean[a])
        d2_a = np.maximum(np.float32(0.0), sq[a] + sq - np.float32(2.0) * (mean @ mean[a]))
        neff[a] = _neff(cnt[a : a + 1])[0]
        w_a = (neff[a] * neff) / np.maximum(neff[a] + neff, np.float32(1e-12))
        rs = np.where(allowed[a, :], -w_a * d2_a, np.float32(-np.inf))
        s_raw[a, :] = rs
        s_raw[:, a] = rs

        row_argmax[a] = int(np.argmax(rs))
        row_max[a] = rs[row_argmax[a]]
        improved = rs > row_max
        row_max[improved] = rs[improved]
        row_argmax[improved] = a
        stale = alive & ((row_argmax == b) | ((row_argmax == a) & (~improved)))
        if stale.any():
            idx_s = np.where(stale)[0]
            ra = np.argmax(s_raw[idx_s], axis=1)
            row_argmax[idx_s] = ra
            row_max[idx_s] = s_raw[idx_s, ra]
        groups -= 1

    def _root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    roots = np.asarray([_root(i) for i in range(n_nodes)], dtype=np.int64)
    r_rows = roots[fine]

    nov_roots = [int(r) for r in np.unique(roots[alive]) if r < m]
    nov_roots.sort(key=lambda r: (-float(cnt[r]), r))
    num_novel = max(1, C - K_known)
    nov_to_sem = {r: K_known + (idx % num_novel) for idx, r in enumerate(nov_roots)}

    sem_u = np.empty(N, dtype=np.int64)
    in_anchor_u = r_rows >= m
    if in_anchor_u.any():
        sem_u[in_anchor_u] = a_classes[r_rows[in_anchor_u] - m]
    if (~in_anchor_u).any():
        sem_u[~in_anchor_u] = np.asarray([nov_to_sem[int(r)] for r in r_rows[~in_anchor_u]], dtype=np.int64)

    du_counts = np.bincount(sem_u, minlength=C).astype(np.float32)
    lab_counts = np.bincount(yl_arr, minlength=C).astype(np.float32) if anchored else np.zeros(C, dtype=np.float32)
    all_counts = du_counts + lab_counts

    macro_centroids = np.zeros((C, D), dtype=np.float32)
    populated = np.zeros(C, dtype=bool)
    for j, c in enumerate(a_classes):
        ci = int(c)
        if 0 <= ci < C and cnt[m + j] > 0:
            macro_centroids[ci] = tot[m + j]
            populated[ci] = True
    for r, ci in nov_to_sem.items():
        if 0 <= ci < C and cnt[r] > 0:
            macro_centroids[ci] += tot[r]
            populated[ci] = True
    if not populated.all():
        fallback = xs_n.mean(axis=0) if N > 0 else np.ones(D, dtype=np.float32)
        macro_centroids[~populated] = fallback
    macro_centroids = _l2_norm_np(macro_centroids)

    return {
        "sem_u": sem_u,
        "in_anchor_u": in_anchor_u,
        "du_counts": du_counts,
        "all_counts": all_counts,
        "macro_centroids": macro_centroids,
        "fine_u": fine,
    }


def apply_selex_fnm(
    contrastive_logits: torch.Tensor,
    similarity: torch.Tensor,
    cluster_ids: torch.Tensor,
    labeled_mask: torch.Tensor | None = None,
    known_targets: torch.Tensor | None = None,
    n_views: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Apply neutral EB-Ward False-Negative Masking cleanly to SelEx InfoNCE + LabelSmoothingLoss.

    Masks same-cluster negative pairs out of BOTH `contrastive_logits[:, 1:]` (-1e9 in fp32)
    AND `similarity[:, 1:]` (zeroed & renormalized) so masked entries never incur +1e9 loss
    or NaN gradients in LabelSmoothingLoss.
    """
    with torch.amp.autocast("cuda", enabled=False):
        contrastive_logits = contrastive_logits.float()
        similarity = similarity.float()
        dev = contrastive_logits.device
        n_total = int(contrastive_logits.size(0))
        b = n_total // int(n_views)
        cid = cluster_ids.to(dev).long().reshape(b)

        same_c = (cid[:, None] >= 0) & (cid[:, None] == cid[None, :])
        if labeled_mask is not None and known_targets is not None:
            lmask = labeled_mask.to(dev).bool().reshape(b)
            kt = known_targets.to(dev).long().reshape(b)
            ll = lmask[:, None] & lmask[None, :]
            fn_base = torch.where(ll, kt[:, None] == kt[None, :], same_c)
        else:
            fn_base = same_c

        sample_ids = torch.arange(b, device=dev).repeat(n_views)
        pos_mask_full = sample_ids.unsqueeze(0) == sample_ids.unsqueeze(1)
        eye = torch.eye(n_total, dtype=torch.bool, device=dev)
        pos_mask = pos_mask_full[~eye].view(n_total, -1)

        fn_full = fn_base.repeat(n_views, n_views)
        fn_off = fn_full[~eye].view(n_total, -1)
        neg_fn = fn_off[~pos_mask].view(n_total, -1)  # [n_total, N_neg]

        # Zero masked similarity entries and keep row valid (sum > 0 and >=1 unmasked negative)
        sim_pos = similarity[:, :1]
        sim_neg = similarity[:, 1:].masked_fill(neg_fn, 0.0)
        sim_cand = torch.cat([sim_pos, sim_neg], dim=1)
        row_sum = sim_cand.sum(dim=1, keepdim=True)
        row_ok = (~neg_fn).any(dim=1, keepdim=True) & (row_sum > 1e-12)
        eff_mask = neg_fn & row_ok

        sim_out = torch.where(row_ok, sim_cand / row_sum.clamp_min(1e-12), similarity)
        logits_neg = contrastive_logits[:, 1:].masked_fill(eff_mask, -1e9)
        logits_out = torch.cat([contrastive_logits[:, :1], logits_neg], dim=1)
        masked_frac = float(eff_mask.float().mean().item())
        return logits_out, sim_out, masked_frac


def knn10_purity(x: np.ndarray, y: np.ndarray, num_known: int) -> tuple[float, float, float]:
    xn = _l2_norm_np(x)
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    k = min(10, max(1, n - 1))
    hits = np.zeros(n, dtype=np.float32)
    for s in range(0, n, 1024):
        e = min(n, s + 1024)
        sim = xn[s:e] @ xn.T
        for i in range(e - s):
            sim[i, s + i] = -np.inf
        tk = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
        hits[s:e] = (y[tk] == y[s:e, None]).mean(axis=1)
    kn = y < int(num_known)
    all_p = 100.0 * float(hits.mean()) if n > 0 else float("nan")
    old_p = 100.0 * float(hits[kn].mean()) if kn.any() else float("nan")
    new_p = 100.0 * float(hits[~kn].mean()) if (~kn).any() else float("nan")
    return all_p, old_p, new_p


def eval_pillar1_split(
    x: np.ndarray,
    y: np.ndarray,
    xl: np.ndarray,
    yl: np.ndarray,
    num_classes: int,
    num_known: int,
    eval_fn,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, dict[str, float]]:
    xn = _l2_norm_np(x)
    xln = _l2_norm_np(xl)
    y = np.asarray(y, dtype=np.int64)
    yl = np.asarray(yl, dtype=np.int64)
    kn = y < int(num_known)
    p_all, p_old, p_new = knn10_purity(xn, y, num_known)
    out: dict[str, dict[str, float]] = {
        "knn10": {"all": p_all, "old": p_old, "new": p_new},
    }
    k_fine = max(1, min(len(xn), 2 * int(num_classes)))
    per_mode = {m: [] for m in ("cap_ward", "eb_ward", "ward")}
    for s in seeds:
        fine = KMeans(n_clusters=k_fine, random_state=int(s), n_init=2).fit_predict(xn)
        for m in ("cap_ward", "eb_ward", "ward"):
            res = semantic_eb_ward(
                xn, xln, yl, num_classes, num_known,
                mode=m, kappa=1.5, fine_labels=fine,
            )
            a, o, n_acc = eval_fn(y, res["sem_u"], kn)
            leak = 100.0 * float(res["in_anchor_u"][~kn].mean()) if (~kn).any() else 0.0
            per_mode[m].append((100.0 * float(a), 100.0 * float(o), 100.0 * float(n_acc), leak))
    for m, vals in per_mode.items():
        arr = np.asarray(vals, dtype=np.float64)
        out[m] = {
            "all": float(arr[:, 0].mean()),
            "all_std": float(arr[:, 0].std()),
            "old": float(arr[:, 1].mean()),
            "new": float(arr[:, 2].mean()),
            "leak": float(arr[:, 3].mean()),
        }
    return out
