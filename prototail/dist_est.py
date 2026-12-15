"""Class-frequency estimate pi_hat for the tail-aware capacity loss.

Port of BaCon/model/dist_est.py (branch prototail_v1) to the single-backbone
SimGCD. Same algorithm:
  1. CLS features (L2-normalized) of ALL train images (labeled + unlabeled),
     test transform.
  2. K-means with K = num_classes.
  3. Hungarian on the labeled images (row-normalized by cluster size) aligns
     one cluster to every class column.
  4. Known classes: cluster sizes of the clusters aligned to known classes,
     assigned BY RANK of the labeled counts (largest labeled class gets the
     largest aligned cluster), exactly like BaCon.
  5. Novel classes: sizes of the remaining aligned clusters, sorted
     descending, assigned to novel indices in order (BaCon behaviour; novel
     head dims are permutation-free, so this order is arbitrary — see the
     agent guide, section "Quyết định còn mở").
Only labels of the LABELED set are used (protocol-valid).
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


@torch.no_grad()
def extract_cls_features(backbone, loader, device):
    """Returns (feats (N, d) float32 np, targets (N,), mask_lab (N,) bool)."""
    backbone.eval()
    feats, targets, mask_lab = [], [], []
    for batch in loader:
        images, labels, _, m = batch
        images = images.to(device, non_blocking=True)
        f = backbone(images)
        feats.append(F.normalize(f.float(), dim=-1).cpu().numpy())
        targets.append(np.asarray(labels).reshape(-1))
        mask_lab.append(np.asarray(m).reshape(-1).astype(bool))
    return (np.concatenate(feats).astype(np.float32), np.concatenate(targets).astype(int),
            np.concatenate(mask_lab))


def estimate_counts_from_features(feats, targets, mask_lab, num_labeled, num_classes,
                                  n_init=10, seed=0):
    """BaCon dist_est on precomputed features. Returns np.float32 (num_classes,)."""
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=num_classes, random_state=seed, n_init=n_init).fit(feats)
    preds = km.labels_.astype(int)
    ins_num = np.bincount(preds, minlength=num_classes).astype(np.float64)

    lab_pred = preds[mask_lab]
    lab_true = targets[mask_lab].astype(int)
    w = np.zeros((num_classes, num_classes), dtype=np.float64)
    np.add.at(w, (lab_pred, lab_true), 1.0)
    w /= np.maximum(ins_num, 1.0)[:, None]
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    cluster_of_class = np.empty(num_classes, dtype=int)
    cluster_of_class[col_ind] = row_ind          # class column j -> aligned cluster

    est = np.ones(num_classes, dtype=np.float64)
    lab_counts = np.bincount(lab_true[lab_true < num_labeled], minlength=num_labeled)
    known_sizes = ins_num[cluster_of_class[:num_labeled]]
    est[np.argsort(lab_counts, kind='stable')] = np.sort(known_sizes, kind='stable')
    est[num_labeled:] = np.sort(ins_num[cluster_of_class[num_labeled:]])[::-1]
    return est.astype(np.float32)


@torch.no_grad()
def dist_est(backbone, train_all_test_loader, args, device):
    feats, targets, mask_lab = extract_cls_features(backbone, train_all_test_loader, device)
    est = estimate_counts_from_features(
        feats, targets, mask_lab, args.num_labeled_classes, args.num_classes,
        n_init=int(getattr(args, 'est_kmeans_n_init', 10)), seed=0)
    return torch.from_numpy(est)
