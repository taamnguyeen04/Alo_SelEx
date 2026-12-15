"""Unit tests for selex-prototail-v1 (CPU, no data, no weights; ~30 s).

    python -m pytest -q tests/test_selex_prototail.py
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
from _tiny import tiny_dino_v1, tiny_dinov2_reg, DIM  # noqa: E402


@pytest.mark.parametrize('make', [tiny_dino_v1, tiny_dinov2_reg])
def test_forward_tokens_cls_equals_model_forward(make):
    from prototail.selex_bridge import forward_tokens
    torch.manual_seed(0)
    m = make().eval()
    x = torch.randn(3, 3, 32, 32)
    with torch.no_grad():
        cls, patches = forward_tokens(m, x)
        ref = m(x)
    assert torch.allclose(cls, ref, atol=1e-6)
    assert patches.shape == (3, 16, DIM)          # registers (DINOv2 reg4) are excluded from patches


def test_uq_positions_matches_selex_on_dense_and_fixes_sparse():
    from prototail.selex_bridge import uq_positions
    rng = np.random.RandomState(0)
    dense = rng.permutation(50)                   # SSB case: ids are exactly 0..N-1 in loader order
    q = rng.choice(50, 20)
    assert np.array_equal(uq_positions(dense, q), np.argsort(dense)[q])
    sparse = rng.choice(10_000, 50, replace=False)   # long-tail subset: ids with gaps
    q = sparse[rng.choice(50, 20)]
    pos = uq_positions(sparse, torch.from_numpy(q))
    assert np.array_equal(sparse[pos], q)
    with pytest.raises(KeyError):
        uq_positions(sparse, np.array([10_001]))


def test_align_novel_recovers_permutation_and_keeps_known():
    from prototail.selex_bridge import align_novel_clusters
    torch.manual_seed(0)
    NL, K, d = 4, 9, 16
    protos = torch.randn(K, d)
    labels = torch.randint(0, K, (200,))
    _, _, prev, _ = align_novel_clusters(labels, protos, NL, None)
    perm = torch.cat([torch.arange(NL), NL + torch.randperm(K - NL)])      # new epoch: novel ids shuffled
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(K)
    labels2, protos2 = inv[labels], protos[perm] + 0.01 * torch.randn(K, d)
    lab_a, pro_a, _, match = align_novel_clusters(labels2, protos2, NL, prev)
    assert torch.equal(lab_a, labels) and match > 0.99
    assert torch.allclose(pro_a[:NL], protos2[:NL])
    # every image still sits on the same prototype vector after relabelling
    assert torch.allclose(pro_a[lab_a], protos2[labels2])


def test_schedule_keeps_200_epoch_fractions():
    from prototail.selex_bridge import resolve_schedule
    names = ['proto_ema_start', 'novel_ema_end', 'pseudo_warmup_epoch', 'pseudo_update_freq',
             'novel_warmup_epoch', 'novel_update_freq', 'est_freq']
    a = SimpleNamespace(epochs=200, **{k: None for k in names})
    assert resolve_schedule(a) == dict(proto_ema_start=30, novel_ema_end=60, pseudo_warmup_epoch=30,
                                       pseudo_update_freq=10, novel_warmup_epoch=50, novel_update_freq=10, est_freq=10)
    a = SimpleNamespace(epochs=50, **{k: None for k in names})
    a.est_freq = 5
    s = resolve_schedule(a)
    assert s['proto_ema_start'] == 8 and s['novel_ema_end'] == 15 and s['novel_warmup_epoch'] == 12 \
        and s['est_freq'] == 5


def _plugin(**kw):
    from prototail.selex_plugin import SelexProtoTail
    base = dict(use_parts=True, ablate_adaptive_capacity=False, enable_pseudo_labeling=False, num_labeled_classes=4,
                num_unlabeled_classes=3, num_slots=3, gate_init=-1.0, tau_c=0.1, part_lambda=0.5, aux_weight=0.5,
                aux_detach_global=False, aux_detach_patches=False, cap_weight=0.05, epochs=50, xce_weight=0.0,
                proto_ema_start=None, novel_ema_end=None, pseudo_warmup_epoch=None, pseudo_update_freq=None,
                novel_warmup_epoch=None, novel_update_freq=None, est_freq=None, ablate_confidence=False)
    base.update(kw)
    p = SelexProtoTail(SimpleNamespace(**base), DIM, torch.device('cpu'), log=lambda m: None)
    p.head.set_prototypes(torch.randn(7, DIM))
    return p


def _aux_channel_grads(**kw):
    torch.manual_seed(0)
    p = _plugin(**kw)
    m = tiny_dino_v1()
    for n, q in m.named_parameters():
        q.requires_grad = n.startswith('blocks.11.') or n.startswith('norm.')
    x = torch.randn(4, 3, 32, 32)
    cls, patches = p.features(m, torch.cat([x, x]))
    y = torch.tensor([0, 1, 2, 3])
    loss, _ = p.aux_loss(cls, patches, y, torch.ones(4, dtype=torch.bool))
    g = torch.autograd.grad(loss, cls, retain_graph=True, allow_unused=True)[0]
    cls_grad = 0.0 if g is None else g.abs().sum().item()
    loss.backward()
    b11 = sum(q.grad.abs().sum().item() for n, q in m.named_parameters() if n.startswith('blocks.11.') and q.grad is not None)
    return cls_grad, b11, p.part_module.queries.grad.abs().sum().item()


def test_aux_ce_gradient_channels():
    c, b, q = _aux_channel_grads()
    assert c > 0 and b > 0 and q > 0
    c, b, q = _aux_channel_grads(aux_detach_global=True)
    assert c == 0 and b > 0 and q > 0
    c, b, q = _aux_channel_grads(aux_detach_global=True, aux_detach_patches=True)
    assert c == 0 and b == 0 and q > 0


def test_prototype_head_is_cosine_over_tau():
    from prototail.selex_bridge import PrototypeHead
    h = PrototypeHead(5, 8, temperature=0.1)
    P = torch.randn(5, 8)
    h.set_prototypes(P)
    f = torch.randn(3, 8)
    ref = torch.nn.functional.normalize(f, dim=-1) @ torch.nn.functional.normalize(P, dim=-1).T / 0.1
    assert torch.allclose(h(f), ref, atol=1e-6)


def test_imb_ratio_guard():
    from data.get_datasets import get_datasets
    with pytest.raises(ValueError, match='not supported'):
        get_datasets('cifar100', None, None, SimpleNamespace(imb_ratio=20, train_classes=range(80),
                                                              prop_train_labels=0.5))


def test_cub_loads_without_attributes_folder(tmp_path, monkeypatch):
    from PIL import Image
    root = tmp_path / 'CUB_200_2011'
    (root / 'images' / 'a').mkdir(parents=True)
    for i in (1, 2, 3):
        Image.new('RGB', (8, 8)).save(root / 'images' / 'a' / f'{i}.jpg')
    (root / 'images.txt').write_text(''.join(f'{i} a/{i}.jpg\n' for i in (1, 2, 3)))
    (root / 'image_class_labels.txt').write_text('1 1\n2 2\n3 1\n')
    (root / 'train_test_split.txt').write_text('1 1\n2 1\n3 0\n')
    import data.cub as cub
    ds = cub.CustomCub2011(root=str(tmp_path), train=True, download=False)
    assert len(ds) == 2 and ds.attr is None and ds[1][1] == 1


def test_known_clusters_take_label_ids_in_ss_kmeans():
    """SelEx's SS-K-means puts labelled class c in cluster c (needed for class-indexed global evidence)."""
    from methods.clustering.faster_mix_k_means_pytorch import K_Means
    torch.manual_seed(0)
    centers = torch.randn(6, 8) * 5
    l_t = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    l_f = centers[l_t] + 0.1 * torch.randn(8, 8)
    u_t = torch.randint(0, 6, (60,))
    u_f = centers[u_t] + 0.1 * torch.randn(60, 8)
    km = K_Means(k=6, max_iterations=10, n_init=2, pairwise_batch_size=None)
    np.random.seed(0)
    km.fit_mix(u_f, l_f, l_t)
    assert torch.equal(km.labels_[:8].cpu(), l_t)
