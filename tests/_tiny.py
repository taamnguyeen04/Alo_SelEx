"""CPU test stand-ins for SelEx: tiny versions of SelEx's OWN ViT classes and a
synthetic long-tailed GCD dataset with non-dense uq_idxs (like the BaCon LT
splits). Nothing here is used by training code."""
import os
import sys
from copy import deepcopy
from functools import partial

import numpy as np
import torch
import torch.nn as nn

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from data.data_utils import MergedDataset  # noqa: E402

IMG, PATCH, DIM = 32, 8, 32


def tiny_dino_v1():
    from models.vision_transformer import VisionTransformer
    return VisionTransformer(img_size=[IMG], patch_size=PATCH, embed_dim=DIM, depth=12, num_heads=2, mlp_ratio=2,
                             qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))


def tiny_dinov2_reg():
    from models.vision_transformer2 import DinoVisionTransformer
    return DinoVisionTransformer(img_size=IMG, patch_size=PATCH, embed_dim=DIM, depth=12, num_heads=2, mlp_ratio=2,
                                 init_values=1.0, block_chunks=0, num_register_tokens=4)


class FakeGCD(torch.utils.data.Dataset):
    def __init__(self, raw_targets, patterns, uq_idxs, seed):
        self.targets = [int(t) for t in raw_targets]
        self.uq_idxs = np.asarray(uq_idxs)
        self.patterns = patterns
        self.noise_seed = np.random.RandomState(seed).randint(0, 10 ** 6, size=len(self.targets))
        self.transform = None
        self.target_transform = None

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(int(self.noise_seed[i]))
        img = self.patterns[self.targets[i]] + 0.3 * torch.randn(3, IMG, IMG, generator=g)
        if self.transform is not None:
            img = self.transform(img)
        t = self.targets[i]
        if self.target_transform is not None:
            t = self.target_transform(t)
        return img, t, self.uq_idxs[i]


def train_tf(x):
    if torch.rand(1).item() < 0.5:
        x = x.flip(-1)
    return x + 0.05 * torch.randn_like(x)


def test_tf(x):
    return x


def make_fake_splits(n_known=6, n_novel=4, seed=0):
    """Long-tailed classes; uq_idxs are NOT 0..N-1 (gaps, like a LT subset of a train set)."""
    rng = np.random.RandomState(seed)
    raw_ids = rng.permutation(np.arange(100, 100 + n_known + n_novel))
    known_raw, novel_raw = sorted(raw_ids[:n_known].tolist()), sorted(raw_ids[n_known:].tolist())
    g = torch.Generator().manual_seed(seed)
    patterns = {int(r): torch.randn(3, IMG, IMG, generator=g) for r in raw_ids}
    lab_t, unl_t = [], []
    for k, r in enumerate(known_raw + novel_raw):
        n = max(4, int(40 * 0.6 ** (k % 5)))
        if r in known_raw:
            n_lab = max(2, n // 2)
            lab_t += [r] * n_lab
            unl_t += [r] * (n - n_lab)
        else:
            unl_t += [r] * n
    ids = np.sort(rng.choice(np.arange(5 * (len(lab_t) + len(unl_t))), size=len(lab_t) + len(unl_t), replace=False))
    perm = rng.permutation(len(ids))
    lab_ids, unl_ids = ids[perm[:len(lab_t)]], ids[perm[len(lab_t):]]
    test_t = [r for r in known_raw + novel_raw for _ in range(6)]
    return (known_raw, novel_raw, FakeGCD(lab_t, patterns, lab_ids, seed + 1),
            FakeGCD(unl_t, patterns, unl_ids, seed + 2), FakeGCD(test_t, patterns, np.arange(len(test_t)), seed + 3))


def install_fakes(C, backbone='v1'):
    """Monkeypatch methods/contrastive_training/contrastive_training.py (module C) for CPU runs."""
    known_raw, novel_raw, lab, unl, test = make_fake_splits()

    def fake_get_class_splits(args):
        args.image_size = IMG
        args.train_classes, args.unlabeled_classes = known_raw, novel_raw
        return args

    def fake_get_datasets(name, train_transform, test_transform, args):
        mapping = {c: i for i, c in enumerate(list(args.train_classes) + list(args.unlabeled_classes))}
        tt = (lambda x: mapping[x])
        ds = {'train_labelled': deepcopy(lab), 'train_unlabelled': deepcopy(unl), 'test': deepcopy(test)}
        for d in ds.values():
            d.target_transform = tt
        ds['train_labelled'].transform = train_transform
        ds['train_unlabelled'].transform = train_transform
        ds['test'].transform = test_transform
        unl_test = deepcopy(ds['train_unlabelled'])
        unl_test.transform = test_transform
        return MergedDataset(deepcopy(ds['train_labelled']), deepcopy(ds['train_unlabelled'])), ds['test'], unl_test, ds

    C.get_class_splits = fake_get_class_splits
    C.get_datasets = fake_get_datasets
    C.get_transform = lambda kind, image_size=32, args=None: (train_tf, test_tf)
    C.build_backbone = lambda args: (tiny_dino_v1() if backbone == 'v1' else tiny_dinov2_reg())
    C.dataset_configs['fake'] = dict(unsupervised_smoothing=0.75, temperature=0.25, grad_from_block=10, epochs=6,
                                     unbalanced=False)
    return known_raw, novel_raw
