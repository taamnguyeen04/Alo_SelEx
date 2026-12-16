"""ImageNet-100 Long-Tail dataloader matching the BaCon protocol 100%.

Uses the fixed BaCon list splits (`splits/imagenet100/imageNet_100_LT_train_cmc.txt`
with 12,205 LT train images across 100 classes, min=6 max=1,280; and
`ImageNet_100_test_cmc.txt` with 5,000 balanced test images, 50/class).
Known classes = 0..49, Novel classes = 50..99, labelled split uses seed=416 and
anno_ratio=50 (50% of each known class -> labelled; remaining 50% + all novel
classes -> unlabelled), preserving the exact BaCon split while merging the
unlabelled known/novel parts into a single LT_Dataset so SelEx's transform
assignment and ProtoTail's ReloadPseudoDataset (.uq_idxs) work seamlessly.
"""
import os
from copy import deepcopy

import numpy as np
import torch
import torchvision

from config import imagenet_root
from data.LT_dataset import LT_Dataset

_REPO_SPLITS_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'splits', 'imagenet100')
)


class ImageNetBase(torchvision.datasets.ImageFolder):

    def __init__(self, root, transform):
        super(ImageNetBase, self).__init__(root, transform)
        self.uq_idxs = np.array(range(len(self)))

    def __getitem__(self, item):
        img, label = super().__getitem__(item)
        uq_idx = self.uq_idxs[item]
        return img, label, uq_idx


def subsample_dataset(dataset, idxs):
    idxs = np.asarray(idxs, dtype=np.int64)
    if hasattr(dataset, 'img_path'):
        dataset.img_path = [dataset.img_path[i] for i in idxs]
    if hasattr(dataset, 'imgs'):
        dataset.imgs = [dataset.imgs[i] for i in idxs]
    if hasattr(dataset, 'samples'):
        dataset.samples = [dataset.samples[i] for i in idxs]
    dataset.targets = np.asarray(dataset.targets)[idxs].tolist()
    dataset.uq_idxs = dataset.uq_idxs[idxs]
    return dataset


def subsample_classes(dataset, include_classes=list(range(1000))):
    include_set = set(include_classes)
    cls_idxs = [x for x, t in enumerate(dataset.targets) if t in include_set]
    dataset = subsample_dataset(dataset, cls_idxs)
    return dataset


def _merge_lt_datasets(ds_known, ds_unknown):
    """Concatenate two LT_Dataset subsets into one LT_Dataset preserving exact order and uq_idxs."""
    merged = deepcopy(ds_known)
    merged.img_path = list(ds_known.img_path) + list(ds_unknown.img_path)
    merged.targets = list(ds_known.targets) + list(ds_unknown.targets)
    merged.uq_idxs = np.concatenate([ds_known.uq_idxs, ds_unknown.uq_idxs])
    return merged


def _resolve_split_txt(filename, root):
    candidates = [
        os.path.join(_REPO_SPLITS_DIR, filename),
        os.path.join(root, filename) if root else '',
        os.path.join('/kaggle/input/imagenet100-cmc', filename),
        os.path.join('/kaggle/input/datasets/minhtmnguyntrn/imagenet100-cmc', filename),
        os.path.join('splits', 'imagenet100', filename),
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    return None


def _select_split_txts(root):
    from data.LT_dataset import resolve_in_synset_dir

    std_tr = _resolve_split_txt('imageNet_100_LT_train.txt', root)
    std_te = _resolve_split_txt('ImageNet_100_test.txt', root)
    cmc_tr = _resolve_split_txt('imageNet_100_LT_train_cmc.txt', root)
    cmc_te = _resolve_split_txt('ImageNet_100_test_cmc.txt', root)

    use_cmc = False
    if cmc_tr is not None:
        with open(cmc_tr, encoding='utf-8') as f:
            first_cmc = f.readline().strip().split()[0]
        if root and os.path.isfile(os.path.join(root, first_cmc)):
            use_cmc = True
        elif std_tr is not None:
            with open(std_tr, encoding='utf-8') as f:
                first_std = f.readline().strip().split()[0]
            std_exists = bool(root and os.path.isfile(os.path.join(root, first_std)))
            if not std_exists and root:
                p_parts = first_std.replace('\\', '/').strip('/').split('/')
                if len(p_parts) >= 3:
                    std_exists = resolve_in_synset_dir(os.path.join(root, p_parts[0], p_parts[1]), p_parts[2]) is not None
            if not std_exists:
                use_cmc = True
        else:
            use_cmc = True

    if use_cmc and cmc_tr is not None:
        te = cmc_te or std_te
        if te is not None:
            return cmc_tr, te
    if std_tr and std_te:
        return std_tr, std_te
    if cmc_tr and cmc_te:
        return cmc_tr, cmc_te
    raise FileNotFoundError(
        f'ImageNet-100 LT split txt files not found in {_REPO_SPLITS_DIR} or {root}'
    )


def get_imagenet_100_datasets(train_transform, test_transform, train_classes=range(50),
                              prop_train_labels=0.5, split_train_val=False, seed=0,
                              imb_ratio=None, args=None):
    """Load ImageNet-100 LT with exact BaCon split protocol (seed=416, anno_ratio=50)."""
    del prop_train_labels, split_train_val, seed, imb_ratio   # fixed LT txt + BaCon seed=416, anno_ratio=50
    root = getattr(args, 'data_root', None) or os.environ.get('SELEX_IMAGENET_ROOT') or imagenet_root
    txt_path, test_txt_path = _select_split_txts(root)

    total_class = 100
    anno_ratio = 50
    split_seed = 416

    whole_training_set = LT_Dataset(root=root, txt=txt_path, transform=train_transform)
    whole_training_set.target_transform = None

    known_list = list(train_classes)
    unknown_list = list(range(len(known_list), total_class))
    whole_known_classes_set = subsample_classes(deepcopy(whole_training_set), include_classes=known_list)

    # Save/restore RNG state around BaCon's fixed seed=416 so the split is bit-for-bit identical
    # to BaCon while keeping SelEx's training seed (--seed 1/2/3) intact.
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        torch.manual_seed(split_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(split_seed)
            torch.cuda.manual_seed_all(split_seed)
        np.random.seed(split_seed)

        labeled_known_idxs = []
        unlabeled_known_idxs = []
        known_targets = np.asarray(whole_known_classes_set.targets)
        for cls in np.unique(known_targets):
            cls_idxs = np.where(known_targets == cls)[0]
            v_ = np.random.choice(
                cls_idxs, replace=False,
                size=(int((1 - anno_ratio / 100) * len(cls_idxs)),),
            )
            v_set = set(v_.tolist())
            t_ = [x for x in cls_idxs if x not in v_set]
            labeled_known_idxs.extend(t_)
            unlabeled_known_idxs.extend(v_.tolist())
    finally:
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)

    lt_labeled_known_dataset = subsample_dataset(deepcopy(whole_known_classes_set), labeled_known_idxs)
    lt_unlabeled_known_dataset = subsample_dataset(deepcopy(whole_known_classes_set), unlabeled_known_idxs)
    lt_unlabeled_unknown_dataset = subsample_classes(deepcopy(whole_training_set), include_classes=unknown_list)

    train_dataset_labelled = lt_labeled_known_dataset
    train_dataset_unlabelled = _merge_lt_datasets(lt_unlabeled_known_dataset, lt_unlabeled_unknown_dataset)
    test_dataset = LT_Dataset(root=root, txt=test_txt_path, transform=test_transform)

    all_datasets = {
        'train_labelled': train_dataset_labelled,
        'train_unlabelled': train_dataset_unlabelled,
        'val': None,
        'test': test_dataset,
    }
    return all_datasets
