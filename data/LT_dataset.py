"""Long-tail list-file dataset ported from BaCon (data/LT_dataset.py + imagenet100.py resolver).

Resolves `<rel_path> <class_id>` lines across standard ILSVRC (.JPEG, padded or
unpadded), CMC (_000000.jpg), and renamed synset layouts identically to BaCon v5.
"""
import os
from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

_IMG_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def parse_prefix_and_int(filename):
    """Extract (prefix, int_id) from names like 'n02869837_7193.JPEG' or 'n02869837_007193.jpg'."""
    stem = os.path.splitext(filename)[0]
    if '_' not in stem:
        return None
    prefix, num_str = stem.rsplit('_', 1)
    if num_str.isdigit():
        return prefix, int(num_str)
    return None


def resolve_in_synset_dir(synset_dir, fname):
    """Resolve an ImageNet-100 filename inside synset_dir handling zero-padding and extension case."""
    synset_dir = Path(synset_dir)
    direct = synset_dir / fname
    if direct.is_file():
        return str(direct)
    parsed = parse_prefix_and_int(fname)
    if parsed is None or not synset_dir.is_dir():
        return None
    prefix, num_id = parsed
    for width in (6, 5, 7, 8, 0):
        num_part = f'{num_id:0{width}d}' if width > 0 else str(num_id)
        for ext in ('.JPEG', '.jpg', '.jpeg', '.JPG'):
            cand = synset_dir / f'{prefix}_{num_part}{ext}'
            if cand.is_file():
                return str(cand)
    return None


class LT_Dataset(Dataset):
    """Dataset backed by a `<rel_path> <class_id>` split text file (BaCon protocol)."""

    def __init__(self, root, txt, transform=None, target_transform=None, returnPath=False):
        self.img_path = []
        self.targets = []
        self.root = root
        self.transform = transform
        self.target_transform = target_transform
        self.returnPath = returnPath
        self.txt = txt

        synset_map = {}
        root_p = Path(root)
        if root_p.is_dir():
            scan_bases = [root_p] + [c for c in root_p.iterdir() if c.is_dir()]
            for base in scan_bases:
                for sub in ('train', 'val'):
                    sdir = base / sub
                    if sdir.is_dir():
                        for syn in sdir.iterdir():
                            if syn.is_dir() and (sub, syn.name) not in synset_map:
                                synset_map[(sub, syn.name)] = str(syn)

        synset_id_index = {}
        synset_sorted_files = {}

        def _ensure_indexed(key, sdir):
            if key in synset_id_index:
                return
            idx_map = {}
            files_list = []
            sdir_p = Path(sdir)
            if sdir_p.is_dir():
                entries = sorted(
                    (e for e in sdir_p.iterdir() if e.is_file() and e.suffix.lower() in _IMG_EXTS),
                    key=lambda p: p.name,
                )
                for entry in entries:
                    s_entry = str(entry)
                    files_list.append(s_entry)
                    pe = parse_prefix_and_int(entry.name)
                    if pe is not None and pe not in idx_map:
                        idx_map[pe] = s_entry
            synset_id_index[key] = idx_map
            synset_sorted_files[key] = files_list

        with open(txt, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                rel_path = parts[0]
                full_path = os.path.join(root, rel_path)
                if not os.path.isfile(full_path):
                    p_parts = rel_path.replace('\\', '/').strip('/').split('/')
                    if len(p_parts) >= 3:
                        sub_name, syn_name, fname = p_parts[0], p_parts[1], p_parts[2]
                        syn_dir = synset_map.get((sub_name, syn_name), os.path.join(root, sub_name, syn_name))
                        cand = os.path.join(syn_dir, fname)
                        if os.path.isfile(cand):
                            full_path = cand
                        else:
                            parsed = parse_prefix_and_int(fname)
                            if parsed is not None:
                                key = (sub_name, syn_name)
                                _ensure_indexed(key, syn_dir)
                                hit = synset_id_index[key].get(parsed)
                                if hit is not None:
                                    full_path = hit
                                else:
                                    local_idx = parsed[1]
                                    sfiles = synset_sorted_files[key]
                                    if 0 <= local_idx < len(sfiles):
                                        full_path = sfiles[local_idx]
                self.img_path.append(full_path)
                self.targets.append(int(parts[1]))

        self.uq_idxs = np.array(range(len(self)))

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        path = self.img_path[index]
        label = self.targets[index]

        with open(path, 'rb') as f:
            sample = Image.open(f).convert('RGB')

        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            label = self.target_transform(label)

        uq_idx = self.uq_idxs[index]
        return sample, label, uq_idx
