"""Long-tail list-file dataset ported from BaCon/data/LT_dataset.py for ImageNet-100 LT."""
import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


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

        with open(txt, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                self.img_path.append(os.path.join(root, parts[0]))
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
