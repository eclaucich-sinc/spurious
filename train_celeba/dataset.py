import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

from config import (
    CELEBA_ROOT, IMG_SIZE, BLOND_HAIR_IDX, MALE_IDX, MAX_PER_GROUP
)


# ── Default transform ──────────────────────────────────────────────────────────

def default_transform(img_size: int = IMG_SIZE):
    """Standard CelebA pre-processing: centre-crop then resize to img_size²."""
    return transforms.Compose([
        transforms.CenterCrop(178),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5],
                             std=[0.5, 0.5, 0.5]),
    ])


# ── Low-level CSV reader (bypasses torchvision's checksum verification) ────────

def _load_celeba_csv(root: str, split: str):
    """Read the Kaggle CelebA CSVs directly and return (image_names, attr_array).

    Args:
        root:  directory containing list_attr_celeba.csv and
               list_eval_partition.csv, with img_align_celeba/ as a sub-folder.
        split: 'train' (partition=0), 'valid' (partition=1), or 'test' (partition=2).

    Returns:
        img_dir:    str — absolute path to the img_align_celeba/ folder.
        filenames:  list[str] — image filenames for the requested split.
        attrs:      np.ndarray [N, 40] of int8 (values are -1 or +1).
    """
    split_map = {'train': 0, 'valid': 1, 'test': 2}
    assert split in split_map, f"split must be one of {list(split_map)}"

    attr_csv  = os.path.join(root, 'list_attr_celeba.csv')
    part_csv  = os.path.join(root, 'list_eval_partition.csv')
    img_dir   = os.path.join(root, 'img_align_celeba/img_align_celeba')

    df_attr = pd.read_csv(attr_csv)
    df_part = pd.read_csv(part_csv)

    # Keep only the requested split
    split_ids = df_part.loc[df_part['partition'] == split_map[split], 'image_id'].values
    df_attr   = df_attr.set_index('image_id').loc[split_ids].reset_index()

    filenames = df_attr['image_id'].tolist()
    attrs     = df_attr.drop(columns=['image_id']).values.astype(np.int8)  # [N, 40]

    return img_dir, filenames, attrs


# ── Dataset ────────────────────────────────────────────────────────────────────

class SpuriousCelebA(Dataset):
    """Binary CelebA dataset (Blond vs Not-Blond) with controllable spurious
    correlation between hair colour and sex.

    Reads the Kaggle CelebA CSVs directly — no torchvision CelebA, no MD5 checks.

    The natural CelebA distribution is skewed: ~83 % of blond people are female
    while only ~58 % of non-blond people are female.  By varying the per-group
    keep rates you can amplify, neutralise, or reverse this correlation.

    Args:
        split:                'train', 'valid' or 'test'.
        blond_female_rate:    fraction of (blond,   female) samples to keep [0, 1].
        blond_male_rate:      fraction of (blond,   male)   samples to keep [0, 1].
        notblond_female_rate: fraction of (notblond, female) samples to keep [0, 1].
        notblond_male_rate:   fraction of (notblond, male)   samples to keep [0, 1].
        max_per_group:        hard cap per (label × sex) group before applying rates.
        balance:              if True, truncate all groups to the smallest group size
                              after the max_per_group cap (guarantees equal counts when
                              all rates are 1.0; analogous to the MNIST min-truncation).
        transform:            torchvision transform; defaults to default_transform().

    Attributes:
        targets:   list[int]  — 0 = not-blond, 1 = blond.
        is_female: list[bool] — True when the person is female (the spurious attr).
        data:      list[Tensor] — pre-loaded [3, H, W] tensors in [-1, 1].
    """

    def __init__(
        self,
        split: str = 'train',
        blond_female_rate:    float = 1.0,
        blond_male_rate:      float = 1.0,
        notblond_female_rate: float = 1.0,
        notblond_male_rate:   float = 1.0,
        max_per_group: int | None = MAX_PER_GROUP,
        balance: bool = False,
        transform=None,
    ):
        for name, val in [
            ("blond_female_rate",    blond_female_rate),
            ("blond_male_rate",      blond_male_rate),
            ("notblond_female_rate", notblond_female_rate),
            ("notblond_male_rate",   notblond_male_rate),
        ]:
            assert 0.0 <= val <= 1.0, f"{name} must be in [0, 1]"

        if transform is None:
            transform = default_transform()

        # ── Load CSVs ─────────────────────────────────────────────────────────
        img_dir, filenames, attrs = _load_celeba_csv(CELEBA_ROOT, split)

        # attrs columns are -1 / +1; convert to bool
        # BLOND_HAIR_IDX=9, MALE_IDX=20  (0-indexed attribute columns)
        is_blond_arr  = attrs[:, 11] == 1   # [N] bool
        is_bald_arr   = attrs[:, 4] == 1   # Bald idx is 4
        is_black_arr  = attrs[:, 8] == 1   # Black_Hair idx is 8
        is_smiling_arr = attrs[:, 30] == 1  # Smiling idx is 30
        has_eyeglasses_arr = attrs[:, 15] == 1
        has_mustache_arr = attrs[:, 22] == 1
        is_female_arr = attrs[:, MALE_IDX] != 1   # Male=1 → female when !=1

        # ── Bucket each sample into one of four groups ────────────────────────
        buckets: dict[tuple[int, bool], list[int]] = {
            (1, True):  [],   # blond   + female
            (1, False): [],   # blond   + male
            (0, True):  [],   # notblond + female
            (0, False): [],   # notblond + male
        }
        for idx in range(len(filenames)):
            
            label = 1 if is_blond_arr[idx] else 0
            other = True if bool(is_female_arr[idx]) else False

            buckets[(label, other)].append(idx)

        # Apply max_per_group cap then per-group keep rate
        rates = {
            (1, True):  blond_female_rate,
            (1, False): blond_male_rate,
            (0, True):  notblond_female_rate,
            (0, False): notblond_male_rate,
        }

        self.data:      list[torch.Tensor] = []
        self.targets:   list[int]          = []
        self.is_female: list[bool]         = []

        rng = np.random.default_rng(seed=42)

        # ── Apply max_per_group cap ────────────────────────────────────────────
        for key in buckets:
            if max_per_group is not None:
                buckets[key] = buckets[key][:max_per_group]

        # ── Optionally balance: truncate all groups to the smallest one ────────
        if balance:
            min_size = min(len(v) for v in buckets.values() if len(v) > 0)
            for key in buckets:
                if len(buckets[key]) > min_size:
                    chosen = rng.choice(buckets[key], size=min_size, replace=False).tolist()
                    buckets[key] = chosen

        for key, indices in buckets.items():
            label, female = key
            rate = rates[key]

            # sub-sample according to rate
            n_keep = int(round(len(indices) * rate))
            if n_keep == 0:
                continue
            chosen = rng.choice(indices, size=n_keep, replace=False).tolist()

            for idx in chosen:
                img_path = os.path.join(img_dir, filenames[idx])
                img = Image.open(img_path).convert('RGB')
                self.data.append(transform(img))
                self.targets.append(label)
                self.is_female.append(female)

        # ── Print distribution summary ────────────────────────────────────────
        def _count(lbl, fem):
            return sum(
                1 for t, f in zip(self.targets, self.is_female)
                if t == lbl and f == fem
            )

        print(
            f"[SpuriousCelebA | {split}]  "
            f"blond-female={_count(1,True):,}  blond-male={_count(1,False):,}  "
            f"notblond-female={_count(0,True):,}  notblond-male={_count(0,False):,}  "
            f"total={len(self.data):,}"
        )

    # ── Standard interface ────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx], self.is_female[idx]


# ── Visualisation sample builder ───────────────────────────────────────────────

def get_viz_samples_celeba(n: int = 5, split: str = 'test'):
    """Returns representative samples from all four (label × sex) groups, n each.

    Groups:
        A — Blond   + Female  (spurious: biased model should predict correctly)
        B — Blond   + Male    (counter-spurious: biased model may fail)
        C — NotBlond + Female  (spurious with label 0)
        D — NotBlond + Male    (counter-spurious with label 0)

    Returns:
        images    — torch.Tensor [4*n, 3, H, W]
        labels    — list[int]   true binary labels (1=blond, 0=not-blond)
        sublabels — list[str]   human-readable description per sample
        is_female — list[bool]  sex attribute
    """
    # Use balanced sampling to ensure all four groups are represented
    ds = SpuriousCelebA(
        split=split,
        blond_female_rate=1.0,
        blond_male_rate=1.0,
        notblond_female_rate=1.0,
        notblond_male_rate=1.0,
        max_per_group=MAX_PER_GROUP,
        balance=True,
    )

    g_bf  = [(x, y, f) for x, y, f in zip(ds.data, ds.targets, ds.is_female) if y == 1 and f][:n]
    g_bm  = [(x, y, f) for x, y, f in zip(ds.data, ds.targets, ds.is_female) if y == 1 and not f][:n]
    g_nbf = [(x, y, f) for x, y, f in zip(ds.data, ds.targets, ds.is_female) if y == 0 and f][:n]
    g_nbm = [(x, y, f) for x, y, f in zip(ds.data, ds.targets, ds.is_female) if y == 0 and not f][:n]

    all_samples = g_bf + g_bm + g_nbf + g_nbm
    images    = torch.stack([x for x, _, _ in all_samples])
    labels    = [y for _, y, _ in all_samples]
    is_female = [f for _, _, f in all_samples]
    sublabels = (
        ["Blond + Female"]   * len(g_bf)  +
        ["Blond + Male"]     * len(g_bm)  +
        ["NotBlond + Female"] * len(g_nbf) +
        ["NotBlond + Male"]   * len(g_nbm)
    )
    return images, labels, sublabels, is_female
