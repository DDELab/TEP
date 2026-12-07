"""Bag tables, image loading, feature extraction/caching, and batching.

bags.csv is in "long" format, one row per image of a bag:

    bag_id,split,cover,stego,alpha,rate
    0,train,covers/00017.png,stego/bag0/00017.png,0.31,0.4
    0,train,covers/00433.png,stego/bag0/00433.png,0.49,0.4
    ...

Each bag_id defines a cover bag (column `cover`) and its stego twin (column `stego`).
`alpha` (optional) is the per-image payload estimated from the cover. `rate` is
optional and only used to group results in evaluation.

For unlabeled bags (inference only) use a single column `image` instead of cover/stego.
"""
import contextlib
import hashlib
import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Sampler
from tqdm import tqdm


def autocast(device):
    """Mixed precision on CUDA, no-op elsewhere."""
    if str(device).startswith("cuda"):
        return torch.autocast("cuda")
    return contextlib.nullcontext()


# ----------------------------------------------------------------------------- images
def load_image(path):
    """8-bit image -> (C, H, W) float32 in [0, 1] (pixels / 255), with C = 1 (gray) or 3 (RGB).

    Image files (png, pgm, ...) or .npy arrays with 0-255 values of shape (H, W), (H, W, 1)
    or (H, W, 3). Palette and
    alpha-channel images are converted to RGB / grayscale; the alpha channel is dropped.
    The channel count must match what SRNet was trained on (checked during extraction)."""
    if path.endswith(".npy"):
        x = np.load(path)
    else:
        im = Image.open(path)
        if im.mode in ("P", "RGBA", "CMYK", "YCbCr", "HSV", "LAB"):
            im = im.convert("RGB")
        elif im.mode == "LA":
            im = im.convert("L")
        x = np.asarray(im)
    if x.dtype == np.uint16 or x.max(initial=0) > 255:
        raise ValueError(f"{path}: expected 8-bit pixel values (0-255)")
    if x.ndim == 2:
        x = x[None]
    elif x.ndim == 3 and x.shape[2] in (1, 3):
        x = x.transpose(2, 0, 1)
    else:
        raise ValueError(f"{path}: expected a grayscale or RGB image, got shape {x.shape}")
    return torch.from_numpy(np.ascontiguousarray(x).astype(np.float32) / 255.0)


class _ImageList(Dataset):
    def __init__(self, paths, root):
        self.paths, self.root = paths, root

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return load_image(os.path.join(self.root, self.paths[i]))


def _as_list(batch):
    return batch


@torch.no_grad()
def extract(extractor, paths, root="", batch_size=64, num_workers=4, device="cpu"):
    """Run the frozen extractor once per unique path. Returns {path: feature (d,)}.

    Images of different sizes are allowed; same-size images are batched together."""
    uniq = sorted(set(paths))
    loader = DataLoader(_ImageList(uniq, root), batch_size=batch_size,
                        num_workers=num_workers, collate_fn=_as_list)
    out = []
    want = getattr(extractor, "in_chans", None)
    for b, imgs in enumerate(tqdm(loader, desc="extracting features")):
        if want is not None:
            for k, im in enumerate(imgs):
                if im.shape[0] != want:
                    kind = {1: "grayscale", 3: "RGB"}
                    raise ValueError(
                        f"{uniq[b * batch_size + k]} is {kind.get(im.shape[0], im.shape[0])} but SRNet was "
                        f"trained on {kind.get(want, want)} images; images must match what SRNet was trained on")
        with autocast(device):
            if all(im.shape == imgs[0].shape for im in imgs):
                f = extractor.features(torch.stack(imgs).to(device))
            else:
                f = torch.cat([extractor.features(im[None].to(device)) for im in imgs])
        out.append(f.float().cpu())
    feats = torch.cat(out).numpy()
    return dict(zip(uniq, feats))


# ----------------------------------------------------------------------------- bag tables
def read_bags(csv_path, need_split=False, need_alpha=False):
    """Read and validate a bag table. Returns (df, labeled)."""
    df = pd.read_csv(csv_path)
    cols = set(df.columns)
    labeled = {"cover", "stego"} <= cols
    if not labeled and "image" not in cols:
        raise ValueError(f"{csv_path}: needs columns cover + stego (training/evaluation) "
                         f"or image (unlabeled bags); found {sorted(cols)}")
    required = ["bag_id"] + (["split"] if need_split else []) + (["alpha"] if need_alpha else [])
    missing = [c for c in required if c not in cols]
    if missing:
        hint = " (or set data.use_alpha: false)" if "alpha" in missing else ""
        raise ValueError(f"{csv_path}: missing column(s) {missing}{hint}")
    for c in _path_columns(labeled) + (["alpha"] if need_alpha else []):
        if df[c].isna().any():
            raise ValueError(f"{csv_path}: column '{c}' has empty values "
                             f"(first at csv row {int(df.index[df[c].isna()][0]) + 2})")
    if "split" in cols and (df.groupby("bag_id")["split"].nunique() > 1).any():
        raise ValueError(f"{csv_path}: some bag_id has rows in more than one split")
    return df, labeled


def _path_columns(labeled):
    return ["cover", "stego"] if labeled else ["image"]


def _table_hash(df, labeled):
    """Fingerprint of the image paths, so a cache is never reused for a different table."""
    h = hashlib.sha1()
    for c in _path_columns(labeled):
        h.update("\n".join(df[c].astype(str)).encode())
    return h.hexdigest()


def extractor_id(weights):
    """Identifies the features by a content hash of the weights file.
    Independent of file location, so a cache can be moved between machines."""
    h = hashlib.sha1()
    with open(weights, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_feature_cache(df, labeled, extractor, cache_path, root="", ext_id="", **kw):
    """Extract features for every image in the table and save them row-aligned with df.

    Each unique path is processed once (covers shared by many bags are extracted once)."""
    cols = _path_columns(labeled)
    paths = [p for c in cols for p in df[c].tolist()]
    table = extract(extractor, paths, root=root, **kw)
    arrays = {c: np.stack([table[p] for p in df[c]]).astype(np.float32) for c in cols}
    np.savez(cache_path, table_hash=_table_hash(df, labeled), extractor_id=ext_id, **arrays)
    return arrays


def load_or_build_features(df, labeled, cache_path, extractor_fn=None, ext_id=None, root="", **kw):
    """Reuse a cache built from this exact table (and extractor, if one is given);
    otherwise extract with extractor_fn. Arrays are row-aligned with the csv rows."""
    if cache_path and os.path.exists(cache_path):
        z = np.load(cache_path)
        same_table = str(z["table_hash"]) == _table_hash(df, labeled)
        same_extractor = ext_id is None or str(z["extractor_id"]) == ext_id
        if same_table and same_extractor:
            return {k: z[k] for k in z.files if k not in ("table_hash", "extractor_id")}
        why = "a different bag table" if not same_table else "different extractor weights"
        if extractor_fn is None:
            raise ValueError(f"{cache_path} was built from {why}; pass the extractor weights to re-extract")
        print(f"[tep] {cache_path} was built from {why}; re-extracting")
    if extractor_fn is None:
        raise FileNotFoundError(f"no feature cache at {cache_path}; pass the extractor weights to create it")
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    return build_feature_cache(df, labeled, extractor_fn(), cache_path, root=root,
                               ext_id=ext_id or "", **kw)


# ----------------------------------------------------------------------------- datasets
def _groups(df):
    """Bag ids (in csv order) and, per bag, its csv row numbers."""
    g = df.groupby("bag_id", sort=False).indices          # positions within df
    pos = df.index.to_numpy()
    ids = list(g.keys())
    return ids, [pos[g[k]] for k in ids]


def _by_row(df, col):
    """Column as an array indexed by the original csv row number (df may be a split subset)."""
    out = np.zeros(df.index.max() + 1, dtype=np.float32)
    out[df.index.to_numpy()] = df[col].to_numpy(np.float32)
    return out


def _append_alpha(f, alpha):
    return np.concatenate([f, alpha[:, None].astype(np.float32)], axis=1)


class BagPairs(Dataset):
    """One item = (cover bag, stego bag) built from the same images, plus the bag's index.

    `df` may be a subset of the csv (e.g. one split); `feats` are the full-table arrays.
    Keeping the twins together in a batch means the model always sees the same content
    with and without the embedding.
    """
    def __init__(self, df, feats, use_alpha=False):
        self.bag_ids, self.bags = _groups(df)
        self.cover, self.stego = feats["cover"], feats["stego"]
        self.alpha = _by_row(df, "alpha") if use_alpha else None
        self.sizes = [len(b) for b in self.bags]

    def __len__(self):
        return len(self.bags)

    def __getitem__(self, i):
        rows = self.bags[i]
        c, s = self.cover[rows], self.stego[rows]
        if self.alpha is not None:          # same alpha for both twins (estimated from cover)
            c, s = _append_alpha(c, self.alpha[rows]), _append_alpha(s, self.alpha[rows])
        return torch.from_numpy(c), torch.from_numpy(s), i


class Bags(Dataset):
    """Unlabeled bags (column `image`), for inference only."""
    def __init__(self, df, feats, use_alpha=False):
        self.bag_ids, self.bags = _groups(df)
        self.feats = feats["image"]
        self.alpha = _by_row(df, "alpha") if use_alpha else None
        self.sizes = [len(b) for b in self.bags]

    def __len__(self):
        return len(self.bags)

    def __getitem__(self, i):
        rows = self.bags[i]
        f = self.feats[rows]
        if self.alpha is not None:
            f = _append_alpha(f, self.alpha[rows])
        return torch.from_numpy(f), i


def pad_bags(bags):
    """List of (n_i, d) tensors -> (B, n_max, d) padded tensor and (B, n_max) mask (True = pad)."""
    n_max = max(b.shape[0] for b in bags)
    x = torch.zeros(len(bags), n_max, bags[0].shape[1])
    mask = torch.ones(len(bags), n_max, dtype=torch.bool)
    for i, b in enumerate(bags):
        x[i, :len(b)] = b
        mask[i, :len(b)] = False
    return x, mask


def collate_pairs(batch):
    """-> x (2B, n_max, d), mask (2B, n_max), y (2B,) with 0 = cover / 1 = stego, idx (2B,)."""
    covers, stegos, idx = zip(*batch)
    x, mask = pad_bags(list(covers) + list(stegos))
    y = torch.cat([torch.zeros(len(covers)), torch.ones(len(stegos))]).long()
    idx = torch.tensor(idx * 2)
    return x, mask, y, idx


def collate_bags(batch):
    bags, idx = zip(*batch)
    x, mask = pad_bags(list(bags))
    return x, mask, torch.full((len(bags),), -1), torch.tensor(idx)


class SameSizeBatchSampler(Sampler):
    """Optional: batches contain one bag size only (no padding needed)."""
    def __init__(self, sizes, batch_size, shuffle=True, seed=0):
        self.by_size = {}
        for i, n in enumerate(sizes):
            self.by_size.setdefault(n, []).append(i)
        self.batch_size, self.shuffle = batch_size, shuffle
        self.rng = np.random.default_rng(seed)

    def _batches(self):
        out = []
        for idx in self.by_size.values():
            idx = self.rng.permutation(idx) if self.shuffle else np.array(idx)
            out += [idx[i:i + self.batch_size].tolist() for i in range(0, len(idx), self.batch_size)]
        if self.shuffle:
            self.rng.shuffle(out)
        return out

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        return sum(-(-len(v) // self.batch_size) for v in self.by_size.values())
