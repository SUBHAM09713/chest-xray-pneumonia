"""Paediatric chest X-rays, normal vs pneumonia (Kermany et al., 2018, Cell; CC BY 4.0),
via the hf-vision/chest-xray-pneumonia copy on the Hugging Face Hub.

5,856 images from children aged 1-5 at Guangzhou Women and Children's Medical Center.
Official split: 5,216 train / 16 validation / 624 test. Sixteen validation images are too few to
choose anything with, so validation here = the official 16 + a stratified 10% of train.

Images are stored at 224 x 224 (grey, uint8) with their original width and height kept, because
image size turns out to be one of the shortcut checks.
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPO = "hf-vision/chest-xray-pneumonia"
SIZE = 224


def parquet_urls():
    import json
    import urllib.request
    api = f"https://huggingface.co/api/datasets/{REPO}/parquet/default"
    with urllib.request.urlopen(api) as r:
        return json.load(r)          # {"train": [...], "validation": [...], "test": [...]}


def load():
    cache = ROOT / "data" / "cxr.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return {k: z[k] for k in z.files}
    from PIL import Image
    cache.parent.mkdir(exist_ok=True)
    out = {"x": [], "y": [], "split": [], "w": [], "h": [], "hash": []}
    for split, urls in parquet_urls().items():
        for u in urls:
            for _, r in pd.read_parquet(u).iterrows():
                im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("L")
                out["w"].append(im.width)
                out["h"].append(im.height)
                out["hash"].append(dhash(im))
                out["x"].append(np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.uint8))
                out["y"].append(int(r["label"]))
                out["split"].append(split)
    arr = {"x": np.stack(out["x"]), "y": np.array(out["y"]), "split": np.array(out["split"]),
           "w": np.array(out["w"]), "h": np.array(out["h"]), "hash": np.array(out["hash"], dtype=np.uint64)}
    np.savez(cache, **arr)
    return arr


def dhash(im, n=8):
    """64-bit difference hash: near-identical images (resized, re-saved) get hashes that differ
    in only a few bits."""
    from PIL import Image
    g = np.asarray(im.convert("L").resize((n + 1, n), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def hamming(a, b):
    return bin(int(a) ^ int(b)).count("1")


def near_duplicates(hashes_a, hashes_b, max_bits=2):
    """Pairs (i, j) with hash distance <= max_bits between two sets of images."""
    b = np.asarray(hashes_b, dtype=np.uint64)
    pairs = []
    for i, h in enumerate(np.asarray(hashes_a, dtype=np.uint64)):
        x = np.bitwise_xor(b, h)
        d = np.array([bin(int(v)).count("1") for v in x])
        pairs += [(i, int(j)) for j in np.flatnonzero(d <= max_bits)]
    return pairs


def max_correlation(images_a, images_b, size=32, chunk=512):
    """For each image in a, its highest pixel correlation with any image in b (32×32 thumbnails).

    A perceptual hash at 8×8 was tried first and flagged 491 of 624 test images as near-duplicates of
    training images; chest X-rays simply look alike at that size. Correlation of real thumbnails
    separates true copies (≥ 0.98) from look-alikes (typically ~0.92)."""
    def thumbs(x):
        x = np.asarray(x, dtype=np.float32)
        n, h, w = x.shape
        fh, fw = h // size, w // size                       # block-average down to size×size
        t = x[:, :fh * size, :fw * size].reshape(n, size, fh, size, fw).mean((2, 4)).reshape(n, -1)
        t -= t.mean(1, keepdims=True)
        return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)

    B = thumbs(images_b)
    best, arg = [], []
    for i in range(0, len(images_a), chunk):
        c = thumbs(images_a[i:i + chunk]) @ B.T
        best.append(c.max(1)); arg.append(c.argmax(1))
    return np.concatenate(best), np.concatenate(arg)


def splits(d, seed=0, val_frac=0.10):
    """Indices for train / validation / test (see module docstring)."""
    rng = np.random.default_rng(seed)
    tr = np.flatnonzero(d["split"] == "train")
    val = []
    for c in (0, 1):
        idx = tr[d["y"][tr] == c]
        val += list(rng.choice(idx, int(len(idx) * val_frac), replace=False))
    val = np.array(sorted(set(val) | set(np.flatnonzero(d["split"] == "validation"))))
    train = np.setdiff1d(tr, val)
    return train, val, np.flatnonzero(d["split"] == "test")
