import numpy as np
from PIL import Image

from src.data import dhash, hamming, max_correlation, near_duplicates, splits
from src.evaluation import hide_lungs, rates, threshold_for_sensitivity


def test_dhash_survives_resize_and_separates_different_images():
    rng = np.random.default_rng(0)
    a = Image.fromarray((rng.random((200, 240)) * 255).astype(np.uint8)).filter(__import__("PIL.ImageFilter").ImageFilter.GaussianBlur(6))
    b = a.resize((120, 100))
    c = Image.fromarray((rng.random((200, 240)) * 255).astype(np.uint8)).filter(__import__("PIL.ImageFilter").ImageFilter.GaussianBlur(6))
    assert hamming(dhash(a), dhash(b)) <= 4
    assert hamming(dhash(a), dhash(c)) > 10
    assert near_duplicates([dhash(a)], [dhash(c), dhash(b)], max_bits=4) == [(0, 1)]


def test_splits_disjoint_and_use_official_test():
    split = np.array(["train"] * 100 + ["validation"] * 4 + ["test"] * 20)
    y = np.array([0, 1] * 62)
    tr, va, te = splits({"split": split, "y": y})
    assert not set(tr) & set(va) and not set(tr) & set(te) and not set(va) & set(te)
    assert set(te) == set(range(104, 124)) and {100, 101, 102, 103} <= set(va) and len(va) == 14


def test_threshold_reaches_target_sensitivity():
    y = np.array([0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.3, 0.7, 0.8, 0.9])
    t = threshold_for_sensitivity(y, p, 0.75)
    r = rates(y, p, t)
    assert r["sensitivity"] >= 0.75 and t == 0.7


def test_hide_lungs_keeps_only_border():
    x = np.full((1, 100, 100), 200, np.uint8)
    h = hide_lungs(x)
    assert h[0, 50, 50] == 0 and h[0, 5, 50] == 200 and h[0, 50, 95] == 200
    assert x[0, 50, 50] == 200


def test_max_correlation_separates_copies_from_lookalikes():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (3, 64, 64)).astype(np.uint8)
    copy = np.clip(base[1].astype(int) + rng.integers(-3, 4, (64, 64)), 0, 255).astype(np.uint8)
    corr, idx = max_correlation(np.stack([copy, base[2]]), base[:2])
    assert corr[0] > 0.98 and idx[0] == 1
    assert corr[1] < 0.5
