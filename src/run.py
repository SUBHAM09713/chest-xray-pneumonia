"""Train, evaluate and stress-test the pneumonia classifier.

1. Near-duplicate images between training and test (difference hashing).
2. Shortcut check A: can the ORIGINAL IMAGE SIZE alone tell normal from pneumonia?
3. Main model: ResNet-18 fine-tuned; test AUC, sensitivity and specificity at 0.5 and at a
   threshold chosen on validation for >= 95% sensitivity (missing pneumonia is the costly error).
4. Grad-CAM on every test image; how much of the attention lies in the image border, where
   there is no lung.
5. Shortcut check B: the same model trained and tested with the central 70% x 70% of every
   image blacked out, so only the border is visible. Anything it learns there is not lung.

Usage:  python -m src.run        (SMOKE=1: 300 images, 1 epoch)
"""

import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from src import model as M
from src.data import load, max_correlation, near_duplicates, splits
from src.evaluation import hide_lungs, rates, threshold_for_sensitivity

ROOT = Path(__file__).resolve().parent.parent
SMOKE = os.environ.get("SMOKE") == "1"


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = load()
    tr, va, te = splits(d)
    if SMOKE:
        rng = np.random.default_rng(0)
        tr, va, te = (np.sort(rng.choice(s, min(len(s), n), replace=False)) for s, n in ((tr, 300), (va, 100), (te, 100)))
    x, y = d["x"], d["y"]
    res = {"images": {"train": len(tr), "validation": len(va), "test": len(te)},
           "pneumonia_share": {"train": round(float(y[tr].mean()), 3), "test": round(float(y[te].mean()), 3)}}

    # 1. near-duplicates across train/test: a coarse perceptual hash vs real pixel correlation
    pairs = near_duplicates(d["hash"][te], d["hash"][tr], max_bits=2)
    corr, nn_idx = max_correlation(x[te], x[tr])
    res["near_duplicates_test_vs_train"] = {
        "dhash_8x8_within_2_bits": {"pairs": len(pairs), "test_images_involved": len({i for i, _ in pairs})},
        "pixel_corr_32x32": {f">={t}": int((corr >= t).sum()) for t in (0.99, 0.98, 0.95)},
        "median_best_corr": round(float(np.median(corr)), 3),
        "same_label_when_corr>=0.95": round(float((y[te][corr >= 0.95] == y[tr][nn_idx[corr >= 0.95]]).mean()), 3)
        if (corr >= 0.95).any() else None}

    # 2. size-only shortcut
    def size_feats(idx):
        w, h = d["w"][idx].astype(float), d["h"][idx].astype(float)
        return np.c_[np.log(w), np.log(h), w / h]
    lr = LogisticRegression(max_iter=1000).fit(size_feats(tr), y[tr])
    res["shortcut_image_size_only"] = {"test_auc": round(float(roc_auc_score(y[te], lr.predict_proba(size_feats(te))[:, 1])), 4),
                                       "median_size": {lbl: [int(np.median(d["w"][tr][y[tr] == c])), int(np.median(d["h"][tr][y[tr] == c]))]
                                                       for c, lbl in ((0, "normal"), (1, "pneumonia"))}}
    print(res, flush=True)

    # 3. main model
    epochs = 1 if SMOKE else 6
    m, info = M.train(x[tr], y[tr], x[va], y[va], dev, epochs=epochs, log=lambda r: print("main", r, flush=True))
    pv, pt = M.predict(m, x[va], dev), M.predict(m, x[te], dev)
    t95 = threshold_for_sensitivity(y[va], pv, 0.95)
    res["main"] = {**info, "test_auc": round(float(roc_auc_score(y[te], pt)), 4),
                   "at_0.5": rates(y[te], pt, 0.5), "at_val_95_sensitivity": rates(y[te], pt, t95)}
    print("main", res["main"], flush=True)

    # 4. Grad-CAM
    cams = M.gradcam(m, x[te], dev)
    share = M.border_share(cams)
    uniform = 1 - (1 - 2 * 0.15) ** 2
    res["gradcam_border_share"] = {"mean": round(float(share.mean()), 4), "uniform_map_would_be": round(uniform, 4),
                                   "share_of_test_images_mostly_border": round(float((share > 0.5).mean()), 4)}

    # 5. lungs hidden
    mh, info_h = M.train(hide_lungs(x[tr]), y[tr], hide_lungs(x[va]), y[va], dev, epochs=epochs,
                         log=lambda r: print("hidden", r, flush=True))
    ph = M.predict(mh, hide_lungs(x[te]), dev)
    res["shortcut_lungs_hidden"] = {**info_h, "test_auc": round(float(roc_auc_score(y[te], ph)), 4),
                                    "at_0.5": rates(y[te], ph, 0.5)}
    print("hidden", res["shortcut_lungs_hidden"], flush=True)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    sfx = "_smoke" if SMOKE else ""
    (out / f"metrics{sfx}.json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(out / f"test_scores{sfx}.npz", y=y[te], main=pt, lungs_hidden=ph,
                        size_only=lr.predict_proba(size_feats(te))[:, 1], border_share=share)
    if not SMOKE:
        from src.plots import gradcam_grid, roc_chart
        curves = {"ResNet-18, full image": pt, "ResNet-18, lungs blacked out": ph,
                  "image size only (no pixels)": lr.predict_proba(size_feats(te))[:, 1]}
        roc_chart(y[te], curves, ROOT / "assets" / "roc.png")
        gradcam_grid(x[te], y[te], pt, cams, res["main"]["at_val_95_sensitivity"]["threshold"], ROOT / "assets" / "gradcam.png")
    print("CXR_DONE", flush=True)


if __name__ == "__main__":
    main()
