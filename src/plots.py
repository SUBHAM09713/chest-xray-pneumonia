import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def roc_chart(y, curves, path):
    from sklearn.metrics import roc_auc_score, roc_curve
    path.parent.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4.6), dpi=120)
    colors = ["#2a6fb0", "#c0392b", "#888888"]
    for (name, p), c in zip(curves.items(), colors):
        f, t, _ = roc_curve(y, p)
        ax.plot(f, t, color=c, lw=2, label=f"{name} (AUC {roc_auc_score(y, p):.2f})")
    ax.plot([0, 1], [0, 1], color="#ccc", ls=":")
    ax.set_xlabel("false alarm rate (1 - specificity)")
    ax.set_ylabel("pneumonia found (sensitivity)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Test set (624 X-rays)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def gradcam_grid(x, y, p, cams, threshold, path, n=8, seed=0):
    """Two correct pneumonia calls, two correct normals, two missed pneumonias, two false alarms."""
    rng = np.random.default_rng(seed)
    pred = p >= threshold
    groups = [("pneumonia, found", (y == 1) & pred), ("normal, correct", (y == 0) & ~pred),
              ("pneumonia, missed", (y == 1) & ~pred), ("normal, false alarm", (y == 0) & pred)]
    picks = []
    for name, mask in groups:
        idx = np.flatnonzero(mask)
        picks += [(name, i) for i in rng.choice(idx, min(2, len(idx)), replace=False)] if len(idx) else []
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.4), dpi=110)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, i) in zip(axes.T.flat, picks):
        ax.imshow(x[i], cmap="gray")
        ax.imshow(cams[i], cmap="jet", alpha=0.35)
        ax.set_title(f"{name}\np(pneumonia) = {p[i]:.2f}", fontsize=8)
    fig.suptitle("Grad-CAM: where the model looked when scoring 'pneumonia' (red = most)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
