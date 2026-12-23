"""ResNet-18 (ImageNet weights) fine-tuned on grey X-rays, and Grad-CAM for it."""

import numpy as np
import torch
import torch.nn as nn

MEAN, STD = 0.485 * 255, 0.229 * 255     # grey copy of ImageNet's normalisation


def make_model():
    from torchvision.models import ResNet18_Weights, resnet18
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


def to_tensor(x_uint8):
    """(n, H, W) uint8 -> (n, 3, H, W) float, normalised; grey copied into 3 channels."""
    t = (torch.as_tensor(x_uint8, dtype=torch.float32) - MEAN) / STD
    return t.unsqueeze(1).expand(-1, 3, -1, -1).contiguous()


def augment(xb, rng):
    """Light augmentation on a uint8 batch: small shifts, flips are NOT used (the heart sits on
    the left; a flipped X-ray is not a plausible X-ray), brightness/contrast jitter."""
    out = np.empty_like(xb)
    for i, x in enumerate(xb):
        dy, dx = rng.integers(-12, 13, 2)
        x = np.roll(np.roll(x, dy, 0), dx, 1)
        a, b = rng.uniform(0.85, 1.15), rng.uniform(-15, 15)
        out[i] = np.clip(x.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    return out


def train(x, y, xv, yv, device, epochs=6, lr=3e-4, bs=32, seed=0, log=print):
    """Keeps the epoch with the best validation AUC."""
    from sklearn.metrics import roc_auc_score
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = make_model().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(x) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    loss_fn = nn.CrossEntropyLoss()
    best = (-1.0, None, 0)
    for ep in range(epochs):
        m.train()
        for idx in np.array_split(rng.permutation(len(x)), (len(x) + bs - 1) // bs):
            xb = to_tensor(augment(x[idx], rng)).to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                loss = loss_fn(m(xb), torch.as_tensor(y[idx]).to(device))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        auc = roc_auc_score(yv, predict(m, xv, device))
        log({"epoch": ep + 1, "val_auc": round(float(auc), 4)})
        if auc > best[0]:
            best = (auc, {k: v.detach().clone() for k, v in m.state_dict().items()}, ep + 1)
    m.load_state_dict(best[1])
    m.eval()
    return m, {"best_epoch": best[2], "val_auc": round(float(best[0]), 4)}


@torch.no_grad()
def predict(m, x, device, bs=128):
    """Probability of pneumonia."""
    m.eval()
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            out.append(torch.softmax(m(to_tensor(x[i:i + bs]).to(device)).float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def gradcam(m, x, device, target=1):
    """Grad-CAM on the last residual block for class `target`; returns (n, 224, 224) maps in [0, 1]."""
    feats, grads = {}, {}
    h1 = m.layer4.register_forward_hook(lambda mod, i, o: feats.__setitem__("a", o))
    h2 = m.layer4.register_full_backward_hook(lambda mod, gi, go: grads.__setitem__("g", go[0]))
    maps = []
    try:
        for i in range(len(x)):
            xb = to_tensor(x[i:i + 1]).to(device).requires_grad_(True)
            m.zero_grad()
            m(xb)[0, target].backward()
            w = grads["g"].mean((2, 3), keepdim=True)
            cam = torch.relu((w * feats["a"]).sum(1, keepdim=True))
            cam = torch.nn.functional.interpolate(cam, size=x.shape[1:], mode="bilinear", align_corners=False)[0, 0]
            cam = cam / (cam.max() + 1e-8)
            maps.append(cam.detach().cpu().numpy())
    finally:
        h1.remove()
        h2.remove()
    return np.stack(maps)


def border_share(cams, frac=0.15):
    """Share of each Grad-CAM map's total weight that falls in the outer `frac` of the image,
    where there is no lung (labels, markers, edges, shoulders)."""
    n = cams.shape[1]
    b = int(n * frac)
    inner = cams[:, b:n - b, b:n - b].sum((1, 2))
    total = cams.sum((1, 2)) + 1e-8
    return 1 - inner / total
