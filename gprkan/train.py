import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .models import DualAutoencoder


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)


def train_ae(patches, variant="A1", epochs=60, lr=1e-3, batch=64, lam=0.1, seed=0, device="cpu", verbose=False,
             min_steps=3000, history=None, val=None):
    """Train the dual autoencoder on CLEAN patches only. Loss = MSE(x, x_hat) + lam * MSE(z1, z2).
    Epochs are raised so that at least `min_steps` optimizer steps are made: with ~150 clean patches,
    60-80 epochs are only ~200 steps and the AE stays at the trivial x_hat = 0 solution.
    history: optional list, gets one dict per epoch (train loss, and val loss if `val` patches are given)."""
    set_seed(seed)
    ae = DualAutoencoder(variant, patches.shape[1]).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=lr)
    X = torch.from_numpy(patches)
    n = len(X)
    epochs = max(epochs, math.ceil(min_steps / math.ceil(n / batch)))
    for ep in range(epochs):
        ae.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, batch):
            x = X[perm[i:i + batch]].to(device)
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[3])                      # lateral flip augmentation
            xh, z1, z2 = ae(x)
            loss = F.mse_loss(xh, x) + lam * F.mse_loss(z2, z1)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(x)
        if history is not None:
            h = dict(epoch=ep, step=(ep + 1) * math.ceil(n / batch), train_loss=tot / n)
            if val is not None:
                h["val_loss"] = ae_loss(ae, val, lam, device)
            history.append(h)
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"  AE {variant} ep{ep:3d} loss {tot / n:.5f}")
    return ae.eval()


@torch.no_grad()
def ae_loss(ae, patches, lam=0.1, device="cpu", batch=256):
    ae.eval()
    tot = 0.0
    for i in range(0, len(patches), batch):
        x = torch.from_numpy(patches[i:i + batch]).to(device)
        xh, z1, z2 = ae(x)
        tot += (F.mse_loss(xh, x) + lam * F.mse_loss(z2, z1)).item() * len(x)
    return tot / len(patches)


def train_classifier(model, X, y, epochs=200, lr=5e-3, wd=1e-4, batch=128, seed=0, device="cpu", min_steps=1000,
                     history=None, val=None):
    """Cross-entropy with class-balanced weights. X: ndarray (n, d) or (n, C, H, W).
    Epochs are raised so that at least `min_steps` optimizer steps are made (same rule for every model).
    history: optional list, gets one dict per epoch (train loss/acc, and val loss/acc if val=(Xv, yv))."""
    set_seed(seed)
    model.to(device)
    X = torch.from_numpy(X); y_t = torch.from_numpy(y).long()
    K = int(y.max()) + 1
    cnt = np.bincount(y, minlength=K).astype(np.float32)
    w = torch.from_numpy(cnt.sum() / (K * np.maximum(cnt, 1))).to(device)
    n = len(X)
    epochs = max(epochs, math.ceil(min_steps / math.ceil(n / batch)))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot, hit, seen = 0.0, 0, 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            if len(idx) < 2:
                continue
            xb, yb = X[idx].to(device), y_t[idx].to(device)
            out = model(xb)
            loss = F.cross_entropy(out, yb, weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx); hit += (out.argmax(1) == yb).sum().item(); seen += len(idx)
        sched.step()
        if history is not None:
            h = dict(epoch=ep, step=(ep + 1) * math.ceil(n / batch), train_loss=tot / seen, train_acc=hit / seen)
            if val is not None:
                logits = torch.from_numpy(predict(model, val[0], device))
                yv = torch.from_numpy(val[1]).long()
                h["val_loss"] = F.cross_entropy(logits, yv, weight=w.cpu()).item()
                h["val_acc"] = (logits.argmax(1) == yv).float().mean().item()
            history.append(h)
    return model.eval()


@torch.no_grad()
def predict(model, X, device="cpu", batch=512):
    model.eval().to(device)
    out = []
    for i in range(0, len(X), batch):
        out.append(model(torch.from_numpy(X[i:i + batch]).to(device)).cpu())
    return torch.cat(out).numpy()
