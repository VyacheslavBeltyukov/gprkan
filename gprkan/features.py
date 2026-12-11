"""AE-derived anomaly scores and compact feature vectors for the classifiers."""
import numpy as np
import torch


@torch.no_grad()
def ae_outputs(ae, patches, device="cpu", batch=256):
    """patches: (M, C, H, W) float32 ndarray. Returns dict of per-patch quantities."""
    ae.eval().to(device)
    S, R, Z, Rb, Rw = [], [], [], [], []
    for i in range(0, len(patches), batch):
        x = torch.from_numpy(patches[i:i + batch]).to(device)
        xh, z1, z2 = ae(x)
        dz = (z1 - z2) ** 2                                   # (B, bn, h, w)
        S.append(dz.mean((1, 2, 3)).cpu())                    # anomaly score A(x)
        Z.append(dz.mean((2, 3)).cpu())                       # per-channel latent drift (bn)
        res = (x - xh).abs().mean(1)                          # (B, H, W) residual map
        R.append((x - xh).pow(2).mean((1, 2, 3)).cpu())       # reconstruction MSE
        B, H, W = res.shape
        Rb.append(res.reshape(B, 8, H // 8, W).mean((2, 3)).cpu())   # 8 depth bands
        Rw.append(res.reshape(B, H, 4, W // 4).mean((1, 3)).cpu())   # 4 lateral bands
    c = lambda a: torch.cat(a).numpy()
    return dict(score=c(S), recon=c(R), zch=c(Z), rdepth=c(Rb), rwidth=c(Rw))


def feature_matrix(o):
    """[score, recon, latent-channel drifts, 8 depth-band residuals, 4 lateral-band residuals]."""
    return np.column_stack([np.log10(o["score"] + 1e-9), np.log10(o["recon"] + 1e-9),
                            np.log10(o["zch"] + 1e-9), o["rdepth"] * 10, o["rwidth"] * 10]).astype(np.float32)


class Standardizer:
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        return self

    def __call__(self, X, clip=2.9):
        return np.clip((X - self.mu) / self.sd, -clip, clip).astype(np.float32)
