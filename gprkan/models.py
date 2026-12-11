"""PyTorch models: dual-pass conv autoencoder, KAN (B-spline), MLP, small CNN."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# bottleneck channels -> compression x16 / x32 / x64 for a 176x32 patch
AE_BOTTLENECK = {"A1": 16, "A2": 8, "A3": 4}


class DualAutoencoder(nn.Module):
    """x -> z1 -> x_hat -> z2.  Anomaly score A(x) = mean((z1 - z2)^2).
    Trained only on clean soil: a clean patch is reconstructed well and re-encodes to a similar
    latent code, while an anomaly is projected onto the 'clean manifold', so z2 drifts from z1."""

    def __init__(self, variant="A1", in_ch=1):
        super().__init__()
        bn = AE_BOTTLENECK[variant]
        self.bn = bn
        self.in_ch = in_ch

        def down(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride=2, padding=1), nn.ReLU(inplace=True))

        def up(i, o):
            return nn.Sequential(nn.ConvTranspose2d(i, o, 3, stride=2, padding=1, output_padding=1),
                                 nn.ReLU(inplace=True))

        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.ReLU(inplace=True),
            down(16, 32), down(32, 32), down(32, 32), nn.Conv2d(32, bn, 3, stride=2, padding=1))
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(bn, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(inplace=True),
            up(32, 32), up(32, 32), up(32, 16),
            nn.Conv2d(16, in_ch, 3, padding=1), nn.Tanh())

    def forward(self, x):
        z1 = self.encoder(x)
        x_hat = self.decoder(z1)
        z2 = self.encoder(x_hat)
        return x_hat, z1, z2


class KANLinear(nn.Module):
    """One KAN layer: y_j = sum_i [ w_b,ji * silu(x_i) + sum_m c_jim * B_m(x_i) ]
    with cubic B-splines (order k) on a uniform grid of G intervals.
    Parameters per edge: (G + k) spline coefficients + 1 base weight = G + k + 1
    (the paper counts G+k+2 including one per-edge scale; we count real tensors, see count_params)."""

    def __init__(self, n_in, n_out, grid_size=10, spline_order=3, grid_range=(-3.0, 3.0)):
        super().__init__()
        self.n_in, self.n_out, self.G, self.k = n_in, n_out, grid_size, spline_order
        h = (grid_range[1] - grid_range[0]) / grid_size
        knots = torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0]
        self.register_buffer("grid", knots.expand(n_in, -1).contiguous())  # (n_in, G+2k+1)
        self.base_weight = nn.Parameter(torch.empty(n_out, n_in))
        self.spline_weight = nn.Parameter(torch.empty(n_out, n_in, grid_size + spline_order))
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.spline_weight, std=0.1)

    def bases(self, x):
        """Cox-de Boor recursion. x: (B, n_in) -> (B, n_in, G+k)."""
        g = self.grid
        x = x.unsqueeze(-1)
        b = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
        for j in range(1, self.k + 1):
            b = ((x - g[:, :-(j + 1)]) / (g[:, j:-1] - g[:, :-(j + 1)]) * b[:, :, :-1]
                 + (g[:, j + 1:] - x) / (g[:, j + 1:] - g[:, 1:-j]) * b[:, :, 1:])
        return b

    def forward(self, x):
        x = x.clamp(self.grid[0, self.k], self.grid[0, -self.k - 1] - 1e-6)  # keep inside the grid
        base = F.linear(F.silu(x), self.base_weight)
        spl = F.linear(self.bases(x).reshape(x.shape[0], -1), self.spline_weight.reshape(self.n_out, -1))
        return base + spl

    def extra_flops(self, batch=1):
        """Element-wise FLOPs not seen by the matmul counter: Cox-de Boor + silu (approximate)."""
        per_in = sum((self.G + 2 * self.k - j) * 9 for j in range(1, self.k + 1)) + (self.G + 2 * self.k) * 2 + 4
        return batch * self.n_in * per_in


class KAN(nn.Module):
    def __init__(self, widths, grid_size=10, spline_order=3):
        super().__init__()
        self.layers = nn.ModuleList(KANLinear(a, b, grid_size, spline_order)
                                    for a, b in zip(widths[:-1], widths[1:]))

    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x

    def extra_flops(self, batch=1):
        return sum(l.extra_flops(batch) for l in self.layers)


class MLP(nn.Module):
    def __init__(self, widths):
        super().__init__()
        L = []
        for i, (a, b) in enumerate(zip(widths[:-1], widths[1:])):
            L.append(nn.Linear(a, b))
            if i < len(widths) - 2:
                L.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*L)

    def forward(self, x):
        return self.net(x)

    def extra_flops(self, batch=1):
        return 0


class SmallCNN(nn.Module):
    """End-to-end baseline: raw patch -> class (no autoencoder, no separate stage)."""

    def __init__(self, in_ch=1, n_classes=5, width=16):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(in_ch, width), blk(width, 2 * width), blk(2 * width, 4 * width), blk(4 * width, 4 * width),
                               nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(4 * width, n_classes)

    def forward(self, x):
        return self.head(self.f(x))

    def extra_flops(self, batch=1):
        return 0


class HybridCNN(nn.Module):
    """CNN feature extractor (same as SmallCNN) + LayerNorm + exchangeable head, trained end-to-end.
    head: 'kan' (KAN [4w, hidden, n]), 'mlp' (parameter-matched to the KAN head) or 'linear'.
    LayerNorm keeps the features ~N(0, 1), i.e. inside the KAN spline grid [-3, 3]."""

    def __init__(self, in_ch=1, n_classes=5, width=16, head="kan", kan_hidden=16, grid_size=10):
        super().__init__()
        self.f = SmallCNN(in_ch, n_classes, width).f
        d = 4 * width
        self.norm = nn.LayerNorm(d)
        if head == "kan":
            self.head = KAN([d, kan_hidden, n_classes], grid_size)
        elif head == "mlp":
            self.head = matched_mlp(d, n_classes, count_params(KAN([d, kan_hidden, n_classes], grid_size)))
        else:
            self.head = nn.Linear(d, n_classes)

    def forward(self, x):
        return self.head(self.norm(self.f(x)))

    def extra_flops(self, batch=1):
        return self.head.extra_flops(batch) if hasattr(self.head, "extra_flops") else 0


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def matched_mlp(n_in, n_out, target_params, depth=1):
    """MLP [n_in, h(, h), n_out] whose parameter count is closest to target_params."""
    best, best_d = None, 1e18
    for h in range(2, 512):
        w = [n_in] + [h] * depth + [n_out]
        n = sum(a * b + b for a, b in zip(w[:-1], w[1:]))
        if abs(n - target_params) < best_d:
            best, best_d = w, abs(n - target_params)
    return MLP(best)
