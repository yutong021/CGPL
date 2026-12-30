"""The RGB student.

Input: `n_cams` 128x128 RGB images and robot proprioception; no object state. One 4-conv encoder
per camera (with pixel-coordinate channels) -> 256-d each, concatenated with the normalised
proprioception, 3x512 MLP -> action in units of the codec's scale. A second head on the same
feature regresses the privileged object poses; it exists for training only.
"""

from __future__ import annotations

import torch
import torch.nn as nn

SIZE = 128


def mlp(i: int, o: int, hidden) -> nn.Sequential:
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(inplace=True)]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class Encoder(nn.Module):
    def __init__(self, out: int = 256):
        super().__init__()
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, SIZE), torch.linspace(-1, 1, SIZE), indexing="ij")
        self.register_buffer("coords", torch.stack([xs, ys])[None])
        self.conv = nn.Sequential(
            nn.Conv2d(5, 32, 5, 2, 2), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(inplace=True),
        )
        self.fc = nn.Sequential(nn.Linear(64 * (SIZE // 16) ** 2, out), nn.LayerNorm(out), nn.ELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.cat([x.float() / 255.0 - 0.5, self.coords.expand(x.shape[0], -1, -1, -1)], 1)
        return self.fc(self.conv(z).flatten(1))


class RgbPolicy(nn.Module):
    def __init__(self, prop_dim: int, priv_dim: int, n_cams: int, act_dim: int, feat: int = 256):
        super().__init__()
        self.enc = nn.ModuleList([Encoder(feat) for _ in range(n_cams)])
        self.register_buffer("prop_mean", torch.zeros(prop_dim))
        self.register_buffer("prop_std", torch.ones(prop_dim))
        self.register_buffer("priv_mean", torch.zeros(priv_dim))
        self.register_buffer("priv_std", torch.ones(priv_dim))
        d = feat * n_cams + prop_dim
        self.actor = mlp(d, act_dim, (512, 512, 512))
        self.aux_priv = mlp(d, priv_dim, (512, 512))   # training only

    def features(self, img: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
        """img uint8 (B, n_cams, 3, H, W); prop (B, P), raw."""
        p = ((prop - self.prop_mean) / self.prop_std).clamp(-8, 8)
        return torch.cat([e(img[:, i]) for i, e in enumerate(self.enc)] + [p], -1)

    def forward(self, img: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
        return self.actor(self.features(img, prop))


def augment(x: torch.Tensor, shift: int = 4, color: float = 0.1) -> torch.Tensor:
    """uint8 (B, 3, H, W): per-sample integer shift and brightness / contrast jitter."""
    B, C, H, W = x.shape
    x = x.float()
    if shift > 0:
        xp = torch.nn.functional.pad(x, (shift,) * 4, mode="replicate")
        dy = torch.randint(0, 2 * shift + 1, (B,), device=x.device)
        dx = torch.randint(0, 2 * shift + 1, (B,), device=x.device)
        iy = (torch.arange(H, device=x.device)[None] + dy[:, None])[:, None, :, None].expand(B, C, H, W + 2 * shift)
        ix = (torch.arange(W, device=x.device)[None] + dx[:, None])[:, None, None, :].expand(B, C, H, W)
        x = xp.gather(2, iy).gather(3, ix)
    if color > 0:
        gain = 1 + color * (2 * torch.rand(B, 1, 1, 1, device=x.device) - 1)
        bias = 255 * color * (2 * torch.rand(B, 1, 1, 1, device=x.device) - 1)
        m = x.mean((1, 2, 3), keepdim=True)
        x = (x - m) * gain + m + bias
    return x.clamp(0, 255).round().to(torch.uint8)
