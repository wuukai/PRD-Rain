import math
import torch
from torch import nn
import torch.nn.functional as F
from .fusion import Res
from .background import pool, Y


def match(z, alpha):
    # Block matching on downsampled, overlapping neighbourhood descriptors.
    rgb = F.avg_pool2d(z, 8)
    n, c, h, w = rgb.shape
    q = F.unfold(F.pad(rgb, (1,) * 4, "reflect"), 3).transpose(1, 2)
    loc = (
        torch.stack(
            torch.meshgrid(
                torch.arange(h, device=z.device),
                torch.arange(w, device=z.device),
                indexing="ij",
            ),
            -1,
        )
        .float()
        .reshape(-1, 2)
    )
    far = torch.cdist(loc, loc) > 2.1
    cost = -(torch.cdist(q, q).square() / 0.35 + 4 * F.avg_pool2d(alpha, 8).flatten(2))
    cost.masked_fill_(~far, -1e4)
    score, index = cost.topk(5)
    weight = score.softmax(-1)
    vals = rgb.flatten(2).transpose(1, 2)[
        torch.arange(n, device=z.device)[:, None, None], index
    ]
    ref = (vals * weight[..., None]).sum(2).transpose(1, 2).reshape(n, 3, h, w)
    return F.interpolate(
        ref - rgb, size=z.shape[-2:], mode="bilinear", align_corners=False
    )


def features(x, z, a, b):
    ray = 1 - z
    alpha = (((x - z) * ray).sum(1, True) / (ray.square().sum(1, True) + 0.015)).clamp(
        0, 0.98
    )
    y = Y(z)
    mean = pool(y, 7)
    std = (pool(y * y, 7) - mean * mean).clamp_min(0).sqrt()
    gx = F.pad(0.5 * (y[:, :, :, 2:] - y[:, :, :, :-2]), (1, 1, 0, 0), "replicate")
    gy = F.pad(0.5 * (y[:, :, 2:] - y[:, :, :-2]), (0, 0, 1, 1), "replicate")
    xx, yy, xy = pool(torch.cat([gx * gx, gy * gy, gx * gy], 1), 7).chunk(3, 1)
    norm = xx + yy + 1e-5
    u = (xx - yy) / norm
    v = 2 * xy / norm
    # Extrapolate along the background tangent using the tensor quadratic form.
    weighted = 0
    den = 0
    pad = F.pad(y, (3,) * 4, "reflect")

    def shift(i, j):
        return pad[:, :, 3 + i : 3 + i + y.size(2), 3 + j : 3 + j + y.size(3)]

    for i, j in [(0, 3), (3, 0), (2, 2), (2, -2)]:
        w = torch.exp(
            -5 * (xx * j * j + yy * i * i + 2 * xy * i * j) / (norm * (i * i + j * j))
        )
        weighted = weighted + w * (shift(i, j) + shift(-i, -j)) * 0.5
        den = den + w
    tangent = weighted / den - y
    return torch.cat(
        [
            x,
            z,
            (x - z) * 3,
            alpha,
            (a - b) * 32,
            (z - b) * 32,
            (y - mean) * 6,
            std * 4,
            u,
            v,
            match(z, alpha) * 3,
            tangent * 5,
        ],
        1,
    )


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(28, 32, 3, padding=1),
            Res(32),
            Res(32),
            Res(32),
            Res(32),
            nn.Conv2d(32, 3, 3, padding=1),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, c, z, t):
        return self.body(torch.cat([c, z, t.expand_as(z[:, :1])], 1))


@torch.no_grad()
def sample(net, c, diff=False, steps=4):
    z = torch.zeros_like(c[:, :3])
    if not diff:
        return net(c, z, z[:, :1] * 0 + 1) / 32
    for i in range(steps, 0, -1):
        t = i / steps
        r = net(c, z, z.new_full((len(z), 1, 1, 1), t))
        theta = t * math.pi / 2
        prev = (i - 1) / steps * math.pi / 2
        eps = (z - r * math.cos(theta)) / math.sin(theta)
        z = r * math.cos(prev) + eps * math.sin(prev)
    return z / 32


def load_head(path, device):
    net = Head()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(device).eval()


def restore_residual(x, z, a, b, net):
    c = features(x, z, a, b)
    d = sample(net, c, True, 4)
    rain = Y(x - z).relu()
    weight = rain / (rain + 0.012)
    d = weight * d / (1 + pool(d.square().mean(1, True), 5) / 0.0001)
    return (z + 0.25 * d).clamp(0, 1)
