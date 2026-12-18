import torch
from torch import nn
import torch.nn.functional as F


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, c, 3, padding=1)
        )

    def forward(self, x):
        return x + self.f(x) * 0.2


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.feat = nn.Sequential(
            nn.Conv2d(15, 32, 3, padding=1), nn.GELU(), Res(32), Res(32), Res(32)
        )
        self.head = nn.Conv2d(32, 6, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        raw, a, b, c, spread = x.chunk(5, 1)
        f = torch.cat([a, raw - a, (b - a) * 16, (c - a) * 16, spread * 16], 1)
        w, d = self.head(self.feat(f)).chunk(2, 1)
        out = (torch.stack([a, b, c], 1) * w.softmax(1).unsqueeze(2)).sum(1)
        return out, out + 0.04 * d.tanh()


@torch.no_grad()
def views(m, x):
    h, w = x.shape[-2:]

    def infer(z, k):
        z = (
            F.pad(z, (k, (-w - k) % 8 + 8, k, (-h - k) % 8 + 8), "reflect")
            if k
            else F.pad(z, (0, -w % 8, 0, -h % 8), "reflect")
        )
        return m(z)[:, :, k : k + h, k : k + w].clamp(0, 1)

    a = infer(x, 0)
    b = infer(x.flip(-1), 0).flip(-1)
    c = infer(x, 4)
    d = infer(x.flip(-1), 4).flip(-1)
    return torch.cat([x, (a + b) / 2, (c + d) / 2, (a + c) / 2, (a - b).abs()], 1)


@torch.no_grad()
def multi(model, net, x):
    preds = []
    for t in [False, True]:
        for v in [False, True]:
            z = x.transpose(-2, -1) if t else x
            if v:
                z = z.flip(-2)
            inp = views(model, z)
            a = torch.stack([inp[:, 3:6], net(inp)[1]])
            if v:
                a = a.flip(-2)
            if t:
                a = a.transpose(-2, -1)
            preds.append(a)
    return torch.stack(preds).mean(0)


@torch.no_grad()
def eight(model, x):
    out = []
    for j in range(8):
        axes = [i for i, b in [(-1, 1), (-2, 2)] if j & b]
        z = x.flip(axes)
        if j & 4:
            z = z.transpose(-2, -1)
        v = model(z).clamp(0, 1)
        if j & 4:
            v = v.transpose(-2, -1)
        out.append(v.flip(axes))
    return torch.stack(out).mean(0)
