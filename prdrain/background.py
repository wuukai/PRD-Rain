"""Opacity projection, spectral shrinkage and directional rain correction."""

import torch
import torch.nn.functional as F


def pool(x, k):
    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


def Y(x):
    return (x * x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, True)


def rms(x):
    return x.square().mean((1, 2, 3), keepdim=True).sqrt()


def guided_curvature(delta, r):
    # Guided diffusion for a single time step along the locally smoothest direction.
    v = Y(r)
    dirs = [(1, 0), (0, 1), (1, 1), (1, -1)]

    def shifted(z, i, j):
        h, w = z.shape[-2:]
        return F.pad(z, (1, 1, 1, 1), "reflect")[
            :, :, 1 + i : h + 1 + i, 1 + j : w + 1 + j
        ]

    energy = []
    curvature = []
    for i, j in dirs:
        g = (shifted(v, i, j) - v).square() + (shifted(v, -i, -j) - v).square()
        energy.append(pool(g, 7) / (i * i + j * j))
        curvature.append(0.5 * (shifted(delta, i, j) + shifted(delta, -i, -j)) - delta)
    e = torch.cat(energy, 1)
    weights = (-3 * e / (e.mean(1, True) + 1e-5)).softmax(1)
    return (torch.stack(curvature, 1) * weights[:, :, None]).sum(1)


def parts(x, a, b, w, s):
    rain = x - b
    t = rms(rain)
    p = ((t - 0.07) / 0.07).clamp(0, 1)
    d = p * (w - a) + (1 - p) * (s - a)
    scale = 0.006 + 0.08 * t
    global_w = 1 / (1 + (rms(d) / scale) ** 4)
    local_w = 1 / (1 + pool(d.square().mean(1, True), 9) / (2 * scale).square())
    v = d * global_w * local_w
    direction = guided_curvature(v, rain)
    # Separate slowly varying shifts from repeatable detail.
    lo = pool(v, 15)
    high = v - lo
    # Scale by relative disagreement; protect strong edges and outliers.
    med = pool(d.abs().mean(1, True), 5) / (scale + 1e-6)
    bounded = v / (1 + med.square())
    # Approximate airlight opacity, with lower influence in saturated regions.
    alpha = (
        (rain * (1 - b)).sum(1, True) / ((1 - b).square().sum(1, True) + 0.02)
    ).clamp(0, 0.8)
    inv = (x - alpha) / (1 - alpha) - b
    chroma = (inv - Y(inv)).abs().mean(1, True)
    phys = Y(inv).clamp(-0.02, 0.02) / (1 + (chroma / 0.02).square())
    return b, p, v, direction, high, lo, bounded, phys


def run_stage(parts, params):
    b, p, v, dr, hi, lo, bd, phys = parts
    direction = params[0]
    out = b + 0.7 * (v + direction * dr)
    if len(params) > 1:
        h, l, m = params[1]
        out = b + h * hi + l * lo + 0.7 * direction * dr + m * (bd - v)
    if len(params) > 2:
        g, c = params[2]
        out = out + g * Y(lo) + c * phys
    return out


def routes(x, a, b, w, s):
    q = parts(x, a, b, w, s)
    b, p, v, dr, hi, lo, bd, phys = q
    prior = run_stage(q, [-0.4, (1.4, 1.4, 0), (0.5, 0.1)])
    initial = b + 0.7 * v
    # Bounded luminance correction with complementary opacity and chroma controls
    rain = x - b
    gain = 1 - (Y(rain).abs() / 0.25).clamp(0, 1)
    clean = 1 - (pool(Y(v).abs(), 5) / 0.02).clamp(0, 1)
    extra = phys * gain * clean
    light = prior + 0.7 * extra
    return p, light * (1 - p) + initial * p, v


def project(x, a, b, w, s):
    p, initial, v = routes(x, a, b, w, s)
    factor = (1 - (Y(x - b).abs() / 0.25).clamp(0, 1)) * (
        1 - (pool(Y(v).abs(), 5) / 0.02).clamp(0, 1)
    )

    def projection(air, ridge):
        ray = air - b
        alpha = (
            ((x - b) * ray).sum(1, True) / (ray.square().sum(1, True) + ridge)
        ).clamp(0, 0.8)
        err = (x - alpha * air) / (1 - alpha) - b
        color = (err - Y(err)).abs().mean(1, True)
        return Y(err).clamp(-0.02, 0.02) / (1 + (color / 0.02).square())

    return initial + (1 - p) * (0.1 + 0.7 * factor) * (
        projection(1.0, 0.002) - projection(1, 0.02)
    ), p


def background(x, a, b, w, s, l, extra):
    z, p = project(x, a, b, w, s)

    def fix(t):
        r = x - t
        return torch.minimum(
            x,
            t
            + (1 - p)
            * r
            * torch.exp(-r.square().mean(1, True) / (2 * (1.5 / 255) ** 2)),
        )

    ref = fix(z)
    e = l - a
    heavy = torch.minimum(
        x, ref + 0.25 * p * e / (1 + pool(e.square().mean(1, True), 9) / 0.0004)
    )
    d = (a if extra is None else extra) - a
    agree = 1 / (1 + pool(d.square().mean(1, True), 7) / 0.0004)
    return (heavy + fix(z + (1 - p) * 0.4 * agree * d) - ref).clamp(0, 1)


def refine(x, a, b, w, s, l, extra):
    base = background(x, a, b, w, s, l, extra)
    p = ((rms(x - b) - 0.07) / 0.07).clamp(0, 1)
    r = Y(x - base).relu()
    # matched Wiener shrinkage on the estimated rain layer
    h, k = r.shape[-2:]
    f = torch.fft.rfft2(r, norm="ortho")
    power = pool(f.abs().square(), 5)
    diff = Y(a - b)
    noise = pool(torch.fft.rfft2(diff, norm="ortho").abs().square(), 5)
    est = torch.fft.irfft2(
        f * power / (power + noise * 30 + 1e-10), s=(h, k), norm="ortho"
    )
    return (base + 0.7 * (1 - p) * (r - est.relu())).clamp(0, 1)


def directional(x, a, b, w, s, l, extra):
    base = refine(x, a, b, w, s, l, extra)
    p = ((rms(x - b) - 0.07) / 0.07).clamp(0, 1)
    if extra is None:
        return base
    r = Y(x - base).relu()
    h, k = r.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, h, device=x.device),
        torch.linspace(-1, 1, k, device=x.device),
        indexing="ij",
    )
    grid = torch.stack([xx, yy], -1)

    def shift(img, dx, dy):
        return F.grid_sample(
            img.expand(len(dx), -1, -1, -1),
            grid + torch.stack([2 * dx / (k - 1), 2 * dy / (h - 1)], 1)[:, None, None],
            padding_mode="reflection",
            align_corners=True,
        )

    slopes = torch.linspace(-1, 1, 81, device=x.device)
    hp = r - pool(r, 7)
    score = sum(
        (shift(hp, slopes * t, torch.full_like(slopes, t)) * hp).mean((1, 2, 3))
        for t in [3, 6, 9]
    )
    slope = slopes[score.argmax()]
    t = x.new_tensor([1.0, 2.0, -1.0, -2.0])
    correction = shift(r, t * slope, t).mean(0, keepdim=True) - r
    d = correction / (1 + (correction / 0.025).square())
    return torch.minimum(x, base - (1 - p) * 0.4 * d).clamp(0, 1)
