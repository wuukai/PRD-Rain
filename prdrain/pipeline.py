from pathlib import Path
import torch
import numpy as np
from PIL import Image
import torch.nn.functional as F
from .fusion import Fusion, multi, eight
from .restormer import Restormer
from .background import directional
from .diffusion import load_head, restore_residual


def load_models():
    base = Path(__file__).resolve().parent.parent / "weights"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = Restormer()
    m.load_state_dict(
        torch.load(base / "backbone.pt", map_location="cpu", weights_only=True)
    )
    f = Fusion()
    f.load_state_dict(
        torch.load(base / "fusion.pt", map_location="cpu", weights_only=True)[0]
    )
    m.to(device).eval()
    f.to(device).eval()
    return m, f, load_head(base / "diffusion.pt", device), device


@torch.no_grad()
def evaluate(path, models):
    m, f, net, device = models
    with Image.open(path) as im:
        x = (
            torch.tensor(np.array(im.convert("RGB")), device=device).permute(2, 0, 1)[
                None
            ]
            / 255
        )
    h, w = x.shape[-2:]
    if min(h, w) < 32:
        raise ValueError("Minimum side is 32 pixels")
    x = F.pad(x, (0, -w % 8, 0, -h % 8), "reflect")
    a, b = multi(m, f, x).half().float()
    rain = ((x - b).square().mean().sqrt() - 0.07) / 0.07

    def estimate(k):
        return eight(m, (b + k * (x - b)).clamp(0, 1)).half().float()

    weak = estimate(0.80) if rain > 0 else a
    strong = estimate(1.12) if rain < 1 else a
    low = (eight(m, x * 0.94) / 0.94).half().float()
    extra = estimate(2.0) if rain < 1 else None

    # Compute both arms on identical background predictions.
    z = directional(x, a, b, weak, strong, low, extra)
    preds = restore_residual(x, z, a, b, net)
    return torch.cat([x, z, preds])[:, :, :h, :w]
