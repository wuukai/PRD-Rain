from pathlib import Path
import torch
import numpy as np
from PIL import Image
import argparse, csv
import torch.nn.functional as F
from prdrain.pipeline import load_models, evaluate


def read(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def metrics(a, b):
    def y(x):
        return (
            (x.clamp(0, 1) * 255).round()
            / 255
            * x.new_tensor([65.481, 128.553, 24.966])[None, :, None, None]
        ).sum(1, True) / 255 + 16 / 255

    u, v = y(a), y(b)
    filt = torch.arange(-5, 6, device=a.device).float()
    k = (-filt.square() / 4.5).softmax(0)
    avg = lambda z: F.conv2d(z, (k[:, None] * k)[None, None])
    m, n = avg(u), avg(v)
    ss = ((2 * m * n + 0.0001) * (2 * (avg(u * v) - m * n) + 0.0009)) / (
        (m * m + n * n + 0.0001) * (avg(u * u + v * v) - m * m - n * n + 0.0009)
    )
    return torch.stack(
        [
            -10 * (u - v).square().mean((1, 2, 3)).clamp_min(1e-12).log10(),
            ss.mean((1, 2, 3)),
        ],
        1,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate rainy input, background and PRD-Rain"
    )
    parser.add_argument(
        "root", type=Path, help="test folder containing Rain100L and Rain100H"
    )
    parser.add_argument("--output", type=Path, default=Path("rerun.csv"))
    args = parser.parse_args()
    models = load_models()
    with args.output.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "set",
                "id",
                "input_psnr",
                "input_ssim",
                "background_psnr",
                "background_ssim",
                "prd_rain_psnr",
                "prd_rain_ssim",
            ]
        )
        for ds in ("Rain100L", "Rain100H"):
            scores = []
            for i in range(1, 101):
                pred = evaluate(args.root / ds / "input" / f"{i}.png", models)
                gt = (
                    torch.from_numpy(
                        read(args.root / ds / "target" / f"{i}.png").copy()
                    )
                    .permute(2, 0, 1)[None]
                    .to(pred.device)
                    / 255
                )
                val = metrics(pred, gt.expand_as(pred)).cpu().numpy().flatten()
                scores.append(val)
                writer.writerow([ds, i, *val])
                file.flush()
            print(ds, np.mean(scores, axis=0))


if __name__ == "__main__":
    main()
