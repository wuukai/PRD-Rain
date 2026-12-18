"""Recompute the stage means and paired intervals without downloading weights."""

from pathlib import Path
import numpy as np


def main():
    table = np.genfromtxt(
        Path(__file__).resolve().parents[1] / "results/per_image.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf8",
    )
    for ds in ["Rain100L", "Rain100H"]:
        group = table[table["dataset"] == ds]
        assert sorted(group["image"]) == list(range(1, 101))
        print(ds, "PSNR / SSIM")
        for key in ("rainy", "fusion", "spectral", "background", "prd_rain"):
            print(
                f"{key:12} {group[key + '_psnr'].mean():.4f} / {group[key + '_ssim'].mean():.6f}"
            )
        delta = group["prd_rain_psnr"] - group["background_psnr"]
        interval = np.percentile(
            np.random.default_rng(56).choice(delta, (10000, 100)).mean(1), [2.5, 97.5]
        )
        print(
            "Gain, wins, paired 95% interval:",
            delta.mean(),
            (delta > 0).sum(),
            interval,
        )


if __name__ == "__main__":
    main()
