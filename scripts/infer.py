import argparse
from pathlib import Path
from PIL import Image
from prdrain.pipeline import evaluate, load_models


def main():
    parser = argparse.ArgumentParser(description="Remove streaks from a single image.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--background-only",
        action="store_true",
        help="Save the prediction before diffusion.",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    images = evaluate(args.input, load_models())
    result = images[1 if args.background_only else 2]
    pixels = (result.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(args.output, format="PNG")


if __name__ == "__main__":
    main()
