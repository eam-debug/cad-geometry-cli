from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from inference.pipeline import run_inference
from inference.formatter import format_output


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cad-analyze",
        description="Analyze 3D CAD geometry using CNN-based classification.",
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        type=Path,
        help="Path to the input CAD file (.stl, .obj, or .step).",
    )
    parser.add_argument(
        "--model", "-m",
        default="mvcnn",
        help="Model name ('mvcnn', 'yolo') or path to a custom .pt file. Default: mvcnn.",
    )
    parser.add_argument(
        "--weights", "-w",
        default=None,
        help="Path or URL to pretrained weights (.pt/.pth). Optional.",
    )
    parser.add_argument(
        "--output-format", "-f",
        choices=["text", "json"],
        default="text",
        help="Output format. Default: text.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Inference device. Default: cpu.",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=10,
        help="Number of output classes. Default: 10.",
    )
    parser.add_argument(
        "--views",
        type=int,
        default=12,
        help="Number of views to render (MVCNN). Default: 12.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Rendered image size in pixels. Default: 224.",
    )
    parser.add_argument(
        "--save-renders",
        default=None,
        metavar="DIR",
        type=Path,
        help="Directory to save rendered view images. Optional.",
    )
    log_group = parser.add_mutually_exclusive_group()
    log_group.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show all class confidence scores in output.",
    )
    log_group.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress all log output.",
    )
    return parser


def _configure_logging(verbose: bool, quiet: bool) -> None:
    if quiet:
        logging.disable(logging.CRITICAL)
        return
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Argument list (defaults to sys.argv if None).

    Returns:
        Exit code (0 = success, 1 = error).
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose, args.quiet)

    try:
        result = run_inference(
            input_path=args.input,
            model_name=args.model,
            weights_path=args.weights,
            device=args.device,
            n_views=args.views,
            image_size=args.image_size,
            num_classes=args.num_classes,
            save_renders_dir=args.save_renders,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_output(result, mode=args.output_format, verbose=args.verbose))
    return 0


if __name__ == "__main__":
    sys.exit(main())
