"""Convenience script for running inference from a source checkout."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from deepwatermap.inference import run_inference


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run DeepWaterMap inference and timestamp the output file.")
    parser.add_argument("image_path", help="Input 6-band GeoTIFF image")
    parser.add_argument(
        "--checkpoint_path",
        default=str(ROOT_DIR / "checkpoints" / "cp.135.ckpt"),
        help="Checkpoint prefix path",
    )
    parser.add_argument(
        "--output_dir",
        default=str(ROOT_DIR / "inference_results"),
        help="Directory where the PNG result will be written",
    )
    return parser


def main(argv: list[str] | None = None) -> Path:
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    output_path = output_dir / f"water_map_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    result = run_inference(args.checkpoint_path, args.image_path, output_path)
    print(f"Results saved to: {result}")
    return result


if __name__ == "__main__":
    main()
