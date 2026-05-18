"""
CLI Entry Point for the Mosaic Pipeline.

Usage:
    # Mosaic a single folder
    python -m src.main --input "subset_20/Positive/TB 1+/25001001B-204" --output output/

    # Mosaic all subfolders
    python -m src.main --input "subset_20/Positive/TB 1+" --output output/ --all
"""

import argparse
import sys
import time
from pathlib import Path

from .pipeline import StitchingPipeline
from .utils import save_image, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="🔬 Microscopy Mosaic Pipeline — RAW Grid Placement",
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Input folder (single tile folder or parent with --all)",
    )
    parser.add_argument(
        "--output", "-o", default="output",
        help="Output directory (default: output/)",
    )
    parser.add_argument(
        "--all", "-a", action="store_true",
        help="Process all subfolders in the input directory",
    )
    parser.add_argument(
        "--rows", type=int, default=None,
        help="Override grid rows (auto-detected if not specified)",
    )
    parser.add_argument(
        "--cols", type=int, default=None,
        help="Override grid columns (auto-detected if not specified)",
    )
    parser.add_argument(
        "--no-enhance", action="store_true",
        help="Skip CLAHE preprocessing (recommended for TB microscopy)",
    )
    parser.add_argument(
        "--overlap", type=float, default=0.0,
        help="Overlap ratio (default: 0.0 = no overlap)",
    )
    parser.add_argument(
        "--mode", choices=["grid"], default="grid",
        help="Mosaic mode (default: grid)",
    )
    parser.add_argument(
        "--quality", type=int, default=95,
        help="JPEG output quality (default: 95)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable verbose logging",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    import logging
    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)
    logger = logging.getLogger(__name__)

    input_path = Path(args.input)
    output_dir = Path(args.output)

    if not input_path.exists():
        logger.error(f"Input path does not exist: {input_path}")
        sys.exit(1)

    print()
    print("=" * 50)
    print("  Microscopy Mosaic Pipeline")
    print("  RAW Grid Placement (no processing)")
    print("=" * 50)
    print()

    t_start = time.time()

    pipeline = StitchingPipeline(
        overlap_ratio=args.overlap,
        mode=args.mode,
    )

    common_kwargs = dict(
        apply_enhancement=not args.no_enhance,
        apply_denoise=False,
        max_dim=None,
        n_rows=args.rows,
        n_cols=args.cols,
    )

    if args.all:
        output_paths = pipeline.stitch_all_folders(
            input_path, output_dir, **common_kwargs
        )
        print(f"\n[OK] Processed {len(output_paths)} mosaics -> {output_dir}/")
    else:
        result = pipeline.stitch_folder(input_path, **common_kwargs)
        out_path = output_dir / f"{input_path.name}_mosaic.jpg"
        output_dir.mkdir(parents=True, exist_ok=True)
        save_image(result, out_path, quality=args.quality)
        print(f"\n[OK] Mosaic saved -> {out_path}")

    elapsed = time.time() - t_start
    print(f"Total time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
