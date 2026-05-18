"""
Pipeline module: Mosaic orchestrator.
Creates mosaic from microscopy tiles using RAW grid placement.

Tiles are placed side-by-side without any processing to preserve
diagnostic color information (red/pink AFB bacteria in ZN staining).
"""

import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm

from .postprocessing import postprocess
from .preprocessing import load_tile_set
from .utils import save_image, setup_logging

logger = logging.getLogger(__name__)


class StitchingPipeline:
    """
    Mosaic Pipeline for microscopy tile images.

    Pipeline:
        1. Load tiles (sorted by filename)
        2. Auto-detect grid layout (e.g. 4x5 = 20 tiles)
        3. Place tiles in grid (RAW - no processing)
        4. Output mosaic image
    """

    def __init__(
        self,
        use_deep_learning: bool = False,
        blend_mode: str = "multiband",
        overlap_ratio: float = 0.0,
        mode: str = "grid",
        device: Optional[str] = None,
        transform_type: str = "auto",
    ):
        self.overlap_ratio = overlap_ratio
        self.mode = mode
        logger.info(
            f"Pipeline initialized: mode=grid (RAW placement), overlap={overlap_ratio:.0%}"
        )

    def stitch_folder(
        self,
        folder: Path,
        apply_enhancement: bool = False,
        apply_denoise: bool = False,
        max_dim: Optional[int] = None,
        n_rows: Optional[int] = None,
        n_cols: Optional[int] = None,
        export_tiles_dir: Optional[Path] = None,
        return_metadata: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict]:
        """
        Create mosaic from all tile images in a folder.
        RAW grid placement - no processing, preserves all pixel values.

        Returns:
            Mosaic image (BGR, uint8)
        """
        folder = Path(folder)
        t_start = time.time()
        logger.info(f"=== Starting mosaic: {folder.name} ===")

        # Step 1: Load tiles
        logger.info("Step 1/3: Loading tiles...")
        images, files, (auto_rows, auto_cols) = load_tile_set(
            folder,
            apply_enhancement=apply_enhancement,
            apply_denoise=apply_denoise,
            max_dim=max_dim,
        )

        rows = n_rows or auto_rows
        cols = n_cols or auto_cols
        n_tiles = len(images)

        if rows * cols != n_tiles:
            logger.warning(
                f"Grid {rows}x{cols}={rows * cols} != {n_tiles} tiles. Adjusting..."
            )
            rows, cols = auto_rows, auto_cols

        logger.info(f"Grid: {rows}x{cols} = {n_tiles} tiles")
        tile_h, tile_w = images[0].shape[:2]

        # Step 2: RAW direct placement
        logger.info("Step 2/3: RAW grid placement (no processing)...")
        canvas_h = tile_h * rows
        canvas_w = tile_w * cols
        result = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

        for idx in tqdm(range(n_tiles), desc="Placing tiles"):
            r = idx // cols
            c = idx % cols
            img = images[idx]
            if img.shape[:2] != (tile_h, tile_w):
                img = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            y_start = r * tile_h
            x_start = c * tile_w
            result[y_start:y_start + tile_h, x_start:x_start + tile_w] = img

        # Step 3: Post-process (crop only)
        logger.info("Step 3/3: Post-processing...")
        result = postprocess(
            result,
            crop=True,
            enhance=False,
            enhance_color=False,
            sharpen_output=False,
        )

        elapsed = time.time() - t_start
        logger.info(
            f"=== Mosaic complete: {result.shape[1]}x{result.shape[0]} "
            f"({elapsed:.1f}s) ==="
        )

        if return_metadata:
            metadata = {
                "files": files,
                "tile_shape": (tile_h, tile_w),
                "canvas_size": (canvas_w, canvas_h),
                "grid": (rows, cols),
                "method": "raw_grid_placement",
            }
            return result, metadata

        return result

    def stitch_all_folders(
        self,
        base_dir: Path,
        output_dir: Path,
        **kwargs,
    ) -> list[Path]:
        """Stitch all subfolders in a directory."""
        base_dir = Path(base_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        subfolders = sorted([
            d for d in base_dir.iterdir()
            if d.is_dir() and not d.name.startswith('.')
        ])

        if not subfolders:
            raise FileNotFoundError(f"No subfolders found in {base_dir}")

        logger.info(f"Found {len(subfolders)} folders to process")
        output_paths = []

        for folder in subfolders:
            try:
                result = self.stitch_folder(folder, **kwargs)
                out_path = output_dir / f"{folder.name}_mosaic.jpg"
                save_image(result, out_path, quality=95)
                output_paths.append(out_path)
            except Exception as e:
                logger.error(f"Failed: {folder.name}: {e}")

        return output_paths
