"""
Batch Evaluation Script - Bab 4 Tugas Akhir
============================================
Run detection on all folders in dataset original/
Generate:
  - Tabel hasil deteksi per folder (CSV)
  - Mosaic per folder (gambar asli)
  - Annotated mosaic per folder (dengan bounding box deteksi)
  - Summary statistics

Usage:
  uv run python evaluate_all.py
  uv run python evaluate_all.py --conf 0.25 --output results_bab4
"""

import argparse
import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def load_model(model_path="models/best_afb_yolov8s_v3.pt"):
    """Load YOLO model"""
    from ultralytics import YOLO
    model = YOLO(model_path)
    print(f"Model loaded: {model_path}")
    return model


def get_all_sample_folders(base_dir="dataset original"):
    """Scan all sample folders with their ground truth class.
    Supports both nested (dataset original/Positive/TB 1+/sample/)
    and flat (dataset_tes/Positive/sample/) structures.
    """
    base = Path(base_dir)
    folders = []

    # Negative folders
    neg_dir = base / "Negative"
    if neg_dir.exists():
        for sample in sorted(neg_dir.iterdir()):
            if sample.is_dir():
                # Check if it has images directly
                has_images = any(
                    f.suffix.lower() in {'.jpg', '.jpeg', '.png'}
                    for f in sample.iterdir() if f.is_file()
                )
                if has_images:
                    folders.append({
                        "path": sample,
                        "sample_id": sample.name,
                        "ground_truth": "Negative",
                        "severity": "Negative"
                    })

    # Positive folders
    pos_dir = base / "Positive"
    if pos_dir.exists():
        for item in sorted(pos_dir.iterdir()):
            if item.is_dir():
                # Check if this folder has images directly (flat structure)
                has_images = any(
                    f.suffix.lower() in {'.jpg', '.jpeg', '.png'}
                    for f in item.iterdir() if f.is_file()
                )
                if has_images:
                    # Flat: Positive/sample_id/
                    folders.append({
                        "path": item,
                        "sample_id": item.name,
                        "ground_truth": "Positive",
                        "severity": "Positive"
                    })
                else:
                    # Nested: Positive/TB 1+/sample_id/
                    severity = item.name  # "TB 1+", "TB 2+", "TB 3+"
                    for sample in sorted(item.iterdir()):
                        if sample.is_dir():
                            folders.append({
                                "path": sample,
                                "sample_id": sample.name,
                                "ground_truth": "Positive",
                                "severity": severity
                            })

    return folders


def create_mosaic_from_folder(folder_path, max_tiles=None):
    """Create mosaic from tiles in a folder (returns BGR image)"""
    extensions = {'.jpg', '.jpeg', '.png'}
    image_files = sorted([
        f for f in Path(folder_path).iterdir()
        if f.suffix.lower() in extensions
    ])

    if max_tiles:
        image_files = image_files[:max_tiles]

    if not image_files:
        return None, 0

    # Load all images
    images = []
    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is not None:
            images.append(img)

    if not images:
        return None, 0

    n_tiles = len(images)
    tile_h, tile_w = images[0].shape[:2]

    # Determine grid
    grid_configs = [(4, 5), (5, 4), (3, 5), (5, 3), (4, 4), (3, 4), (4, 3),
                    (5, 6), (6, 5), (4, 6), (6, 4), (5, 5), (10, 10),
                    (10, 15), (15, 10), (12, 15), (15, 12), (10, 20), (20, 10),
                    (15, 20), (20, 15)]
    n_rows, n_cols = None, None
    for r, c in grid_configs:
        if r * c == n_tiles:
            n_rows, n_cols = r, c
            break

    if n_rows is None:
        n_cols = int(math.ceil(math.sqrt(n_tiles)))
        n_rows = int(math.ceil(n_tiles / n_cols))

    canvas_h = tile_h * n_rows
    canvas_w = tile_w * n_cols
    mosaic = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    for idx in range(min(n_tiles, n_rows * n_cols)):
        r = idx // n_cols
        c = idx % n_cols
        img = images[idx]
        if img.shape[:2] != (tile_h, tile_w):
            img = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        y_start = r * tile_h
        x_start = c * tile_w
        mosaic[y_start:y_start + tile_h, x_start:x_start + tile_w] = img

    return mosaic, n_tiles


def detect_folder(model, folder_path, conf_threshold=0.25, max_tiles=None):
    """Run detection on all tiles in a folder, return results + annotated tiles + crops"""
    extensions = {'.jpg', '.jpeg', '.png'}
    image_files = sorted([
        f for f in Path(folder_path).iterdir()
        if f.suffix.lower() in extensions
    ])

    if max_tiles:
        image_files = image_files[:max_tiles]

    total_afb = 0
    tiles_with_afb = 0
    tiles_without_afb = 0
    annotated_tiles = []
    detections_per_tile = []
    all_crops = []

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # Detect (max_det raised so dense tiles >300 bacteria are not truncated)
        results = model.predict(img, conf=conf_threshold, max_det=3000, verbose=False)
        n_det = len(results[0].boxes)
        total_afb += n_det
        detections_per_tile.append(n_det)

        if n_det > 0:
            tiles_with_afb += 1
            # Crop detections
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                crop = img[y1:y2, x1:x2]
                if crop.size > 0:
                    all_crops.append(crop)
        else:
            tiles_without_afb += 1

        # Annotated tile (BGR) with RED bounding boxes
        annotated = img.copy()
        # Scale line thickness & font based on image size (microscopy tiles are large)
        h, w = annotated.shape[:2]
        scale = max(h, w) / 1000.0
        thickness = max(2, int(round(2 * scale)))
        font_scale = max(0.6, 0.7 * scale)
        font_thickness = max(1, int(round(1.5 * scale)))
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = box.conf[0].cpu().numpy()
            # Draw RED bounding box (BGR format: 0, 0, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), thickness)
            # Add confidence label
            label = f"AFB {conf:.2f}"
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
            ly = max(y1, label_h + baseline + 2)
            cv2.rectangle(annotated, (x1, ly - label_h - baseline - 2),
                          (x1 + label_w, ly), (0, 0, 255), -1)
            cv2.putText(annotated, label, (x1, ly - baseline),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness)
        annotated_tiles.append(annotated)

    total_tiles = tiles_with_afb + tiles_without_afb

    return {
        "total_tiles": total_tiles,
        "total_afb": total_afb,
        "tiles_with_afb": tiles_with_afb,
        "tiles_without_afb": tiles_without_afb,
        "annotated_tiles": annotated_tiles,
        "detections_per_tile": detections_per_tile,
        "crops": all_crops,
    }


def create_annotated_mosaic(annotated_tiles):
    """Create mosaic from annotated tiles (with bounding boxes)"""
    if not annotated_tiles:
        return None

    n_tiles = len(annotated_tiles)
    tile_h, tile_w = annotated_tiles[0].shape[:2]

    grid_configs = [(4, 5), (5, 4), (3, 5), (5, 3), (4, 4), (3, 4), (4, 3),
                    (5, 6), (6, 5), (4, 6), (6, 4), (5, 5), (10, 10),
                    (10, 15), (15, 10), (12, 15), (15, 12), (10, 20), (20, 10),
                    (15, 20), (20, 15)]
    n_rows, n_cols = None, None
    for r, c in grid_configs:
        if r * c == n_tiles:
            n_rows, n_cols = r, c
            break

    if n_rows is None:
        n_cols = int(math.ceil(math.sqrt(n_tiles)))
        n_rows = int(math.ceil(n_tiles / n_cols))

    canvas_h = tile_h * n_rows
    canvas_w = tile_w * n_cols
    mosaic = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    for idx in range(min(n_tiles, n_rows * n_cols)):
        r = idx // n_cols
        c = idx % n_cols
        img = annotated_tiles[idx]
        if img.shape[:2] != (tile_h, tile_w):
            img = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        y_start = r * tile_h
        x_start = c * tile_w
        mosaic[y_start:y_start + tile_h, x_start:x_start + tile_w] = img

    return mosaic


def main():
    parser = argparse.ArgumentParser(description="Batch evaluation for Bab 4")
    parser.add_argument("--dataset", default="dataset original", help="Dataset directory")
    parser.add_argument("--model", default="models/best_afb_yolov8s_v3.pt", help="Model path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--output", default="results_bab4", help="Output directory")
    parser.add_argument("--max-tiles", type=int, default=None,
                        help="Max tiles per folder (e.g. 20 for subset_20)")
    parser.add_argument("--limit-pos", type=int, default=None,
                        help="Limit number of positive folders to evaluate")
    parser.add_argument("--limit-neg", type=int, default=None,
                        help="Limit number of negative folders to evaluate")
    parser.add_argument("--save-mosaic", action="store_true", default=True,
                        help="Save mosaic images")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Create separated output folders
    for cls in ["Negative", "Positive"]:
        (output_dir / "mosaic" / cls).mkdir(parents=True, exist_ok=True)
        (output_dir / "mosaic_detected" / cls).mkdir(parents=True, exist_ok=True)
        (output_dir / "crops" / cls).mkdir(parents=True, exist_ok=True)

    # Load model
    model = load_model(args.model)

    # Get all folders
    folders = get_all_sample_folders(args.dataset)

    # Apply limits if specified
    if args.limit_pos is not None or args.limit_neg is not None:
        neg_folders = [f for f in folders if f["ground_truth"] == "Negative"]
        pos_folders = [f for f in folders if f["ground_truth"] == "Positive"]

        if args.limit_neg is not None:
            neg_folders = neg_folders[:args.limit_neg]
        if args.limit_pos is not None:
            pos_folders = pos_folders[:args.limit_pos]

        folders = neg_folders + pos_folders

    print(f"\nFound {len(folders)} sample folders")
    print(f"Output: {output_dir}/")
    print(f"Confidence: {args.conf}")
    if args.max_tiles:
        print(f"Max tiles per folder: {args.max_tiles}")
    print("=" * 70)

    # Results table
    results_table = []
    total_time = 0

    for folder_info in tqdm(folders, desc="Processing folders"):
        sample_id = folder_info["sample_id"]
        ground_truth = folder_info["ground_truth"]
        severity = folder_info["severity"]
        folder_path = folder_info["path"]

        t_start = time.time()

        # Run detection
        det_results = detect_folder(model, folder_path, args.conf, args.max_tiles)
        total_tiles = det_results["total_tiles"]
        total_afb = det_results["total_afb"]
        tiles_with_afb = det_results["tiles_with_afb"]

        # Determine prediction
        prediction = "Positive" if total_afb > 0 else "Negative"
        correct = (prediction == ground_truth)

        elapsed = time.time() - t_start
        total_time += elapsed

        # Save mosaic images
        if args.save_mosaic:
            cls_folder = ground_truth  # "Negative" or "Positive"

            # Original mosaic
            mosaic, _ = create_mosaic_from_folder(folder_path, max_tiles=args.max_tiles)
            if mosaic is not None:
                mosaic_path = output_dir / "mosaic" / cls_folder / f"{sample_id}_mosaic.jpg"
                cv2.imwrite(str(mosaic_path), mosaic, [cv2.IMWRITE_JPEG_QUALITY, 90])

            # Annotated mosaic (with detection boxes)
            annotated_mosaic = create_annotated_mosaic(det_results["annotated_tiles"])
            if annotated_mosaic is not None:
                det_path = output_dir / "mosaic_detected" / cls_folder / f"{sample_id}_detected.jpg"
                cv2.imwrite(str(det_path), annotated_mosaic, [cv2.IMWRITE_JPEG_QUALITY, 90])

            # Save crops per folder
            crops = det_results["crops"]
            if crops:
                crop_folder = output_dir / "crops" / cls_folder / sample_id
                crop_folder.mkdir(parents=True, exist_ok=True)
                for i, crop in enumerate(crops):
                    crop_path = crop_folder / f"afb_{i+1:03d}.jpg"
                    cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # Add to table
        results_table.append({
            "Sample ID": sample_id,
            "Ground Truth": ground_truth,
            "Severity": severity,
            "Total Tiles": total_tiles,
            "AFB Detected": total_afb,
            "Tiles with AFB": tiles_with_afb,
            "Prediction": prediction,
            "Correct": "✓" if correct else "✗",
            "Time (s)": f"{elapsed:.1f}",
        })

        # Print progress
        status = "✓" if correct else "✗"
        print(f"  {status} {sample_id:<25} | {severity:<10} | "
              f"Tiles: {total_tiles:>3} | AFB: {total_afb:>4} | "
              f"Pred: {prediction:<8} | {elapsed:.1f}s")

    # Save CSV
    csv_path = output_dir / "results_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results_table[0].keys())
        writer.writeheader()
        writer.writerows(results_table)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    total_samples = len(results_table)
    correct_count = sum(1 for r in results_table if r["Correct"] == "✓")
    accuracy = correct_count / total_samples * 100 if total_samples > 0 else 0

    # Per-class metrics
    tp = sum(1 for r in results_table if r["Ground Truth"] == "Positive" and r["Prediction"] == "Positive")
    tn = sum(1 for r in results_table if r["Ground Truth"] == "Negative" and r["Prediction"] == "Negative")
    fp = sum(1 for r in results_table if r["Ground Truth"] == "Negative" and r["Prediction"] == "Positive")
    fn = sum(1 for r in results_table if r["Ground Truth"] == "Positive" and r["Prediction"] == "Negative")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\n  Total samples:  {total_samples}")
    print(f"  Correct:        {correct_count}/{total_samples}")
    print(f"  Accuracy:       {accuracy:.1f}%")
    print(f"\n  True Positive:  {tp}")
    print(f"  True Negative:  {tn}")
    print(f"  False Positive: {fp}")
    print(f"  False Negative: {fn}")
    print(f"\n  Precision:      {precision:.4f}")
    print(f"  Recall:         {recall:.4f}")
    print(f"  F1-Score:       {f1:.4f}")
    print(f"\n  Total time:     {total_time:.1f}s")
    print(f"  Avg per folder: {total_time/total_samples:.1f}s")

    # Save summary
    summary_path = output_dir / "summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("EVALUATION SUMMARY - BAB 4\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Confidence: {args.conf}\n")
        f.write(f"Dataset: {args.dataset}\n\n")
        f.write(f"Total samples:  {total_samples}\n")
        f.write(f"Accuracy:       {accuracy:.1f}%\n\n")
        f.write(f"Confusion Matrix:\n")
        f.write(f"  TP: {tp}  FP: {fp}\n")
        f.write(f"  FN: {fn}  TN: {tn}\n\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall:    {recall:.4f}\n")
        f.write(f"F1-Score:  {f1:.4f}\n\n")
        f.write(f"Total time: {total_time:.1f}s\n")

    # Generate confusion matrix image
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')

    fig, ax = plt.subplots(figsize=(6, 5))
    cm = np.array([[tp, fn], [fp, tn]])
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)

    classes = ['Positive', 'Negative']
    ax.set(xticks=[0, 1], yticks=[0, 1],
           xticklabels=classes, yticklabels=classes,
           xlabel='Predicted', ylabel='Actual',
           title='Confusion Matrix')

    # Add text annotations
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=20, fontweight='bold')

    # Add labels in smaller text
    labels = [['TP', 'FN'], ['FP', 'TN']]
    for i in range(2):
        for j in range(2):
            ax.text(j, i + 0.25, labels[i][j],
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "gray",
                    fontsize=10)

    plt.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    plt.savefig(str(cm_path), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    - confusion_matrix.png")

    print(f"\n  Results saved to: {output_dir}/")
    print(f"    - results_table.csv")
    print(f"    - summary.txt")
    print(f"    - confusion_matrix.png")
    print(f"    - mosaic/ (original mosaics)")
    print(f"    - mosaic_detected/ (annotated mosaics)")


if __name__ == "__main__":
    main()
