"""
Test 100 tiles per sample (permintaan dosen: naik dari 20 ke 100 FoV).
2 sampel: 1 Negatif + 1 Positif, masing-masing 1 pasien utuh dari dataset original/ori.

Struktur output disamakan dengan tes_output_v11:
  testing_100/
    mosaic/<Label>/<id>_mosaic.jpg          (mosaic asli)
    mosaic_detected/<Label>/<id>_detected.jpg (mosaic + bbox merah)
    crops/<Label>/<id>/afb_NNN.jpg          (crop tiap bakteri)
    results_table.csv
    summary.txt

- Deteksi full-res per tile (akurat), model v3, conf 0.25, max_det 3000, imgsz 640.
- Mosaic disusun dari tile yang diperkecil (768 px) agar memori aman (grid 10x10).
"""

import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np

MODEL = "models/best_afb_yolov8s_v3.pt"
CONF = 0.25
MAX_DET = 3000
N_TILES = 100
TILE_DISPLAY_W = 1024  # lebar tile saat disusun ke mosaic (px)
OUT_DIR = Path("testing_100_1024")

SAMPLES = [
    {
        "id": "25014002A-360",
        "label": "Negative",
        "path": Path("dataset original/ori/Negative/25014002A-360"),
    },
    {
        "id": "25008101B-295",
        "label": "Positive",
        "path": Path("dataset original/ori/Positive/TB 2+/25008101B-295"),
    },
]


def load_model():
    from ultralytics import YOLO
    m = YOLO(MODEL)
    print(f"Model loaded: {MODEL}")
    return m


def draw_red_boxes(img, boxes):
    annotated = img.copy()
    h, w = annotated.shape[:2]
    scale = max(h, w) / 1000.0
    thickness = max(2, int(round(2 * scale)))
    font_scale = max(0.6, 0.7 * scale)
    font_thickness = max(1, int(round(1.5 * scale)))
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        conf = box.conf[0].cpu().numpy()
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), thickness)
        label = f"AFB {conf:.2f}"
        (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                             font_scale, font_thickness)
        ly = max(y1, lh + baseline + 2)
        cv2.rectangle(annotated, (x1, ly - lh - baseline - 2), (x1 + lw, ly),
                      (0, 0, 255), -1)
        cv2.putText(annotated, label, (x1, ly - baseline),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness)
    return annotated


def small(img, target_w=TILE_DISPLAY_W):
    h, w = img.shape[:2]
    sh = max(1, int(round(h * target_w / w)))
    return cv2.resize(img, (target_w, sh), interpolation=cv2.INTER_AREA)


def build_mosaic(tiles_small):
    n = len(tiles_small)
    th, tw = tiles_small[0].shape[:2]
    n_cols = int(math.ceil(math.sqrt(n)))
    n_rows = int(math.ceil(n / n_cols))
    mosaic = np.zeros((th * n_rows, tw * n_cols, 3), dtype=np.uint8)
    for idx, img in enumerate(tiles_small):
        r, c = idx // n_cols, idx % n_cols
        if img.shape[:2] != (th, tw):
            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        mosaic[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = img
    return mosaic, (n_rows, n_cols)


def process_sample(model, sample):
    sid = sample["id"]
    label = sample["label"]
    folder = sample["path"]

    # Folder output ala v11
    (OUT_DIR / "mosaic" / label).mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "mosaic_detected" / label).mkdir(parents=True, exist_ok=True)
    crop_dir = OUT_DIR / "crops" / label / sid
    crop_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png"}
    files = sorted([f for f in folder.iterdir() if f.suffix.lower() in exts])[:N_TILES]
    print(f"\n[{label}] {sid}: {len(files)} tile diproses (dari {folder})")

    clean_small = []
    annot_small = []
    total_afb = 0
    tiles_with = 0
    per_tile = []
    crop_idx = 0
    t0 = time.time()

    for fp in files:
        img = cv2.imread(str(fp))
        if img is None:
            continue
        res = model.predict(img, conf=CONF, max_det=MAX_DET, verbose=False)[0]
        n = len(res.boxes)
        total_afb += n
        per_tile.append(n)
        if n > 0:
            tiles_with += 1
            # simpan crop tiap bakteri
            for box in res.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                crop = img[y1:y2, x1:x2]
                if crop.size > 0:
                    crop_idx += 1
                    cv2.imwrite(str(crop_dir / f"afb_{crop_idx:03d}.jpg"), crop,
                                [cv2.IMWRITE_JPEG_QUALITY, 95])

        clean_small.append(small(img))
        annot_small.append(small(draw_red_boxes(img, res.boxes)))

    # mosaic asli + mosaic detected
    mosaic_clean, grid = build_mosaic(clean_small)
    mosaic_det, _ = build_mosaic(annot_small)
    cv2.imwrite(str(OUT_DIR / "mosaic" / label / f"{sid}_mosaic.jpg"),
                mosaic_clean, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(OUT_DIR / "mosaic_detected" / label / f"{sid}_detected.jpg"),
                mosaic_det, [cv2.IMWRITE_JPEG_QUALITY, 90])

    elapsed = time.time() - t0
    prediction = "Positive" if total_afb > 0 else "Negative"
    correct = (prediction == label)
    print(f"  Grid       : {grid[0]}x{grid[1]}")
    print(f"  Total AFB  : {total_afb}  | crops disimpan: {crop_idx}")
    print(f"  Tiles+AFB  : {tiles_with}/{len(files)}")
    print(f"  Prediksi   : {prediction}  ({'BENAR' if correct else 'SALAH'})")
    print(f"  Waktu      : {elapsed:.1f}s")
    return {
        "Sample ID": sid, "Ground Truth": label, "Total Tiles": len(files),
        "AFB Detected": total_afb, "Tiles with AFB": tiles_with,
        "Prediction": prediction, "Correct": "Y" if correct else "N",
        "Time (s)": f"{elapsed:.1f}",
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = load_model()
    rows = []
    for s in SAMPLES:
        if not s["path"].exists():
            print(f"LEWAT: {s['path']} tidak ada")
            continue
        rows.append(process_sample(model, s))

    # CSV ala v11
    if rows:
        with open(OUT_DIR / "results_table.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)

    # summary
    with open(OUT_DIR / "summary.txt", "w", encoding="utf-8") as f:
        f.write("UJI 100 TILE PER SAMPEL\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Model: {MODEL}\n")
        f.write(f"Confidence: {CONF} | max_det: {MAX_DET} | imgsz: 640\n")
        f.write(f"Tiles per sampel: {N_TILES}\n")
        f.write(f"Tile display width (mosaic): {TILE_DISPLAY_W}px\n\n")
        for r in rows:
            f.write(f"{r['Ground Truth']:<9} {r['Sample ID']:<18} | "
                    f"tiles {r['Total Tiles']} | AFB {r['AFB Detected']} | "
                    f"pred {r['Prediction']} | {'BENAR' if r['Correct']=='Y' else 'SALAH'}\n")

    print("\n" + "=" * 60)
    print(f"Output: {OUT_DIR}/  (mosaic, mosaic_detected, crops, results_table.csv, summary.txt)")


if __name__ == "__main__":
    main()
