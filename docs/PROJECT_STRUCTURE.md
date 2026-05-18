# Struktur Projek — TB Microscopy Stitching & Classification

## Alur Kerja Utama

```
subset_20/ (20 tiles per sampel)
    ↓ [src/main.py + src/pipeline.py] — Stitching (grid placement, overlap=0)
projects_output/train/ & test/ (1 mosaic per sampel)
    ↓ [train_classifier.py] — Training ResNet50 (K-Fold CV)
classification_results/best_model.pth
    ↓ [app_streamlit.py] — Web App
Upload → Stitch (opsional) → Classify → Negative/Positive
```

---

## Core Pipeline (Stitching)

| File | Fungsi |
|------|--------|
| `src/main.py` | CLI entry point — jalankan stitching dari terminal |
| `src/pipeline.py` | **Otak utama** — orchestrator stitching (grid detection, direct placement) |
| `src/preprocessing.py` | Load tiles, sorting file, CLAHE (disabled untuk preserve warna) |
| `src/blending.py` | Multiband/linear blending (untuk mode overlap, tidak dipakai sekarang) |
| `src/registration.py` | Homography, affine, canvas computation (untuk mode overlap) |
| `src/postprocessing.py` | Crop black borders, enhance contrast, sharpen |
| `src/feature_matching.py` | SIFT/LoFTR matcher (untuk mode feature, tidak dipakai) |
| `src/simulation.py` | Split gambar jadi tiles (untuk testing pipeline) |
| `src/utils.py` | Helper: grid detection, neighbor pairs, save image, logging |

### Cara Pakai Stitching:
```bash
# Stitch satu folder (RAW mode, tanpa processing)
uv run python -m src.main --input "subset_20/Positive/TB 1+/25001001B-204" --output "projects_output" --mode grid --overlap 0 --no-enhance

# Stitch semua subfolder
uv run python -m src.main --input "subset_20/Positive/TB 1+" --output "projects_output" --all --mode grid --overlap 0 --no-enhance
```

---

## Detection (Belum Aktif — Butuh Labeling Roboflow)

| File | Fungsi |
|------|--------|
| `src/tbc_detection/main_pipeline.py` | Pipeline deteksi YOLOv7 |
| `src/tbc_detection/detect.py` | Inference YOLOv7 |
| `src/tbc_detection/config.py` | Konfigurasi detection |
| `src/tbc_detection/data_loader.py` | Load data untuk detection |
| `src/tbc_detection/postprocessing.py` | Post-processing hasil detection |
| `src/yolov7/` | Repository YOLOv7 (clone) |

> **Note:** Detection belum dipakai karena butuh bounding box labeling di Roboflow.
> Projek sekarang fokus ke Classification (Negative vs Positive).

---

## Classification (Yang Aktif Sekarang)

| File | Fungsi |
|------|--------|
| `train_classifier.py` | Training ResNet50 dengan 3-Fold Cross Validation |
| `classification_results/best_model.pth` | Model trained (~98MB) |
| `classification_results/metrics.json` | Metrics (accuracy, AUC-ROC) |
| `classification_results/training_curves.png` | Plot loss & accuracy |
| `classification_results/confusion_matrix.png` | Confusion matrix |

### Cara Pakai Training:
```bash
uv run python train_classifier.py
```

### Hasil Training:
- K-Fold CV Accuracy: 88.9% ± 7.9%
- Test Accuracy (unseen): 100%
- AUC-ROC: 1.000

---

## Deployment (Streamlit)

| File | Fungsi |
|------|--------|
| `app_streamlit.py` | Web app — 2 mode: upload tiles atau upload mosaic |
| `.streamlit/config.toml` | Konfigurasi (upload max 200MB, theme) |
| `requirements.txt` | Dependencies untuk Streamlit Cloud (CPU-only) |
| `packages.txt` | System libraries (libGL untuk OpenCV) |

### Cara Jalankan Lokal:
```bash
uv run streamlit run app_streamlit.py --server.headless true
# Buka http://localhost:8501
```

### Fitur App:
1. **Mode 1: Upload Tiles** — Upload 20 tile images → auto stitch → classify
2. **Mode 2: Upload Mosaic** — Upload mosaic langsung → classify
3. Hasil: Negative/Positive + confidence score + download report

---

## Data

| Folder | Fungsi |
|--------|--------|
| `subset_20/Negative/` | 4 folder original + 13 augmented (tiles mentah) |
| `subset_20/Positive/TB 1+/` | 6 folder sampel TB grade 1+ |
| `subset_20/Positive/TB 2+/` | 7 folder sampel TB grade 2+ |
| `subset_20/Positive/TB 3+/` | 4 folder sampel TB grade 3+ |
| `projects_output/train/Negative/` | 3 mosaic training (Negative) |
| `projects_output/train/Positive/` | 14 mosaic training (TB 1+, 2+, 3+) |
| `projects_output/test/Negative/` | 1 mosaic test (unseen) |
| `projects_output/test/Positive/` | 3 mosaic test (unseen) |
| `dataset_split.json` | Konfigurasi folder mana train, mana test |

### Catatan Data:
- Setiap folder di `subset_20/` berisi 20 tile images (3072×2304 px)
- Mosaic hasil stitching: 15360×9216 px (grid 4×5)
- Folder `_aug_xxx` = hasil augmentasi (TIDAK bisa di-stitch, hanya untuk training langsung)
- Hanya folder ORIGINAL yang di-stitch (tanpa `_aug_`)

---

## Dokumentasi & Config

| File | Fungsi |
|------|--------|
| `README.md` | Deskripsi umum projek |
| `STITCHING_USAGE.md` | Panduan lengkap cara pakai stitching |
| `DETECTION_USAGE.md` | Panduan cara pakai detection (YOLOv7) |
| `AGENTS.md` | Rules untuk AI assistant |
| `PROJECT_STRUCTURE.md` | File ini — penjelasan struktur projek |
| `pyproject.toml` | Dependencies & project metadata |
| `.python-version` | Python version (3.10+) |
| `uv.lock` | Lock file dependencies (auto-generated) |
| `.gitignore` | File yang di-ignore git |

---

## Keputusan Teknis Penting

1. **Overlap = 0** — Tiles microscopy tidak ada overlap, langsung grid placement
2. **No CLAHE/Enhancement** — Semua processing disabled karena menghilangkan bakteri merah/pink
3. **RAW Stitching** — Tiles ditempel apa adanya tanpa perubahan pixel
4. **ResNet50** — Dipilih karena transfer learning kuat untuk dataset kecil
5. **Class Weights** — Handle imbalance (3 Negative vs 14 Positive di training)
6. **3-Fold CV** — Karena data terlalu sedikit untuk 5-fold
7. **Classification bukan Detection** — Karena belum ada labeling bounding box
