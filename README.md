# 🔬 TB Microscopy Mosaic & AFB Detection

Pipeline otomatis untuk membuat mosaic gambar mikroskop dan mendeteksi bakteri AFB (Acid-Fast Bacilli) menggunakan YOLOv8.

## Pipeline

```
Upload 20 Tiles → Mosaic (Grid Placement) → YOLOv8 Detection → Hasil (Neg/Pos)
```

## Fitur

- **Mosaic Pipeline**: RAW grid placement (tanpa processing, preservasi warna bakteri)
- **AFB Detection**: YOLOv8s trained on microscopy tiles
- **Web App**: Streamlit interface untuk upload, detect, dan download hasil
- **Klasifikasi**: Negative (0 AFB) / Positive (ada AFB)

## Quick Start

```bash
# Install dependencies
uv sync

# Jalankan web app
uv run streamlit run app_streamlit.py --server.headless true

# Buka http://localhost:8501
```

## Mosaic CLI

```bash
# Mosaic satu folder
uv run python -m src.main --input "subset_20/Positive/TB 1+/25001001B-204" --output "output" --no-enhance

# Mosaic semua subfolder
uv run python -m src.main --input "subset_20/Positive/TB 1+" --output "output" --all --no-enhance
```

## Struktur Projek

```
├── app_streamlit.py          # Web app (Streamlit)
├── train_yolov8_afb.ipynb    # Training notebook (Google Colab)
├── demo_feature_matching.py  # Bukti tiles tidak ada kesamaan
├── src/
│   ├── main.py               # CLI mosaic
│   ├── pipeline.py           # Mosaic orchestrator (RAW grid)
│   ├── preprocessing.py      # Load tiles, sorting
│   ├── postprocessing.py     # Crop borders
│   └── utils.py              # Helper functions
├── models/
│   └── best_afb_yolov8.pt   # YOLO model weights
├── subset_20/                # Dataset tiles (37 Neg + 37 Pos)
├── projects_output/Mosaic/   # Hasil mosaic
└── .streamlit/               # Streamlit config
```

## Dataset

- **Negative**: 37 folders × 20 tiles = 740 tiles
- **Positive**: 37 folders × 20 tiles = 740 tiles (TB 1+, 2+, 3+)
- **Total**: 74 folders, 1480 tiles, 74 mosaics

## Model

- **Architecture**: YOLOv8s (small)
- **Class**: AFB (1 class)
- **Training**: Google Colab (Tesla T4 GPU)
- **Dataset**: 1,854 images (Roboflow augmented)
- **mAP50**: 0.398
- **Precision**: 0.442
- **Recall**: 0.496

## Tech Stack

- Python 3.10+
- YOLOv8 (ultralytics)
- OpenCV
- Streamlit
- PyTorch
