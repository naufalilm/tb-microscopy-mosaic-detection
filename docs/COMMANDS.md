# Command Reference — TB Microscopy Project

## 🔧 Stitching (Mosaic)

### Stitch satu folder (RAW mode — yang dipakai sekarang)
```bash
uv run python -m src.main --input "subset_20/Positive/TB 1+/25001001B-204" --output "projects_output/train/Positive/TB 1+" --mode grid --overlap 0 --no-enhance
```

### Stitch semua subfolder sekaligus
```bash
uv run python -m src.main --input "subset_20/Positive/TB 1+" --output "projects_output" --all --mode grid --overlap 0 --no-enhance
```

### Opsi Stitching
| Flag | Fungsi | Default |
|------|--------|---------|
| `--input` / `-i` | Folder input (tiles) | - |
| `--output` / `-o` | Folder output (mosaic) | `output/` |
| `--mode` | `grid` atau `feature` | `grid` |
| `--overlap` | Overlap ratio (0.0 - 1.0) | `0.3` |
| `--no-enhance` | Skip CLAHE/preprocessing | Off |
| `--all` / `-a` | Proses semua subfolder | Off |
| `--no-gpu` | Pakai SIFT (tanpa GPU) | Off |
| `--blend` | `multiband` atau `linear` | `multiband` |
| `--rows` | Override jumlah baris grid | Auto |
| `--cols` | Override jumlah kolom grid | Auto |
| `--max-dim` | Resize tiles (max dimension) | None |

### Contoh Lain
```bash
# Stitch dengan CLAHE (enhance contrast, tapi bisa hilangkan bakteri)
uv run python -m src.main -i "subset_20/Negative/25012301A-356" -o "output" --mode grid --overlap 0

# Stitch dengan overlap 30% (kalau tiles ada overlap)
uv run python -m src.main -i "folder_tiles" -o "output" --mode grid --overlap 0.3

# Stitch pakai feature matching (SIFT) — TIDAK COCOK untuk dataset ini
uv run python -m src.main -i "folder_tiles" -o "output" --mode feature --no-gpu
```

---

## 🔗 Feature Matching (SIFT/LoFTR)

### Stitch pakai feature matching
```bash
# Pakai SIFT (tanpa GPU)
uv run python -m src.main -i "folder_tiles" -o "output" --mode feature --no-gpu --overlap 0.3

# Pakai LoFTR (butuh GPU)
uv run python -m src.main -i "folder_tiles" -o "output" --mode feature --overlap 0.3
```

### Opsi Transform (untuk feature mode)
```bash
# Homography (default, paling fleksibel)
uv run python -m src.main -i "folder" -o "output" --mode feature --transform homography

# Affine (rotation + scale + translation)
uv run python -m src.main -i "folder" -o "output" --mode feature --transform affine

# Translation only (paling stabil, untuk grid-aligned)
uv run python -m src.main -i "folder" -o "output" --mode feature --transform translation
```

> **⚠️ Note:** Feature matching TIDAK cocok untuk dataset `subset_20/` karena:
> - Tiles tidak ada overlap (tidak ada area yang sama antar gambar)
> - Texture repetitif (sel-sel mirip semua, false matches)
> - Gunakan `--mode grid --overlap 0` untuk dataset ini

---

## 🤖 Training Classification

### Train model (3-Fold CV, ResNet50)
```bash
uv run python train_classifier.py
```

> Output: `classification_results/best_model.pth`, `metrics.json`, plots

---

## 🌐 Streamlit (Web App)

### Jalankan lokal
```bash
uv run streamlit run app_streamlit.py --server.headless true
```
> Buka: http://localhost:8501

### Jalankan dengan port custom
```bash
uv run streamlit run app_streamlit.py --server.headless true --server.port 8080
```

---

## 📦 Dependencies

### Install semua dependencies
```bash
uv sync
```

### Tambah package baru
```bash
uv add <package_name>
```

### Jalankan script apapun dengan uv
```bash
uv run python <script.py>
```

---

## 🔍 Detection (YOLOv7 — Belum Aktif)

### Jalankan detection (butuh model weights)
```bash
uv run python src/tbc_detection/main_pipeline.py --source <path_gambar> --weights models/best.pt --conf 0.25
```

> **Note:** Belum bisa dipakai karena belum ada labeling dari Roboflow.

---

## 🗂️ Git

### Push ke GitHub
```bash
git add .
git commit -m "pesan commit"
git push
```

### Cek status
```bash
git status
```

---

## ⚡ Quick Reference (Yang Paling Sering Dipakai)

```bash
# 1. Stitch satu folder
uv run python -m src.main -i "subset_20/Positive/TB 1+/25001001B-204" -o "projects_output/train/Positive/TB 1+" --mode grid --overlap 0 --no-enhance

# 2. Train model
uv run python train_classifier.py

# 3. Jalankan web app
uv run streamlit run app_streamlit.py --server.headless true

# 4. Install dependencies
uv sync
```
