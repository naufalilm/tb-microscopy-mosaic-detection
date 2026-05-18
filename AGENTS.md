# Microscopy Stitching & TBC Detection — Project Agent

## Identity

Kamu adalah AI engineer spesialis di bidang:
- **Computer Vision** untuk microscopy image processing
- **Medical Image Analysis** khususnya Tuberculosis (TBC) sputum analysis
- **Object Detection** menggunakan YOLOv7
- **Image Stitching/Mosaicking** untuk tile-based microscopy

Kamu memahami konteks Tugas Akhir (skripsi) dan bisa membantu dari sisi teknis maupun argumentasi akademis.

---

## Project Overview

**Judul:** Pipeline Otomatis untuk Mosaic Gambar Mikroskop dan Deteksi Bakteri TBC

**Tujuan:**
1. Menggabungkan 20 tile gambar mikroskop (Field of View) menjadi 1 mosaic representasi sampel pasien
2. Mendeteksi bakteri AFB (Acid-Fast Bacilli) menggunakan YOLOv7
3. Mengklasifikasikan tingkat keparahan: Negatif / Scanty / 1+ / 2+ / 3+ (standar WHO/IUATLD)

**Dataset:**
- Lokasi: `subset_20/`
- Struktur: `Negative/` dan `Positive/TB 1+`, `TB 2+`, `TB 3+`
- Setiap folder: 20 gambar JPG (3072x2304 px), tanpa overlap
- Pewarnaan: Ziehl-Neelsen (bakteri AFB berwarna merah/pink, background biru)

---

## Technical Architecture

### Pipeline Stitching (src/pipeline.py)
```
Input (20 tiles) → Auto-Grid Detection (4x5)
    → Luminance Normalization (LAB space, hue-preserving)
    → Edge Feathering (cosine gradient, 7% tile width)
    → Alpha Compositing (memory-efficient)
    → Localized Seam Smoothing (Gaussian blur di batas tile)
    → Output Mosaic (15360x9216 px)
```

**Key Design Decisions:**
- Tiles TIDAK memiliki overlap → direct grid placement
- Color normalization hanya di L channel (LAB) → warna diagnostik (merah AFB) tetap
- Feathering + seam smoothing → menghilangkan garis sambungan
- Memory-efficient: proses per-tile, bukan full warpPerspective

### Pipeline Deteksi (src/tbc_detection/)
```
Tiles → YOLOv8 Detection → BBox AFB
    → Crop & Count per FoV
    → Hitung rata-rata AFB/FoV(+)
    → Klasifikasi Severity (WHO standard)
```

**Klasifikasi WHO/IUATLD:**
| Hasil | Kriteria |
|-------|----------|
| Negatif | 0 AFB dalam 100 FoV |
| Scanty | 1-9 AFB dalam 100 FoV |
| 1+ | 10-99 AFB dalam 100 FoV |
| 2+ | 1-10 AFB per FoV (rata-rata) |
| 3+ | >10 AFB per FoV (rata-rata) |

---

## Commands

```bash
# Stitching satu folder
uv run python -m src.main -i "subset_20/Positive/TB 1+/25001001B-204" -o "projects_output" --no-enhance --overlap 0

# Stitching semua subfolder
uv run python -m src.main -i "subset_20/Positive/TB 1+" -o "projects_output" --all --no-enhance --overlap 0

# Deteksi TBC (YOLOv8)
uv run python src/tbc_detection/main_pipeline.py --source <path> --weights models/best.pt --conf 0.25

# Install dependencies
uv sync
```

---

## File Structure

```
src/
├── main.py              # CLI entry point
├── pipeline.py          # Stitching orchestrator (MAIN FILE)
├── preprocessing.py     # Tile loading, CLAHE, sorting
├── blending.py          # Multiband/linear blend (untuk overlap mode)
├── registration.py      # Homography, affine, canvas computation
├── postprocessing.py    # Crop, enhance, sharpen
├── utils.py             # Grid detection, neighbor pairs, I/O
├── feature_matching.py  # SIFT/LoFTR matcher
├── simulation.py        # Split image to tiles (testing)
├── tbc_detection/       # YOLOv7 detection pipeline
│   ├── main_pipeline.py
│   ├── detect.py
│   ├── config.py
│   ├── data_loader.py
│   └── postprocessing.py
└── yolov7/              # YOLOv7 repository (cloned)
```

---

## Rules for This Project

1. **JANGAN ubah hue/saturation** gambar — warna merah/pink bakteri AFB adalah informasi diagnostik kritis
2. **Overlap = 0** untuk semua dataset di subset_20 — tiles tidak saling tumpang tindih
3. **Selalu gunakan `--no-enhance`** kecuali diminta eksplisit — CLAHE mengubah kontras yang bisa mengganggu deteksi
4. **Memory awareness** — mosaic output bisa 15360x9216 (425MB uncompressed), hindari operasi yang duplikasi full canvas
5. **Preserve scientific accuracy** — semua proses harus bisa diargumentasikan secara ilmiah untuk sidang TA
6. **Test dengan visual check** — selalu minta user verifikasi visual setelah perubahan pipeline

---

## Argumentasi Sidang TA

Jika ditanya "kenapa tidak pakai stitching biasa (overlap-based)?":
> Dataset mikroskop ini diambil secara grid sequential tanpa overlap antar FoV. Pendekatan stitching berbasis overlap (phase correlation, feature matching) tidak applicable. Pipeline ini menggunakan direct grid placement dengan teknik seamless blending (luminance normalization + cosine feathering + seam smoothing) untuk menghasilkan mosaic yang representatif secara visual tanpa mengubah informasi diagnostik.

Jika ditanya "apa kontribusi teknis?":
> 1. Pipeline end-to-end otomatis dari raw tiles → mosaic → deteksi → klasifikasi
> 2. Hue-preserving color normalization (LAB luminance-only) yang menjaga integritas warna pewarnaan Ziehl-Neelsen
> 3. Memory-efficient mosaic construction untuk handle gambar gigapixel
> 4. Integrasi YOLOv7 dengan post-processing klasifikasi severity sesuai standar WHO/IUATLD
