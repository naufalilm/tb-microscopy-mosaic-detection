# TB Microscopy Mosaic & AFB Detection

Kode program untuk pipeline otomatis deteksi bakteri AFB pada citra mikroskop sputum dan penyusunan mosaik Field of View (FoV).

Branch ini merepresentasikan versi setelah revisi: pengujian ditambah dari 20 citra menjadi 100 citra/FoV per sampel.

## Pipeline

```text
Folder sampel -> Deteksi AFB per FoV (YOLOv8) -> Hitung AFB -> Mosaik grid -> Hasil Negatif/Positif
```

## Fitur Utama

- Deteksi AFB per citra/FoV menggunakan YOLOv8s.
- Penyusunan mosaik berbasis grid tanpa overlap.
- Pengujian batch 20 citra menggunakan `evaluate_all.py`.
- Pengujian revisi 100 citra/FoV menggunakan `test_100_tiles.py`.
- Web app Streamlit untuk upload citra, deteksi, mosaik, grafik jumlah AFB, dan download crop.

## Cara Menjalankan

```bash
# Install dependency
uv sync

# Jalankan web app
uv run streamlit run app_streamlit.py --server.headless true

# Mosaic satu folder
uv run python -m src.main --input "subset_20/Positive/TB 1+/25001001B-204" --output "output" --no-enhance --overlap 0

# Evaluasi 20 citra/FoV
uv run python evaluate_all.py --dataset "dataset_tes" --max-tiles 20 --output tes_output_v11

# Evaluasi revisi 100 citra/FoV
uv run python test_100_tiles.py
```

## Struktur Kode

```text
app_streamlit.py                 Web app Streamlit
evaluate_all.py                  Evaluasi batch 20 citra/FoV
test_100_tiles.py                Evaluasi revisi 100 citra/FoV
src/main.py                      CLI mosaik
src/pipeline.py                  Pipeline penyusunan mosaik
src/preprocessing.py             Load dan sorting citra
src/postprocessing.py            Post-processing mosaik
src/utils.py                     Fungsi bantu
notebooks/1_train_yolov8_afb.ipynb
models/best_afb_yolov8s_v3.pt    Model final YOLOv8s
models/best_afb_yolov8.pt        Model baseline
```

## Revisi 100 FoV

Script `test_100_tiles.py` digunakan untuk memenuhi revisi pengujian 100 FoV per sampel. Script ini:

- mengambil 100 citra dari satu folder sampel;
- menjalankan deteksi AFB pada setiap citra;
- menghitung total AFB dan jumlah FoV yang mengandung AFB;
- menyusun mosaik 10 x 10;
- menyimpan mosaik asli, mosaik dengan bounding box, crop AFB, CSV, dan ringkasan.

Data, output hasil, PDF laporan, dan file besar lain disimpan di Google Drive, bukan di GitHub.

## Model

- Arsitektur: YOLOv8s
- Kelas deteksi: AFB
- File model final: `models/best_afb_yolov8s_v3.pt`
- Confidence default: `0.25`
- `max_det`: `3000`
- `imgsz`: `640`

## Catatan Teknis

- Dataset mikroskop tidak memiliki overlap antar FoV, sehingga mosaik dibuat dengan direct grid placement.
- Gunakan `--overlap 0` dan `--no-enhance` untuk menjaga warna diagnostik AFB.
- Deteksi dilakukan per FoV, bukan pada mosaik besar, agar ukuran input tetap sesuai dengan model YOLO.
