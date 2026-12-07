# Push Notes — Modul Deteksi YOLOv8n (Anggota 2)

**Tanggal:** 8 Desember 2026
**Branch:** `ali`
**Ruang lingkup:** Pelatihan YOLOv8n untuk deteksi plat nomor `plat_ice` & `plat_ev`, konfigurasi dataset, dokumentasi artefak model, serta publikasi bobot model ke GitHub Releases.

---

## 1. Ringkasan Perubahan

Menambahkan alur pelatihan YOLOv8n dalam bentuk Jupyter Notebook, menyediakan dua varian konfigurasi dataset (lokal/default dan Kaggle), dan mendokumentasikan artefak model di `models/yolo/`. Bobot hasil pelatihan (`best.pt` dan `best_yolo.onnx`) tidak di-commit ke Git karena di-ignore oleh `.gitignore`; sesuai panduan README, bobot didistribusikan melalui **GitHub Releases**.

## 2. Daftar File yang Berubah

| File | Status | Keterangan |
| :--- | :--- | :--- |
| `configs/dataset_plate.yaml` | Diubah | Varian **default/lokal**: `path: data/plate_detection`, split `images/train`, `images/val`, `images/test`. |
| `configs/dataset_plate_kaggle.yaml` | Baru | Varian **Kaggle**: path absolut dataset Kaggle, split `train`, `valid`, `test`. |
| `scripts/train/train_yolo.ipynb` | Baru | Notebook pelatihan *end-to-end* YOLOv8n (setup, training, evaluasi, ekspor ONNX). |
| `scripts/train/train_yolo.py` | Dihapus | Digantikan sepenuhnya oleh notebook `train_yolo.ipynb`. |
| `models/yolo/README.md` | Baru | Dokumentasi artefak model, pemetaan kelas, dan cara menjalankan pelatihan. |
| `push.md` | Baru | Catatan push dan publikasi model ini. |

## 3. Detail Perubahan

### 3.1 Konfigurasi Dataset

Tersedia dua varian konfigurasi YAML dengan pemetaan kelas yang sama (`0: plat_ice`, `1: plat_ev`):

| File | Kegunaan | Root path | Split |
| :--- | :--- | :--- | :--- |
| `configs/dataset_plate.yaml` | Default / pelatihan lokal | `data/plate_detection` | `images/train`, `images/val`, `images/test` |
| `configs/dataset_plate_kaggle.yaml` | Pelatihan di Kaggle | `/kaggle/input/datasets/alisyava/listrik-gerizt/listrik+conven` | `train`, `valid`, `test` |

Notebook `train_yolo.ipynb` secara default memuat `configs/dataset_plate.yaml`. Saat menjalankan di Kaggle, ubah satu baris di notebook menjadi:

```python
yaml_path = project_root / "configs" / "dataset_plate_kaggle.yaml"
```

### 3.2 Notebook Pelatihan (`scripts/train/train_yolo.ipynb`)
Notebook mencakup 10 tahap:
1. Setup & validasi environment (Python, PyTorch, CUDA, Ultralytics).
2. Pemuatan konfigurasi dataset 2 kelas.
3. Konfigurasi hiperparameter dan augmentasi terkalibrasi strip EV.
4. Transfer learning dari `yolov8n.pt`.
5. Penyimpanan bobot terbaik ke `models/yolo/best.pt`.
6. Evaluasi metrik validasi (`mAP@50`, `mAP@50-95`, Precision, Recall) dengan target mAP@50 > 0.90.
7. Visualisasi kurva pelatihan dan confusion matrix.
8. Ekspor model ke ONNX (opset 17, simplified).
9. Uji inferensi visual pada sampel validation set.
10. Ringkasan artefak *handoff* Anggota 2.

Hiperparameter utama: `epochs=100`, `batch=16`, `imgsz=640`, `patience=25`, `workers=4`, `seed=42`, dengan `hsv_h=0.015` agar warna biru strip EV tidak terdistorsi saat augmentasi.

## 4. Artefak Model — GitHub Releases

Bobot model dipublikasikan melalui GitHub Releases (bukan commit Git):

- **Tag:** `v0.1.0-yolo`
- **Judul:** Model Detektor YOLOv8n v0.1.0 (`plat_ice` & `plat_ev`)
- **URL:** <https://github.com/Ramdani101/indoplate-sr-anpr/releases/tag/v0.1.0-yolo>

| Aset | Ukuran | SHA-256 |
| :--- | ---: | :--- |
| `best.pt` | 6.20 MiB (6.499.114 byte) | `F77E5AE9590CB2CA3D155398EDB99E931B27B19D271A147B78A5D515827A8103` |
| `best_yolo.onnx` | 12.18 MiB (12.774.178 byte) | `A1F4E5540D0D0611925A1D049013697B1998484AA85E28C0EC60AF5EE83FC5E7` |

### Cara Mengunduh
Lewat halaman **Releases** repositori, atau via GitHub CLI:

```bash
gh release download v0.1.0-yolo --pattern "best.pt" --dir models/yolo
gh release download v0.1.0-yolo --pattern "best_yolo.onnx" --dir models/yolo
```

Letakkan kedua file di `models/yolo/` agar sesuai dengan path yang dipakai pipeline.

## 5. Verifikasi

1. Cek kedua konfigurasi dataset masih valid YAML:
   ```bash
   python -c "import yaml; print(yaml.safe_load(open('configs/dataset_plate.yaml')))"
   python -c "import yaml; print(yaml.safe_load(open('configs/dataset_plate_kaggle.yaml')))"
   ```
2. Buka dan jalankan notebook:
   ```bash
   jupyter notebook scripts/train/train_yolo.ipynb
   ```
3. Pastikan artefak model tersedia di `models/yolo/` dan cocokkan SHA-256 dengan tabel di atas.
4. Verifikasi model ONNX dapat dimuat oleh ONNX Runtime:
   ```bash
   python -c "import onnxruntime as ort; s=ort.InferenceSession('models/yolo/best_yolo.onnx'); print(s.get_inputs()[0].name, s.get_outputs()[0].name)"
   ```
