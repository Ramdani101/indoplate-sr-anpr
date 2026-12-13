# Push Notes — Modul Deteksi YOLOv8n (Anggota 2)

**Tanggal:** 13 Desember 2026
**Branch:** `ali`
**Ruang lingkup:** Perapian dataset `data/plate_detection/` (80:10:10), pelatihan ulang YOLOv8n pada dataset bersih, pembaruan konfigurasi lokal & Kaggle, notebook evaluasi (`eval_detection.ipynb`) yang kompatibel lokal/Kaggle, serta pembaruan artefak model rilis `v0.2.0-yolo`.

---

## 1. Ringkasan Perubahan

Memperbarui dataset lokal & Kaggle (`1.064 train / 134 val / 134 test`), melatih ulang model YOLOv8n di Kaggle Tesla T4 (`mAP@50 = 0.9217` pada validation set), menambahkan notebook evaluasi lintas-lingkungan (`scripts/eval/eval_detection.ipynb`), serta memperbarui bobot model (`best.pt` dan `best_yolo.onnx`) melalui **GitHub Releases** (tetap di-ignore oleh `.gitignore`).

## 2. Daftar File yang Berubah

| File | Status | Keterangan |
| :--- | :--- | :--- |
| `.gitignore` | Diubah | Menambahkan `data/plate_detection/*` agar dataset lokal tidak ter-track Git. |
| `configs/dataset_plate.yaml` | Diubah | Varian **default/lokal**: `path: data/plate_detection`, split `train/images`, `val/images`, `test/images`. |
| `configs/dataset_plate_kaggle.yaml` | Diubah | Varian **Kaggle**: `path: /kaggle/input/datasets/alisyava/plate-detection/plate_detection`, split `train`, `valid`, `test`. |
| `scripts/train/train_yolo.ipynb` | Diubah | Menyesuaikan path sampel validasi lokal ke `data/plate_detection/val/images`. |
| `scripts/train/train-yolo.ipynb` | Baru | Notebook hasil eksekusi pelatihan ulang di Kaggle Tesla T4 (`mAP@50 = 0.9217`). |
| `scripts/eval/eval_detection.ipynb` | Baru | Notebook evaluasi model (`.pt` & `.onnx`) untuk split `val` & `test`, kompatibel Kaggle & lokal. |
| `scripts/eval/eval_detection.py` | Dihapus | Digantikan oleh notebook `scripts/eval/eval_detection.ipynb`. |
| `push.md` | Diubah | Pembaruan catatan rilis `v0.2.0-yolo` beserta SHA-256 bobot terbaru. |

## 3. Detail Perubahan

### 3.1 Konfigurasi Dataset

Tersedia dua varian konfigurasi YAML dengan pemetaan kelas yang sama (`0: plat_ice`, `1: plat_ev`):

| File | Kegunaan | Root path | Split |
| :--- | :--- | :--- | :--- |
| `configs/dataset_plate.yaml` | Default / pelatihan lokal | `data/plate_detection` | `train/images`, `val/images`, `test/images` |
| `configs/dataset_plate_kaggle.yaml` | Pelatihan di Kaggle | `/kaggle/input/datasets/alisyava/plate-detection/plate_detection` | `train`, `valid`, `test` |

Notebook `train_yolo.ipynb` secara default memuat `configs/dataset_plate.yaml`. Untuk evaluasi di lokal maupun Kaggle, gunakan `scripts/eval/eval_detection.ipynb` yang otomatis mendeteksi environment dan path dataset.

### 3.2 Notebook Pelatihan & Evaluasi
- `scripts/train/train_yolo.ipynb` & `scripts/train/train-yolo.ipynb` (hasil run Kaggle Tesla T4: `mAP@50 = 0.9217`, `mAP@50-95 = 0.6008`, `Precision = 0.8890`, `Recall = 0.9013` pada validation set).
- `scripts/eval/eval_detection.ipynb`: Evaluasi terpadu untuk `best.pt` dan `best_yolo.onnx` pada split `val` dan `test` (mAP@50, mAP@50-95, Precision, Recall, F1-Score, Latency/FPS, Confusion Matrix, ekspor JSON/CSV), kompatibel untuk **Lokal** maupun **Kaggle**.

Hiperparameter utama: `epochs=100`, `batch=16`, `imgsz=640`, `patience=25`, `workers=4`, `seed=42`, dengan `hsv_h=0.015` agar warna biru strip EV tidak terdistorsi saat augmentasi.

## 4. Artefak Model — GitHub Releases

Bobot model dipublikasikan melalui GitHub Releases (bukan commit Git):

- **Tag:** `v0.2.0-yolo`
- **Judul:** Model Detektor YOLOv8n v0.2.0 (`plat_ice` & `plat_ev`)
- **URL:** <https://github.com/Ramdani101/indoplate-sr-anpr/releases/tag/v0.2.0-yolo>

| Aset | Ukuran | SHA-256 |
| :--- | ---: | :--- |
| `best.pt` | 6.19 MiB (6.495.146 byte) | `E7A0AC36E8FCCD6867F1BF3D29407AD764B2B6A5EB760783E56895093904F03F` |
| `best_yolo.onnx` | 12.18 MiB (12.774.201 byte) | `0CA652D7C787B2D16D13D9B1976218E3A6E05E3E7F60B61E154810144482662E` |

### Cara Mengunduh
Lewat halaman **Releases** repositori, atau via GitHub CLI:

```bash
gh release download v0.2.0-yolo --pattern "best.pt" --dir models/yolo
gh release download v0.2.0-yolo --pattern "best_yolo.onnx" --dir models/yolo
```

Letakkan kedua file di `models/yolo/` agar sesuai dengan path yang dipakai pipeline.

## 5. Verifikasi

1. Cek kedua konfigurasi dataset masih valid YAML:
   ```bash
   python -c "import yaml; print(yaml.safe_load(open('configs/dataset_plate.yaml')))"
   python -c "import yaml; print(yaml.safe_load(open('configs/dataset_plate_kaggle.yaml')))"
   ```
2. Buka dan jalankan notebook pelatihan atau evaluasi:
   ```bash
   jupyter notebook scripts/train/train_yolo.ipynb
   jupyter notebook scripts/eval/eval_detection.ipynb
   ```
3. Pastikan artefak model tersedia di `models/yolo/` dan cocokkan SHA-256 dengan tabel di atas.
4. Verifikasi model ONNX dapat dimuat oleh ONNX Runtime:
   ```bash
   python -c "import onnxruntime as ort; s=ort.InferenceSession('models/yolo/best_yolo.onnx'); print(s.get_inputs()[0].name, s.get_outputs()[0].name)"
   ```
