# IndoPlate-SR: Real-Time Indonesian ANPR & EV Classification via Cascaded Super-Resolution

Sistem *Automatic Number Plate Recognition* (ANPR) *real-time* untuk Tanda Nomor Kendaraan Bermotor (TNKB) Indonesia dengan klasifikasi kendaraan listrik (*Electric Vehicle* / EV vs. ICE) berbasis arsitektur **ROI-Cascaded Pipeline** (YOLOv8n + Lightweight Super-Resolution + PP-OCRv4).

---

## Arsitektur Sistem

```text
[Input Stream] -> [YOLOv8n (Deteksi & Klasifikasi EV)] -> [Crop & Perspective Warp] -> [Lightweight SR (2x/4x)] -> [PP-OCRv4 + Regex TNKB] -> [Output UI]
```

## Struktur Direktori

* `configs/` — File konfigurasi terpusat (`pipeline_config.yaml`).
* `data/` — Penyimpanan dataset lokal (di-ignore Git; gunakan tautan penyimpanan tim).
* `docs/` — Dokumentasi teknis (*Blueprint Eksekusi* & *Pembagian Tugas*).
* `models/` — Tempat menyimpan bobot `.pt` dan `.onnx` (unduh dari **GitHub Releases**).
* `notebooks/` — Eksperimen eksplorasi awal masing-masing anggota.
* `scripts/` — Skrip persiapan data, *training*, dan evaluasi metrik (mAP, PSNR/SSIM, CER).
* `src/` — Kode produksi modular untuk *inference pipeline* (wajib mematuhi *Interface Contract*).

---

## Panduan Setup Lokal (Untuk Semua Anggota)

### 1. Clone Repositori & Masuk ke Branch Peran
```bash
git clone [https://github.com/](https://github.com/)<username-organisasi>/indoplate-sr-anpr.git
cd indoplate-sr-anpr

# Buat dan pindah ke branch sesuai peran masing-masing (contoh Anggota 2):
git checkout -b feat/yolo-detector origin/dev
```

### 2. Buat Virtual Environment & Install Dependencies
> **Syarat Wajib:** Gunakan **Python 3.10 atau 3.11** (hindari Python 3.13+ karena `paddlepaddle`, `onnxruntime`, dan `pyyaml` belum memiliki *prebuilt wheel* yang stabil).

```bash
# Windows (PowerShell):
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1

# Linux/macOS:
python3.11 -m venv venv
source venv/bin/activate

# Install seluruh library yang dibutuhkan:
pip install -r requirements.txt

### 3. Unduh Dataset & Bobot Model
* **Dataset Utama & Pasangan LR-HR:** Unduh dari Google Drive Tim `[Tautan_GDrive_Tim]` dan ekstrak ke dalam folder `data/processed_yolo/` dan `data/processed_sr/`.
* **Bobot Model Terlatih (`.onnx`):** Unduh dari menu **Releases** di halaman kanan repositori ini, lalu letakkan di `models/yolo/` dan `models/sr/`.
---

(Catatan: Jika menggunakan GPU NVIDIA lokal, instal onnxruntime-gpu dan paddlepaddle-gpu sesuai versi CUDA mesin masing-masing).

## Pembagian Tugas & Branch Git

| Peran | Tanggung Jawab Utama | Target Branch | Direktori Kerja |
| :--- | :--- | :--- | :--- |
| **Gerizt** | Dataset, Synthetic EV Strip, & Degradation LR-HR | `feat/data-pipeline` | `scripts/data_prep/` |
| **Ali** | Deteksi YOLOv8n (`plat_ice`/`plat_ev`) & Perspective Warp | `feat/yolo-detector` | `src/detector/`, `scripts/train/train_yolo.py` |
| **Abdan** | Pelatihan Model Super-Resolution & Evaluasi PSNR/SSIM | `feat/sr-module` | `src/super_resolution/`, `scripts/train/train_sr.py` |
| **Furqon** | Integrasi PaddleOCR, Regex TNKB, & Ablation Study CER | `feat/ocr-regex` | `src/ocr/`, `scripts/eval/eval_ocr_cer.py` |
| **Dani** | Integrasi Pipeline ONNX, Optimasi FPS, & Dashboard Demo | `feat/pipeline-ui` | `src/pipeline/`, `src/utils/`, `app.py` |

### Aturan Merge (Pull Request)
1. **Dilarang keras** melakukan `git push` langsung ke `main` atau `dev`.
2. Pastikan kode di dalam `src/` mematuhi format input/output pada *Interface Contract* (citra dalam format NumPy `uint8` **BGR**).
3. Ajukan **Pull Request (PR)** dari *branch* fitur masing-masing menuju `dev`.


## Jalankan di komputer masing-masing anggota:
git clone https://github.com/username-kamu/indoplate-sr-anpr.git
cd indoplate-sr-anpr

:: Buat branch sesuai peran (pilih salah satu sesuai tugas):
:: Anggota 1:
git checkout -b feat/data-pipeline origin/dev

:: Anggota 2:
git checkout -b feat/yolo-detector origin/dev

:: Anggota 3:
git checkout -b feat/sr-module origin/dev

:: Anggota 4:
git checkout -b feat/ocr-regex origin/dev
