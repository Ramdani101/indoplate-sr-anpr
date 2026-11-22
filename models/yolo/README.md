# Modul Detektor Plat Nomor (YOLOv8n)

Dokumentasi artefak model untuk modul deteksi objek dan klasifikasi kendaraan listrik:
- **Penanggung Jawab:** Anggota 2 (*Object Detection & Geometric Preprocessing Engineer*)
- **Format Model Terlatih:**
  - `best.pt`: PyTorch checkpoint hasil transfer learning YOLOv8n.
  - `best_yolo.onnx`: Bobot model hasil ekspor ONNX (opset 17, simplified) untuk *real-time inference* via ONNX Runtime.

---

## 1. Pemetaan Kelas (*Class Mapping*)
Model mendeteksi 2 kelas plat nomor:
- `0`: `plat_ice` (Plat kendaraan bermotor konvensional)
- `1`: `plat_ev` (Plat kendaraan listrik dengan aksen strip biru)

---

## 2. Cara Menjalankan Pelatihan
Buka dan jalankan Jupyter Notebook dari root repositori:
```bash
jupyter notebook scripts/train/train_yolo.ipynb
```
Atau jalankan via VS Code / Jupyter Lab / Google Colab secara interaktif. Notebook mencakup alur lengkap:
- Pengecekan CUDA GPU & environment.
- Pelatihan transfer learning YOLOv8n dengan augmentasi terkalibrasi strip EV.
- Evaluasi metrik (mAP@50 target > 0.90).
- Visualisasi kurva pelatihan & confusion matrix.
- Ekspor otomatis ke format ONNX (`models/yolo/best_yolo.onnx`).
