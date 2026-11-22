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
Jalankan skrip dari root repositori:
```bash
python scripts/train/train_yolo.py --data configs/dataset_plate.yaml --epochs 100 --batch 16 --imgsz 640
```

Parameter opsional:
- `--device 0` (menggunakan GPU 0) atau `--device cpu`
- `--no-export` (jika tidak ingin mengekspor ONNX secara otomatis)
- `--patience 25` (patience untuk early stopping)
