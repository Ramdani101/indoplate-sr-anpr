#!/usr/bin/env python3
"""
Skrip Pelatihan Model Deteksi Plat Nomor (YOLOv8n)
Peran: Anggota 2 - Object Detection & Geometric Preprocessing Engineer
Proyek: IndoPlate-SR (ANPR Super-Resolution & Klasifikasi Kendaraan Listrik)

Fitur:
1. Pelatihan YOLOv8n dengan transfer learning pada dataset 2-kelas ('plat_ice' & 'plat_ev').
2. Konfigurasi hiperparameter dan augmentasi warna terkalibrasi untuk strip biru EV.
3. Evaluasi metrik validasi (mAP@50, mAP@50-95, Precision, Recall per kelas).
4. Otomatisasi ekspor bobot terbaik ke format ONNX (opset 17, simplified) untuk ONNX Runtime.
5. Penyimpanan artefak otomatis ke direktori target: models/yolo/best_yolo.onnx.
"""

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path
import yaml

# Konfigurasi Logger
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("TrainYOLO")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pelatihan YOLOv8n untuk Deteksi Plat Nomor & Klasifikasi EV/ICE"
    )

    # Dataset & Arsitektur Model
    parser.add_argument(
        "--data",
        type=str,
        default="configs/dataset_plate.yaml",
        help="Path ke file konfigurasi dataset YAML (default: configs/dataset_plate.yaml)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Bobot awal YOLOv8 (default: yolov8n.pt untuk transfer learning)",
    )

    # Hiperparameter Pelatihan
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Jumlah epoch pelatihan (default: 100)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Ukuran batch size (default: 16)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Resolusi dimensi input gambar (default: 640)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Device komputasi: '0' / 'cuda' untuk GPU NVIDIA, atau 'cpu' (default: auto)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Jumlah worker dataloader (default: 4)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=25,
        help="Patience epoch untuk Early Stopping (default: 25)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed untuk reproduktifitas (default: 42)",
    )

    # Direktori Output & Ekspor
    parser.add_argument(
        "--project",
        type=str,
        default="runs/detect",
        help="Direktori penyimpanan run experiment Ultralytics (default: runs/detect)",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="indoplate_yolov8n",
        help="Nama eksperimen (default: indoplate_yolov8n)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/yolo",
        help="Direktori tujuan penyimpanan artefak akhir tim (default: models/yolo)",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Lewati ekspor otomatis ke format ONNX setelah pelatihan",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="Versi opset ONNX untuk kompatibilitas ONNX Runtime (default: 17)",
    )

    return parser.parse_args()


def validate_environment(data_yaml_path: str, device: str):
    """Validasi pustaka dependensi, keberadaan dataset, dan kesiapan GPU."""
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as e:
        logger.error(
            "Pustaka utama belum terinstal! Silakan jalankan: pip install -r requirements.txt"
        )
        logger.error(f"Detail error: {e}")
        sys.exit(1)

    # Deteksi hardware
    if not device:
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"Hardware GPU terdeteksi: {gpu_name} (CUDA Execution)")
            selected_device = "0"
        else:
            logger.warning("GPU CUDA tidak ditemukan. Pelatihan akan berjalan di CPU.")
            selected_device = "cpu"
    else:
        selected_device = device

    # Validasi file YAML dataset
    data_path = Path(data_yaml_path)
    if not data_path.exists():
        logger.error(f"File konfigurasi dataset tidak ditemukan pada: {data_path.resolve()}")
        logger.error(
            "Pastikan Anggota 1 telah menyerahkan dataset atau gunakan configs/dataset_plate.yaml."
        )
        sys.exit(1)

    with open(data_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    logger.info(f"Konfigurasi dataset termuat dari: {data_yaml_path}")
    logger.info(f"Target Kelas Deteksi: {data_cfg.get('names', {})}")

    return YOLO, selected_device


def train_yolo(args):
    """Fungsi utama pipeline pelatihan YOLOv8n."""
    YOLO, device = validate_environment(args.data, args.device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("   MEMULAI PELATIHAN DETEKTOR PLAT NOMOR (YOLOv8n)   ")
    logger.info("=" * 60)
    logger.info(f"Base Model    : {args.model}")
    logger.info(f"Dataset YAML  : {args.data}")
    logger.info(f"Epochs        : {args.epochs}")
    logger.info(f"Batch Size    : {args.batch}")
    logger.info(f"Input Size    : {args.imgsz}x{args.imgsz}")
    logger.info(f"Target Device : {device}")
    logger.info(f"Random Seed   : {args.seed}")
    logger.info("-" * 60)

    # Inisialisasi model
    model = YOLO(args.model)

    # Eksekusi pelatihan
    # Catatan: Hiperparameter augmentasi warna (hsv_h) diatur konservatif (0.015)
    # agar tidak mengubah persepsi warna strip biru plat EV menjadi warna lain.
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        workers=args.workers,
        patience=args.patience,
        seed=args.seed,
        project=args.project,
        name=args.name,
        exist_ok=True,
        # Augmentasi Terkalibrasi
        hsv_h=0.015,    # Jitter Hue minimal agar strip biru EV tidak terdistorsi
        hsv_s=0.5,      # Variasi saturasi untuk adaptasi siang/malam
        hsv_v=0.4,      # Variasi kecerahan (value)
        degrees=10.0,   # Rotasi ringan untuk mendukung variasi sudut kemiringan plat
        translate=0.1,  # Translasi horizontal & vertikal
        scale=0.5,      # Variasi skala objek (jarak dekat hingga sedang)
        mosaic=1.0,     # Mosaic augmentation untuk generalisasi konteks
        save=True,
        save_period=-1, # Hanya simpan checkpoint best & last untuk efisiensi disk
        plots=True,
    )

    # Path checkpoint terbaik dari run eksperimen
    train_save_dir = Path(model.trainer.save_dir)
    best_pt_path = train_save_dir / "weights" / "best.pt"

    if not best_pt_path.exists():
        logger.error(f"Checkpoint terbaik tidak ditemukan di: {best_pt_path}")
        return

    logger.info(f"Pelatihan selesai! Checkpoint terbaik tersimpan di: {best_pt_path}")

    # Salin best.pt ke models/yolo/
    dest_best_pt = output_dir / "best.pt"
    shutil.copy2(best_pt_path, dest_best_pt)
    logger.info(f"Bobot terbaik disalin ke direktori tim: {dest_best_pt.resolve()}")

    # Validasi Model Terbaik pada Validation Set
    logger.info("=" * 60)
    logger.info("   EVALUASI MODEL TERBAIK (VALIDATION SET)   ")
    logger.info("=" * 60)
    best_model = YOLO(str(dest_best_pt))
    val_metrics = best_model.val(data=args.data, split="val", imgsz=args.imgsz, device=device)

    # Ekstraksi dan Log Metrik Utama
    map50 = val_metrics.box.map50
    map50_95 = val_metrics.box.map
    precision = val_metrics.box.mp
    recall = val_metrics.box.mr

    logger.info(f"mAP@50        : {map50:.4f} (Target Proyek: > 0.9000)")
    logger.info(f"mAP@50-95     : {map50_95:.4f}")
    logger.info(f"Mean Precision: {precision:.4f}")
    logger.info(f"Mean Recall   : {recall:.4f}")

    if map50 >= 0.90:
        logger.info("[SUKSES] Target metrik mAP@50 (>90%) berhasil terpenuhi!")
    else:
        logger.warning(
            "[PERHATIAN] mAP@50 berada di bawah target 90%. "
            "Pertimbangkan penambahan data augmentasi atau fine-tuning epoch."
        )

    # Ekspor ke ONNX untuk Integrasi Sistem (Anggota 5)
    if not args.no_export:
        logger.info("=" * 60)
        logger.info("   EKSPOR MODEL KE FORMAT ONNX (OPSET 17)   ")
        logger.info("=" * 60)

        onnx_exported_path = best_model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            simplify=True,
            dynamic=False,
        )

        dest_best_onnx = output_dir / "best_yolo.onnx"
        shutil.copy2(onnx_exported_path, dest_best_onnx)
        logger.info(f"Model ONNX siap diintegrasikan: {dest_best_onnx.resolve()}")

        # Verifikasi integritas model ONNX
        try:
            import onnx
            onnx_model = onnx.load(str(dest_best_onnx))
            onnx.checker.check_model(onnx_model)
            logger.info("Verifikasi ONNX: Model valid dan kompatibel dengan ONNX Runtime.")
        except ImportError:
            logger.info("Pustaka 'onnx' tidak terinstal, lewati verifikasi formal graph.")
        except Exception as e:
            logger.warning(f"Peringatan verifikasi ONNX: {e}")

    logger.info("=" * 60)
    logger.info("Handoff Anggota 2 Siap:")
    logger.info(f"1. PyTorch Weights : {dest_best_pt}")
    if not args.no_export:
        logger.info(f"2. ONNX Model      : {output_dir / 'best_yolo.onnx'}")
    logger.info(f"3. Riwayat Grafik  : {train_save_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    cli_args = parse_args()
    train_yolo(cli_args)
