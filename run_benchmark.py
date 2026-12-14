import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.pipeline.anpr_pipeline import ANPRPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Headless Performance & Latency Benchmark for IndoPlate-SR"
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="video/ujicoba2.mp4",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/pipeline_config.yaml",
        help="configs/pipeline_config.yaml",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=300,
        help="Maksimum jumlah frame video yang diuji (default: 300)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Jumlah frame warm-up awal yang tidak dihitung ke statistik (default: 5)",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="logs/benchmark_results.csv",
        help="Path file CSV output untuk menyimpan metrik detail per frame",
    )
    return parser.parse_args()


def load_frames(source_path: Path, max_frames: int) -> list[tuple[str, np.ndarray]]:
    """Membaca daftar frame dari file video atau folder gambar."""
    frames: list[tuple[str, np.ndarray]] = []

    if source_path.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        image_files = sorted(
            [p for p in source_path.iterdir() if p.suffix.lower() in exts]
        )[:max_frames]
        for img_path in image_files:
            img = cv2.imread(str(img_path))
            if img is not None:
                frames.append((img_path.name, img))
    elif source_path.is_file():
        cap = cv2.VideoCapture(str(source_path))
        if not cap.isOpened():
            raise RuntimeError(f"Gagal membuka video: {source_path}")
        idx = 0
        while cap.isOpened() and idx < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append((f"frame_{idx:05d}", frame))
            idx += 1
        cap.release()
    else:
        raise FileNotFoundError(f"Source tidak ditemukan: {source_path}")

    return frames


def summarize_metric(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    arr = np.array(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 2),
        "median": round(float(np.median(arr)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "min": round(float(np.min(arr)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def main() -> None:
    args = parse_args()
    source_path = Path(args.source)

    print(f"[1/4] Memuat pipeline dari '{args.config}'...")
    pipeline = ANPRPipeline(args.config)

    print(f"[2/4] Membaca frame dari '{source_path}'...")
    frames = load_frames(source_path, args.max_frames)
    if not frames:
        raise RuntimeError("Tidak ada frame valid yang berhasil dibaca.")
    print(f"      Total frame siap diuji: {len(frames)} (warm-up: {args.warmup} frame)")

    # Warm-up stage (menginisialisasi cache ONNX Runtime & PaddleOCR)
    warmup_count = min(args.warmup, len(frames))
    if warmup_count > 0:
        print(f"[3/4] Menjalankan {warmup_count} frame warm-up...")
        for i in range(warmup_count):
            pipeline.process_frame(frames[i][1])

    print("[4/4] Menjalankan benchmark utama...")
    records = []
    det_times, sr_times, ocr_times, total_times = [], [], [], []
    detected_frames = 0
    readable_plates = 0

    t_bench_start = time.perf_counter()
    for frame_id, frame in frames:
        outputs, metrics = pipeline.process_frame(frame)

        det_ms = float(metrics["det_ms"])
        sr_ms = float(metrics["sr_ms"])
        ocr_ms = float(metrics["ocr_ms"])
        total_ms = float(metrics["total_ms"])

        det_times.append(det_ms)
        sr_times.append(sr_ms)
        ocr_times.append(ocr_ms)
        total_times.append(total_ms)

        if outputs:
            detected_frames += 1
        valid_texts = [o["cleaned_text"] for o in outputs if o.get("cleaned_text")]
        if valid_texts:
            readable_plates += len(valid_texts)

        records.append({
            "frame_id": frame_id,
            "num_detections": len(outputs),
            "plates": ";".join(valid_texts),
            "classes": ";".join(o["class_name"] for o in outputs),
            "det_ms": det_ms,
            "sr_ms": sr_ms,
            "ocr_ms": ocr_ms,
            "total_ms": total_ms,
            "instant_fps": metrics["fps"],
        })

    wall_elapsed = time.perf_counter() - t_bench_start
    effective_fps = len(frames) / wall_elapsed if wall_elapsed > 0 else 0.0

    # Simpan log detail ke CSV
    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    det_stats = summarize_metric(det_times)
    sr_stats = summarize_metric(sr_times)
    ocr_stats = summarize_metric(ocr_times)
    tot_stats = summarize_metric(total_times)

    print("\n" + "=" * 62)
    print(f" HASIL BENCHMARK INDOPLATE-SR ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})")
    print("=" * 62)
    print(f" Source              : {source_path}")
    print(f" Total Frame Diuji   : {len(frames)} frame")
    print(f" Frame Terdeteksi    : {detected_frames}/{len(frames)} ({detected_frames/len(frames)*100:.1f}%)")
    print(f" Total Plat Terbaca  : {readable_plates} plat")
    print(f" Effective FPS       : {effective_fps:.2f} FPS (Total waktu: {wall_elapsed:.2f}s)")
    print("-" * 62)
    print(f" {'Tahap':<16} | {'Mean (ms)':>10} | {'Median':>9} | {'P95 (ms)':>9} | {'Max (ms)':>9}")
    print("-" * 62)
    print(f" {'1. YOLO Detect':<16} | {det_stats['mean']:>10.2f} | {det_stats['median']:>9.2f} | {det_stats['p95']:>9.2f} | {det_stats['max']:>9.2f}")
    print(f" {'2. Super-Res':<16} | {sr_stats['mean']:>10.2f} | {sr_stats['median']:>9.2f} | {sr_stats['p95']:>9.2f} | {sr_stats['max']:>9.2f}")
    print(f" {'3. PaddleOCR':<16} | {ocr_stats['mean']:>10.2f} | {ocr_stats['median']:>9.2f} | {ocr_stats['p95']:>9.2f} | {ocr_stats['max']:>9.2f}")
    print("-" * 62)
    print(f" {'TOTAL PIPELINE':<16} | {tot_stats['mean']:>10.2f} | {tot_stats['median']:>9.2f} | {tot_stats['p95']:>9.2f} | {tot_stats['max']:>9.2f}")
    print("=" * 62)
    print(f" Detail per frame disimpan ke: {out_csv}\n")


if __name__ == "__main__":
    main()
