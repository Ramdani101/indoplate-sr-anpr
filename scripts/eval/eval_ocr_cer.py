import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# Pastikan root proyek terbaca agar import dari src.ocr berjalan lancar
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ocr import PlateOCR


def levenshtein_distance(s1: str, s2: str) -> int:
    """Menghitung jarak edit karakter (substitusi, delesi, insersi) antar dua string."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def compute_cer(ground_truth: str, prediction: str) -> float:
    """
    Menghitung Character Error Rate (CER) = Levenshtein(pred, gt) / len(gt).
    Spasi dinormalisasi agar perbandingan adil antara teks mentah dan terformat.
    """
    gt_norm = " ".join(ground_truth.upper().split())
    pred_norm = " ".join(prediction.upper().split())

    if not gt_norm:
        return 0.0 if not pred_norm else 1.0

    distance = levenshtein_distance(gt_norm, pred_norm)
    return round(distance / len(gt_norm), 4)


def _create_synthetic_pair(plate_text: str) -> tuple[np.ndarray, np.ndarray]:
    """Membuat pasangan citra simulasi LR (buram) dan HR (tajam) untuk uji mandiri."""
    hr_img = np.zeros((110, 420, 3), dtype=np.uint8)
    cv2.putText(
        hr_img, plate_text, (25, 72),
        cv2.FONT_HERSHEY_SIMPLEX, 1.9, (255, 255, 255), 5
    )
    # Simulasi degradasi Low-Resolution (downscale + blur)
    small = cv2.resize(hr_img, (105, 28), interpolation=cv2.INTER_AREA)
    lr_img = cv2.GaussianBlur(small, (3, 3), 0)
    return lr_img, hr_img


def run_evaluation(csv_path: str | None = None, output_csv: str = "data/cer_ablation_results.csv"):
    ocr_engine = PlateOCR()
    records = []

    if csv_path and Path(csv_path).exists():
        df_input = pd.read_csv(csv_path)
        for _, row in df_input.iterrows():
            gt = str(row["ground_truth"]).strip()
            lr_img = cv2.imread(str(row["lr_image_path"]))
            sr_path = row.get("sr_image_path", "")
            sr_img = cv2.imread(str(sr_path)) if pd.notna(sr_path) and str(sr_path).strip() else None
            records.append((gt, lr_img, sr_img))
    else:
        print("[INFO] Dataset uji CSV belum tersedia. Menjalankan simulasi uji mandiri...")
        sample_plates = ["B 1234 EV", "L 5678 AB", "D 9012 XYZ", "N 3456 KL", "H 7890 CD"]
        for plate in sample_plates:
            lr_img, hr_img = _create_synthetic_pair(plate)
            records.append((plate, lr_img, hr_img))

    rows = []
    for gt, lr_img, sr_img in records:
        lr_raw, lr_clean, lr_conf = ocr_engine.read_plate(lr_img)
        row_data = {
            "ground_truth": gt,
            "lr_raw_pred": lr_raw,
            "lr_regex_pred": lr_clean,
            "cer_lr_raw": compute_cer(gt, lr_raw),
            "cer_lr_regex": compute_cer(gt, lr_clean),
            "lr_conf": lr_conf,
        }

        if sr_img is not None:
            sr_raw, sr_clean, sr_conf = ocr_engine.read_plate(sr_img)
            row_data.update({
                "sr_raw_pred": sr_raw,
                "sr_regex_pred": sr_clean,
                "cer_sr_raw": compute_cer(gt, sr_raw),
                "cer_sr_regex": compute_cer(gt, sr_clean),
                "sr_conf": sr_conf,
            })

        rows.append(row_data)

    df_res = pd.DataFrame(rows)
    print("\n=== HASIL EVALUASI CHARACTER ERROR RATE (CER) ===")
    print(df_res.to_string(index=False))

    print("\n=== RATA-RATA CER (SEMAKIN RENDAH SEMAKIN AKURAT) ===")
    print(f"1. Tanpa SR (Raw OCR)        : {df_res['cer_lr_raw'].mean():.4f}")
    print(f"2. Tanpa SR + Regex TNKB     : {df_res['cer_lr_regex'].mean():.4f}")
    if "cer_sr_raw" in df_res.columns:
        print(f"3. Dengan SR (Raw OCR)       : {df_res['cer_sr_raw'].mean():.4f}")
        print(f"4. Dengan SR + Regex TNKB    : {df_res['cer_sr_regex'].mean():.4f}")

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(out_path, index=False)
    print(f"\n[SELESAI] Laporan detail disimpan ke: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluasi CER Modul OCR & Regex TNKB")
    parser.add_argument("--csv", type=str, default=None, help="Path file CSV ground truth uji")
    parser.add_argument("--out", type=str, default="data/cer_ablation_results.csv", help="Path output CSV hasil evaluasi")
    args = parser.parse_args()
    run_evaluation(csv_path=args.csv, output_csv=args.out)