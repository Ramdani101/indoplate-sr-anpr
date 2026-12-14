import cv2
import os
import re
import numpy as np

# Lewati pengecekan server online setiap kali dijalankan agar startup cepat
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from paddleocr import PaddleOCR
from src.ocr.tnkb_regex import clean_tnkb_text


class PlateOCR:
    def __init__(self):
        # Matikan MKL-DNN/oneDNN untuk menghindari bug PIR di PaddlePaddle 3.3.x Windows
        try:
            self.ocr = PaddleOCR(
                text_detection_model_name="PP-OCRv4_mobile_det",
                text_recognition_model_name="PP-OCRv4_mobile_rec",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                enable_mkldnn=False,
                cpu_threads=4,
                lang="en",
            )
        except TypeError:
            self.ocr = PaddleOCR(enable_mkldnn=False, lang="en")

    def read_plate(self, plate_img: np.ndarray) -> tuple[str, str, float]:
        """
        Interface Contract Anggota 4 -> Anggota 5:
        Input : plate_img (np.ndarray uint8 BGR)
        Output: (raw_text, cleaned_text, ocr_confidence)
        """
        if plate_img is None or plate_img.size == 0:
            return ("", "", 0.0)

        h, w = plate_img.shape[:2]
        if h > 96:
            scale = 96.0 / h
            plate_img = cv2.resize(plate_img, (max(32, int(w * scale)), 96), interpolation=cv2.INTER_AREA)

        results = self.ocr.predict(plate_img)
        if not results:
            return ("", "", 0.0)

        res = results[0]
        texts = res.get("rec_texts", []) if isinstance(res, dict) else getattr(res, "rec_texts", [])
        scores = res.get("rec_scores", []) if isinstance(res, dict) else getattr(res, "rec_scores", [])
        polys = res.get("rec_polys", []) if isinstance(res, dict) else getattr(res, "rec_polys", [])

        candidates = []
        for idx, text in enumerate(texts):
            token = str(text).strip()
            if not token:
                continue

            # Abaikan baris tanggal berlaku STNK (contoh: 08.28 atau 12-29)
            if re.match(r"^\d{2}[.\-/]\d{2}$", token):
                continue

            conf = float(scores[idx]) if idx < len(scores) else 0.0

            # Gunakan tinggi bounding box dan posisi horizontal untuk mengurutkan teks baris utama
            if idx < len(polys) and len(polys[idx]) >= 3:
                poly = polys[idx]
                box_height = float(abs(poly[2][1] - poly[0][1]))
                x_min = float(poly[0][0])
            else:
                box_height = 10.0
                x_min = float(idx * 10)

            candidates.append((box_height, x_min, token, conf))

        if not candidates:
            return ("", "", 0.0)

        # Filter hanya kotak teks dengan tinggi >= 60% dari karakter tertinggi (buang teks kecil)
        max_height = max(item[0] for item in candidates)
        main_line = [item for item in candidates if item[0] >= 0.6 * max_height]

        # Urutkan dari kiri ke kanan (x_min) lalu gabungkan menjadi satu string plat utuh
        main_line.sort(key=lambda item: item[1])
        raw_text = " ".join(item[2] for item in main_line)
        avg_conf = sum(item[3] for item in main_line) / len(main_line)

        cleaned_text = clean_tnkb_text(raw_text)
        return (raw_text, cleaned_text, round(float(avg_conf), 4))
