import time
import cv2
import yaml
import numpy as np

from src.detector.yolo_detector import PlateDetector
from src.super_resolution.sr_enhancer import PlateSuperResolution
from src.ocr.paddle_reader import PlateOCR

class ANPRPipeline:
    def __init__(self, config_path: str = "configs/pipeline_config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        det_cfg = self.cfg["detector"]
        sr_cfg = self.cfg["super_resolution"]

        self.detector = PlateDetector(
            model_path=det_cfg["model_path"],
            conf_threshold=det_cfg["conf_threshold"],
            iou_threshold=det_cfg.get("iou_threshold", 0.45),
            input_size=tuple(det_cfg.get("input_size", [640, 640])),
            crop_padding_ratio=det_cfg.get("crop_padding_ratio", 0.05),
            classes=det_cfg.get("classes", {0: "plat_ice", 1: "plat_ev"}),
            enable_perspective_warp=det_cfg.get("enable_perspective_warp", True),
        )
        self.sr_enabled = sr_cfg["enabled"]
        self.scale_factor = sr_cfg["scale_factor"]
        self.cond_sr = sr_cfg["conditional_sr"]["enabled"]
        self.min_width = sr_cfg["conditional_sr"]["min_width_threshold"]

        self.sr_model = PlateSuperResolution(
            model_path=sr_cfg["model_path"],
            scale=self.scale_factor,
            conditional=self.cond_sr,
            min_width=self.min_width,
        )
        self.ocr = PlateOCR()

    def process_frame(self, frame: np.ndarray) -> tuple[list[dict], dict]:
        t0 = time.perf_counter()
        detections = self.detector.detect(frame)
        t_det = (time.perf_counter() - t0) * 1000

        t_sr_total = 0.0
        t_ocr_total = 0.0
        outputs = []

        for det in detections:
            raw_crop = det["cropped_plate"]
            h, w = raw_crop.shape[:2]

            if w > 140:
                scale_norm = 120.0 / w
                raw_crop = cv2.resize(raw_crop, (120, max(24, int(h * scale_norm))), interpolation=cv2.INTER_AREA)
                h, w = raw_crop.shape[:2]

            # Generate Bicubic upscale baseline for visual comparison panel[cite: 1]
            bicubic_crop = cv2.resize(
                raw_crop,
                (w * self.scale_factor, h * self.scale_factor),
                interpolation=cv2.INTER_CUBIC,
            )

            # Super-Resolution stage[cite: 1]
            t1 = time.perf_counter()
            run_sr = self.sr_enabled and (not self.cond_sr or w < self.min_width)
            sr_crop = self.sr_model.enhance(raw_crop) if run_sr else bicubic_crop
            t_sr_total += (time.perf_counter() - t1) * 1000

            # OCR stage[cite: 1]
            t2 = time.perf_counter()
            raw_text, cleaned_text, ocr_conf = self.ocr.read_plate(sr_crop)
            t_ocr_total += (time.perf_counter() - t2) * 1000

            outputs.append({
                "bbox": det["bbox"],
                "class_name": det["class_name"],
                "det_confidence": det["confidence"],
                "raw_text": raw_text,
                "cleaned_text": cleaned_text,
                "ocr_confidence": ocr_conf,
                "raw_crop": raw_crop,
                "bicubic_crop": bicubic_crop,
                "sr_crop": sr_crop,
            })

        total_ms = (time.perf_counter() - t0) * 1000
        metrics = {
            "det_ms": round(t_det, 2),
            "sr_ms": round(t_sr_total, 2),
            "ocr_ms": round(t_ocr_total, 2),
            "total_ms": round(total_ms, 2),
            "fps": round(1000.0 / total_ms, 1) if total_ms > 0 else 0.0,
        }
        return outputs, metrics
