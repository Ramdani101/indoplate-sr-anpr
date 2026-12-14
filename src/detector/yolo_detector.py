import cv2
import numpy as np
import onnxruntime as ort

from src.detector.perspective_warp import crop_and_warp_plate


class PlateDetector:
    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.50,
        iou_threshold: float = 0.45,
        input_size: tuple[int, int] = (640, 640),
        crop_padding_ratio: float = 0.05,
        classes: dict[int, str] | None = None,
        enable_perspective_warp: bool = True,
    ):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = tuple(input_size)
        self.crop_padding_ratio = crop_padding_ratio
        self.classes = classes or {0: "plat_ice", 1: "plat_ev"}
        self.enable_perspective_warp = enable_perspective_warp

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

        # Auto-read input shape from ONNX if specified statically (e.g., [1, 3, 640, 640])
        in_shape = self.session.get_inputs()[0].shape
        if isinstance(in_shape[2], int) and isinstance(in_shape[3], int):
            self.input_size = (in_shape[3], in_shape[2])  # (W, H)

    def _letterbox(self, image: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
        """Resize image with unchanged aspect ratio using padding (standard YOLO preprocessing)."""
        target_w, target_h = self.input_size
        h, w = image.shape[:2]
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_w = (target_w - new_w) // 2
        pad_h = (target_h - new_h) // 2

        canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        canvas[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized
        return canvas, scale, (pad_w, pad_h)

    def detect(self, frame: np.ndarray) -> list[dict]:
        if frame is None or frame.size == 0:
            return []

        orig_h, orig_w = frame.shape[:2]
        padded, scale, (pad_w, pad_h) = self._letterbox(frame)

        # BGR -> RGB, HWC -> CHW, normalize [0, 1]
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]

        outputs = self.session.run(None, {self.input_name: blob})[0]

        # Handle YOLOv8/v11 output (1, 4+C, N) -> transpose to (N, 4+C)
        preds = np.squeeze(outputs, axis=0)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]

        class_ids = np.argmax(class_scores, axis=1)
        confidences = np.max(class_scores, axis=1)

        mask = confidences >= self.conf_threshold
        boxes_xywh = boxes_xywh[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        if len(confidences) == 0:
            return []

        # Convert center (cx, cy, w, h) in letterbox space back to original frame (x1, y1, w, h)
        nms_boxes = []
        raw_xyxy = []
        for cx, cy, bw, bh in boxes_xywh:
            x1 = (cx - bw / 2.0 - pad_w) / scale
            y1 = (cy - bh / 2.0 - pad_h) / scale
            x2 = (cx + bw / 2.0 - pad_w) / scale
            y2 = (cy + bh / 2.0 - pad_h) / scale

            x1 = max(0, min(orig_w - 1, int(round(x1))))
            y1 = max(0, min(orig_h - 1, int(round(y1))))
            x2 = max(0, min(orig_w, int(round(x2))))
            y2 = max(0, min(orig_h, int(round(y2))))

            nms_boxes.append([x1, y1, max(1, x2 - x1), max(1, y2 - y1)])
            raw_xyxy.append((x1, y1, x2, y2))

        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            confidences.tolist(),
            self.conf_threshold,
            self.iou_threshold,
        )

        if len(indices) == 0:
            return []

        detections = []
        for idx in np.array(indices).flatten():
            x1, y1, x2, y2 = raw_xyxy[idx]
            bw, bh = x2 - x1, y2 - y1
            if bw <= 4 or bh <= 4:
                continue

            # Apply crop padding ratio (5% margin) and perspective warp for cleaner SR/OCR edges
            cropped = crop_and_warp_plate(
                frame,
                [x1, y1, x2, y2],
                pad_ratio=self.crop_padding_ratio,
                enable_warp=self.enable_perspective_warp,
            )
            if cropped.size == 0:
                continue

            cls_id = int(class_ids[idx])
            detections.append({
                "bbox": [x1, y1, x2, y2],
                "class_name": self.classes.get(cls_id, f"class_{cls_id}"),
                "confidence": round(float(confidences[idx]), 4),
                "cropped_plate": cropped,
            })

        return detections
