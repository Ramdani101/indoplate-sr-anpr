import numpy as np

class PlateDetector:
    def __init__(self, model_path: str, conf_threshold: float = 0.5):
        self.model_path = model_path
        self.conf_threshold = conf_threshold

    def detect(self, frame: np.ndarray) -> list[dict]:
        # TODO (Anggota 2): Replace mock box with actual YOLOv8n/11n ONNX inference
        h, w, _ = frame.shape
        x1, y1 = int(w * 0.35), int(h * 0.45)
        x2, y2 = int(w * 0.65), int(h * 0.55)

        cropped = frame[y1:y2, x1:x2].copy()
        if cropped.size == 0:
            return []

        return [
            {
                "bbox": [x1, y1, x2, y2],
                "class_name": "plat_ev",  # Toggle to "plat_ice" to test colors
                "confidence": 0.94,
                "cropped_plate": cropped,
            }
        ]
