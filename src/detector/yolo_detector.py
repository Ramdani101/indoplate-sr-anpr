import numpy as np

class PlateDetector:
    def __init__(self, model_path: str, conf_threshold: float = 0.5):
        pass

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Input: frame BGR (uint8)
        Output: List of dict -> [
            {
                "bbox": [x1, y1, x2, y2],
                "class_name": "plat_ev",      # "plat_ice" atau "plat_ev"
                "confidence": 0.92,
                "cropped_plate": np.ndarray   # Citra hasil crop & perspective warp (BGR, uint8)
            }
        ]
        """
        raise NotImplementedError
