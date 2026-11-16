import cv2
import numpy as np

class PlateSuperResolution:
    def __init__(self, model_path: str, scale: int = 4):
        self.model_path = model_path
        self.scale = scale

    def enhance(self, cropped_plate: np.ndarray) -> np.ndarray:
        # TODO (Anggota 3): Replace Bicubic fallback with actual SR ONNX model
        h, w = cropped_plate.shape[:2]
        return cv2.resize(
            cropped_plate,
            (w * self.scale, h * self.scale),
            interpolation=cv2.INTER_CUBIC,
        )
