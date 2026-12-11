"""Modul Super-Resolution untuk crop plat TNKB.

Interface Contract: input dan output berupa NumPy uint8 BGR, bentuk (H, W, 3).

Uji cepat dari terminal (dari root repo):
    python src/super_resolution/sr_enhancer.py plat_uji.png hasil.png
"""
import sys

import cv2
import numpy as np
import onnxruntime as ort


class PlateSuperResolution:
    def __init__(self, model_path: str, scale: int = 4, device: str = "cpu",
                 conditional: bool = False, min_width: int = 150):
        providers = ["CPUExecutionProvider"]
        if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        self.model_path = model_path
        self.scale = scale
        self.conditional = conditional
        self.min_width = min_width
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def enhance(self, cropped_plate: np.ndarray) -> np.ndarray:
        """Naikkan resolusi crop plat (H, W, 3) -> (H*scale, W*scale, 3)."""
        if cropped_plate is None or cropped_plate.size == 0:
            return cropped_plate
        if (cropped_plate.dtype != np.uint8 or cropped_plate.ndim != 3
                or cropped_plate.shape[2] != 3):
            raise ValueError("Input harus NumPy uint8 BGR berbentuk (H, W, 3)")
        # Conditional SR: plat yang sudah cukup lebar dikembalikan apa adanya.
        if self.conditional and cropped_plate.shape[1] >= self.min_width:
            return cropped_plate
        x = cropped_plate.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        y = self.session.run(None, {self.input_name: x})[0][0]
        return (y.clip(0, 1).transpose(1, 2, 0) * 255).round().astype(np.uint8)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Pemakaian: python sr_enhancer.py masuk.png keluar.png")
    img = cv2.imread(sys.argv[1])
    sr = PlateSuperResolution("models/sr/best_sr_x4.onnx", scale=4)
    out = sr.enhance(img)
    cv2.imwrite(sys.argv[2], out)
    print(f"{img.shape} -> {out.shape}")