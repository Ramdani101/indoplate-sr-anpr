"""Modul Super-Resolution untuk crop plat TNKB.

Interface Contract: input dan output berupa NumPy uint8 BGR, bentuk (H, W, 3).

Mendukung dua jenis model ONNX:
  - model lama (1 input "input"): bicubic dihitung di dalam model (lambat di CPU).
  - model "fast" (2 input "input" dan "base"): bicubic dihitung di sini dengan cv2.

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
        self.input_names = [i.name for i in self.session.get_inputs()]

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
                str(model_path), sess_options=sess_opts, providers=providers
            )

    def enhance(self, cropped_plate: np.ndarray) -> np.ndarray:
        """Naikkan resolusi crop plat (H, W, 3) -> (H*scale, W*scale, 3)."""
        if cropped_plate is None or cropped_plate.size == 0:
            return cropped_plate
        if (cropped_plate.dtype != np.uint8 or cropped_plate.ndim != 3
                or cropped_plate.shape[2] != 3):
            raise ValueError("Input harus NumPy uint8 BGR berbentuk (H, W, 3)")
        h, w = cropped_plate.shape[:2]
        # Conditional SR: plat yang sudah cukup lebar tetap dibesarkan dengan bicubic
        # supaya ukuran keluaran selalu H*scale x W*scale (dimensi konsisten).
        if self.conditional and w >= self.min_width:
            return cv2.resize(cropped_plate, (w * self.scale, h * self.scale),
                              interpolation=cv2.INTER_CUBIC)
        img = cropped_plate.astype(np.float32) / 255.0
        x = img.transpose(2, 0, 1)[None]
        if len(self.input_names) == 2:  # model fast: bicubic dihitung di luar model
            base = cv2.resize(img, (w * self.scale, h * self.scale),
                              interpolation=cv2.INTER_CUBIC)
            feed = {self.input_names[0]: x,
                    self.input_names[1]: base.transpose(2, 0, 1)[None]}
        else:
            feed = {self.input_names[0]: x}
        y = self.session.run(None, feed)[0][0]
        return (y.clip(0, 1).transpose(1, 2, 0) * 255).round().astype(np.uint8)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Pemakaian: python sr_enhancer.py masuk.png keluar.png")
    img = cv2.imread(sys.argv[1])
    sr = PlateSuperResolution("models/sr/best_sr_x4.onnx", scale=4)
    out = sr.enhance(img)
    cv2.imwrite(sys.argv[2], out)
    print(f"{img.shape} -> {out.shape}")
