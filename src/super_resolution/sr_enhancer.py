import numpy as np

class PlateSuperResolution:
    def __init__(self, model_path: str, scale: int = 4):
        pass

    def enhance(self, cropped_plate: np.ndarray) -> np.ndarray:
        """
        Input: cropped_plate BGR (uint8)
        Output: enhanced_plate BGR (uint8) dengan resolusi scale * dimensi awal
        """
        raise NotImplementedError
