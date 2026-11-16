import numpy as np

class PlateOCR:
    def __init__(self):
        pass

    def read_plate(self, plate_img: np.ndarray) -> tuple[str, str, float]:
        """
        Input: plate_img BGR (uint8)
        Output: (raw_text, cleaned_text, ocr_confidence)
        """
        raise NotImplementedError
