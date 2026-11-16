import cv2
import numpy as np

# BGR color definitions
COLOR_MAP = {
    "plat_ice": (0, 200, 0),    # Green for conventional vehicles[cite: 1]
    "plat_ev": (255, 120, 0),   # Blue for electric vehicles[cite: 1]
}

def draw_detections(frame: np.ndarray, results: list[dict], fps: float) -> np.ndarray:
    annotated = frame.copy()

    for item in results:
        x1, y1, x2, y2 = item["bbox"]
        cls_name = item["class_name"]
        plate_text = item["cleaned_text"]
        det_conf = item["det_confidence"]

        color = COLOR_MAP.get(cls_name, (0, 255, 255))
        tag = "EV" if cls_name == "plat_ev" else "ICE"
        label = f"[{tag}] {plate_text} ({det_conf:.2f})"

        # Bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated, (x1, max(0, y1 - th - 10)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 3, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

    # FPS overlay at top-left
    cv2.putText(
        annotated,
        f"FPS: {fps:.1f}",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
    )
    return annotated
