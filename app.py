import time
import tempfile
from datetime import datetime
import cv2
import pandas as pd
import streamlit as st

from src.pipeline.anpr_pipeline import ANPRPipeline
from src.utils.visualizer import draw_detections

st.set_page_config(
    page_title="IndoPlate-SR | Real-Time ANPR & EV Classification",
    layout="wide",
)

st.title("IndoPlate-SR: Real-Time ANPR & EV Classification")

@st.cache_resource
def load_pipeline():
    return ANPRPipeline("configs/pipeline_config.yaml")

pipeline = load_pipeline()

if "logs" not in st.session_state:
    st.session_state.logs = []

# Sidebar controls
st.sidebar.header("Stream Settings")
source_type = st.sidebar.radio("Input Source", ["Upload Video", "Webcam (Index 0)"])
run_stream = st.sidebar.toggle("Start Processing", value=False)
if st.sidebar.button("Clear Detection Logs"):
    st.session_state.logs = []

video_path = None
if source_type == "Upload Video":
    uploaded = st.sidebar.file_uploader("Upload MP4 / AVI", type=["mp4", "avi", "mov"])
    if uploaded is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tfile:
            tfile.write(uploaded.read())
            video_path = tfile.name

# Main layout: Video feed on left, 3-box SR comparison on right[cite: 1]
col_main, col_side = st.columns([2, 1])

with col_main:
    st.subheader("Live Detection Stream")
    frame_placeholder = st.empty()
    metric_cols = st.columns(4)
    fps_metric = metric_cols[0].empty()
    det_metric = metric_cols[1].empty()
    sr_metric = metric_cols[2].empty()
    ocr_metric = metric_cols[3].empty()

with col_side:
    st.subheader("Super-Resolution Comparison")
    st.caption("1. Raw Crop | 2. Bicubic Upscale | 3. SR Output")
    raw_box = st.empty()
    bicubic_box = st.empty()
    sr_box = st.empty()

st.divider()
st.subheader("Detection History Log")
log_placeholder = st.empty()

def render_logs():
    if st.session_state.logs:
        df = pd.DataFrame(st.session_state.logs)
        log_placeholder.dataframe(df, use_container_width=True)
    else:
        log_placeholder.info("No vehicles detected yet.")

render_logs()

if run_stream:
    if source_type == "Upload Video" and not video_path:
        st.warning("Please upload a video file first.")
    else:
        cap = cv2.VideoCapture(0 if source_type == "Webcam (Index 0)" else video_path)
        if not cap.isOpened():
            st.error("Failed to open video source. Check webcam index or upload a video file.")
        else:
            frame_idx = 0
            last_ui_update = 0.0

            while cap.isOpened() and run_stream:
                t_loop_start = time.perf_counter()
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                results, metrics = pipeline.process_frame(frame)

                # Downscale display frame to max 720px wide and send as JPEG (10x faster than 1080p PNG)
                h, w = frame.shape[:2]
                if w > 720:
                    scale = 720.0 / w
                    disp_frame = cv2.resize(frame, (720, int(h * scale)), interpolation=cv2.INTER_AREA)
                    # Scale bboxes for preview drawing
                    scaled_results = []
                    for r in results:
                        r_copy = r.copy()
                        r_copy["bbox"] = [int(c * scale) for c in r["bbox"]]
                        scaled_results.append(r_copy)
                else:
                    disp_frame = frame
                    scaled_results = results

                annotated = draw_detections(disp_frame, scaled_results, metrics["fps"])
                frame_placeholder.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    channels="RGB",
                    output_format="JPEG",
                    use_container_width=True,
                )

                # Throttle secondary widgets (metrics, 3-box crops, dataframe) to max ~4 updates/sec
                now = time.perf_counter()
                if now - last_ui_update >= 0.25:
                    last_ui_update = now
                    fps_metric.metric("Pipeline FPS", f"{metrics['fps']}")
                    det_metric.metric("YOLO (ms)", f"{metrics['det_ms']}")
                    sr_metric.metric("SR (ms)", f"{metrics['sr_ms']}")
                    ocr_metric.metric("OCR (ms)", f"{metrics['ocr_ms']}")

                    if results:
                        latest = results[0]
                        raw_box.image(
                            cv2.cvtColor(latest["raw_crop"], cv2.COLOR_BGR2RGB),
                            caption="1. Raw Crop",
                            output_format="JPEG",
                            use_container_width=True,
                        )
                        bicubic_box.image(
                            cv2.cvtColor(latest["bicubic_crop"], cv2.COLOR_BGR2RGB),
                            caption="2. Bicubic Upscale",
                            output_format="JPEG",
                            use_container_width=True,
                        )
                        sr_box.image(
                            cv2.cvtColor(latest["sr_crop"], cv2.COLOR_BGR2RGB),
                            caption="3. SR Output",
                            output_format="JPEG",
                            use_container_width=True,
                        )

                        st.session_state.logs.insert(0, {
                            "Timestamp": datetime.now().strftime("%H:%M:%S"),
                            "Plate Number": latest["cleaned_text"],
                            "Type": "EV (Electric)" if latest["class_name"] == "plat_ev" else "ICE (Conventional)",
                            "Det Conf": round(latest["det_confidence"], 2),
                            "OCR Conf": round(latest["ocr_confidence"], 2),
                        })
                        st.session_state.logs = st.session_state.logs[:50]
                        render_logs()

            cap.release()
