from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import List, Tuple, Optional

import streamlit as st
from PIL import Image
import numpy as np
import cv2
from ultralytics import YOLO


st.set_page_config(
    page_title="AI Object Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


APP_NAME = "AI Object Detection System"

# Absolute path so model loading doesn't depend on the terminal's working
# directory when "streamlit run" was launched from.
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "yolov8n.pt"

MODEL_DOWNLOAD_URL = (
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
)

MIN_VALID_MODEL_BYTES = 1_000_000

SUPPORTED_FORMATS = ["jpg", "jpeg", "png", "webp"]


def download_model(dest: Path) -> None:
    """Download yolov8n.pt directly if the ultralytics auto-download fails."""
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".part")

    urllib.request.urlretrieve(MODEL_DOWNLOAD_URL, tmp_path)

    if tmp_path.stat().st_size < MIN_VALID_MODEL_BYTES:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded file is only {tmp_path.stat().st_size} bytes — "
            "the download was incomplete or blocked."
        )

    tmp_path.replace(dest)


@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    """Load the YOLO model once, re-downloading if the file is missing or corrupt."""
    model_file = Path(model_path)

    needs_download = (
        not model_file.exists() or model_file.stat().st_size < MIN_VALID_MODEL_BYTES
    )

    if needs_download:
        if model_file.exists():
            model_file.unlink()

        try:
            return YOLO(str(model_file))
        except Exception:
            download_model(model_file)
            return YOLO(str(model_file))

    return YOLO(str(model_file))


try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error(
        "**Could not load the YOLOv8 model.**\n\n"
        f"Tried to load: `{MODEL_PATH}`\n\n"
        f"**Error:** {exc}\n\n"
        "Most common causes:\n"
        "- No internet connection on first run (the model file, ~6 MB, "
        "downloads automatically the first time you start the app)\n"
        "- A firewall/VPN blocking GitHub downloads\n"
        "- A previous download was interrupted, leaving a corrupted file "
        "in `models/yolov8n.pt` (delete that file and restart the app to "
        "retry)\n\n"
        "You can also download the file manually from "
        "[Ultralytics' releases](https://github.com/ultralytics/assets/releases) "
        "and place it at:\n"
        f"`{MODEL_PATH}`"
    )
    with st.expander("Full technical error"):
        st.code(traceback.format_exc())
    st.stop()


def load_image(image_file) -> np.ndarray:
    """Convert uploaded file to OpenCV image."""
    image = Image.open(image_file).convert("RGB")
    return np.array(image)


def resize_image(image: np.ndarray, width: int = 800) -> np.ndarray:
    """Resize image while maintaining aspect ratio."""
    h, w = image.shape[:2]
    ratio = width / w
    new_size = (width, int(h * ratio))
    return cv2.resize(image, new_size)


def is_valid_file(filename: str) -> bool:
    """Check supported file formats."""
    ext = filename.split(".")[-1].lower()
    return ext in SUPPORTED_FORMATS


def run_detection(image: np.ndarray, conf: float):
    """Run YOLO detection on image."""
    results = model.predict(image, conf=conf, verbose=False)
    return results[0]


st.sidebar.title("⚙️ Settings Panel")
st.sidebar.markdown("Configure your detection system below:")

confidence_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.4,
    step=0.05,
)

show_labels = st.sidebar.checkbox("Show Labels", value=True)
show_confidence = st.sidebar.checkbox("Show Confidence", value=True)

st.sidebar.divider()

app_mode = st.sidebar.selectbox(
    "Select Mode", ["Image Detection", "Video Detection", "Webcam Live"]
)

st.sidebar.divider()

st.sidebar.success("✅ YOLOv8 model loaded and ready")
st.sidebar.info("YOLOv8 + Streamlit AI Detection System")
st.sidebar.markdown("---")
st.sidebar.caption("👨‍💻 Developed by **Shakeel Ahmad** (AI Engineer)")


st.title("🔍 AI Object Detection & Tracking System")
st.caption("Built for CodeAlpha Internship by **Shakeel Ahmad (AI Engineer)**")


def image_uploader():
    uploaded_file = st.file_uploader("Upload an Image", type=SUPPORTED_FORMATS)
    return uploaded_file


def video_uploader():
    uploaded_file = st.file_uploader("Upload a Video", type=["mp4", "avi", "mov"])
    return uploaded_file


def display_image_results(image, results):
    annotated_frame = results.plot(labels=show_labels, conf=show_confidence)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📷 Original Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("🎯 Detected Output")
        st.image(annotated_frame, use_container_width=True)

    num_detections = len(results.boxes) if results.boxes is not None else 0
    st.metric("Objects Detected", num_detections)


def image_detection_mode():
    st.header("🖼️ Image Detection Mode")

    uploaded_file = image_uploader()

    if uploaded_file is not None:
        if not is_valid_file(uploaded_file.name):
            st.error("Unsupported file format!")
            return

        try:
            image = load_image(uploaded_file)
            image = resize_image(image)
        except Exception as exc:
            st.error(f"Could not read this image file: {exc}")
            return

        st.success("Image loaded successfully!")

        if st.button("🚀 Run Detection"):
            with st.spinner("Detecting objects..."):
                try:
                    results = run_detection(image, confidence_threshold)
                    display_image_results(image, results)
                except Exception as exc:
                    st.error(f"Detection failed: {exc}")
                    with st.expander("Full technical error"):
                        st.code(traceback.format_exc())


def process_video(video_path: str):
    """Run YOLO detection on video file."""
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        st.error("Could not open the uploaded video file.")
        return

    stframe = st.empty()
    fps_display = st.empty()

    fps_list: List[float] = []
    avg_fps = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()

        results = model.predict(frame, conf=confidence_threshold, verbose=False)[0]
        annotated_frame = results.plot(labels=show_labels, conf=show_confidence)

        end_time = time.time()

        elapsed = end_time - start_time
        if elapsed > 0:
            fps_list.append(1 / elapsed)

        if fps_list:
            avg_fps = sum(fps_list) / len(fps_list)
            fps_display.metric("Average FPS", f"{avg_fps:.2f}")

        stframe.image(annotated_frame, channels="BGR", use_container_width=True)

    cap.release()

    st.success(f"Video processing completed! Avg FPS: {avg_fps:.2f}")


def video_detection_mode():
    st.header("🎥 Video Detection Mode")

    uploaded_file = video_uploader()

    if uploaded_file is not None:
        temp_dir = BASE_DIR / "outputs"
        temp_dir.mkdir(parents=True, exist_ok=True)
        file_path = temp_dir / "temp_video.mp4"

        with open(file_path, "wb") as f:
            f.write(uploaded_file.read())

        st.success("Video uploaded successfully!")

        if st.button("🚀 Start Processing Video"):
            with st.spinner("Processing video..."):
                try:
                    process_video(str(file_path))
                except Exception as exc:
                    st.error(f"Video processing failed: {exc}")
                    with st.expander("Full technical error"):
                        st.code(traceback.format_exc())


def webcam_mode():
    st.header("📡 Webcam Live Detection")

    run = st.checkbox("Start Webcam")

    FRAME_WINDOW = st.image([])

    if run:
        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            st.error(
                "Camera not accessible. Check that no other app is using it "
                "and that this browser/app has camera permission."
            )
            return

        try:
            while run:
                ret, frame = camera.read()
                if not ret:
                    st.error("Camera not accessible")
                    break

                results = model.predict(frame, conf=confidence_threshold, verbose=False)[0]
                annotated_frame = results.plot(labels=show_labels, conf=show_confidence)

                FRAME_WINDOW.image(
                    annotated_frame, channels="BGR", use_container_width=True
                )
        finally:
            camera.release()


def main():
    st.sidebar.title("🚀 Navigation")

    menu = st.sidebar.radio(
        "Go to", ["Home", "Image Detection", "Video Detection", "Webcam Live"]
    )

    if menu == "Home":
        st.markdown(
            f"""
            ## 👋 Welcome to {APP_NAME}

            This is a **Professional AI Object Detection System** built using:

            - 🔥 YOLOv8 (Ultralytics)
            - 🎯 OpenCV
            - 🌐 Streamlit
            - 🧠 Deep Learning Models

            ### Features:
            - Image Object Detection
            - Video Processing
            - Real-time Webcam Detection
            - Adjustable Confidence Threshold
            - Fast GPU/CPU inference support

            ---
            ### 🎓 CodeAlpha Internship Project
            This project demonstrates real-world AI/Computer Vision skills suitable for professional portfolio and CV.

            ---
            👨‍💻 **Project by:** Shakeel Ahmad (AI Engineer)
            """
        )

    elif menu == "Image Detection":
        image_detection_mode()
    elif menu == "Video Detection":
        video_detection_mode()
    elif menu == "Webcam Live":
        webcam_mode()


def footer():
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center;'>
        🚀 Built with ❤️ using Streamlit + YOLOv8 <br>
        👨‍💻 Project by <b>Shakeel Ahmad (AI Engineer)</b> <br>
        CodeAlpha Internship Project | AI Engineering Track
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
    footer()