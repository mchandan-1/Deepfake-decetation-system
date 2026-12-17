import streamlit as st
import pandas as pd
from PIL import Image
from pathlib import Path
import tempfile
from config import UPLOAD_DIR, OUTPUT_DIR, CHECKPOINT_PATH
from database.db_manager import initialize_db, save_detection, get_history
from reports.report_generator import create_pdf_report

st.set_page_config(page_title="Deepfake Detection System", page_icon="🛡️", layout="wide")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
initialize_db()

st.title("🛡️ AI-Powered Deepfake Detection System")
st.caption("Image and video authenticity screening using a trained EfficientNet-B0 model")
st.warning("Research prototype: predictions are estimates, not forensic proof. The model must be trained and independently evaluated before use.")

if not CHECKPOINT_PATH.exists():
    st.error("No trained model checkpoint is installed yet.")
    st.markdown("""
    **To activate detection:**
    1. Prepare the dataset in `data/train`, `data/val`, and `data/test`.
    2. Run `python -m models.train --epochs 10 --pretrained`.
    3. Restart this app.

    See the README for dataset setup and training instructions.
    """)
    st.stop()

tab_image, tab_video, tab_history, tab_about = st.tabs(["🖼️ Image Detection", "🎬 Video Detection", "📊 History", "ℹ️ About"])

with tab_image:
    st.subheader("Analyze an image")
    uploaded = st.file_uploader("Upload JPG, JPEG or PNG", type=["jpg", "jpeg", "png"], key="img")
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)
        if st.button("Analyze image", type="primary"):
            with st.spinner("Analyzing image..."):
                from detection.image_detector import ImageDeepfakeDetector
                detector = ImageDeepfakeDetector()
                result = detector.predict(image)
                save_detection(uploaded.name, "image", result)
                st.session_state["last_image_result"] = result
                st.session_state["last_image_name"] = uploaded.name
        result = st.session_state.get("last_image_result")
        if result and st.session_state.get("last_image_name") == uploaded.name:
            c1, c2, c3 = st.columns(3)
            c1.metric("Prediction", result["label"])
            c2.metric("Fake probability", f"{result['fake_probability']:.1%}")
            c3.metric("Real probability", f"{result['real_probability']:.1%}")
            st.progress(result["fake_probability"], text="Estimated fake probability")
            st.info(result["note"])
            st.caption(f"Face detected: {'Yes' if result['face_detected'] else 'No, full image analyzed'}")
            if st.button("Generate image report"):
                pdf = create_pdf_report(uploaded.name, "Image", result)
                st.download_button("Download PDF report", pdf, file_name="deepfake_image_report.pdf", mime="application/pdf")
            try:
                from models.gradcam import make_gradcam
                if st.checkbox("Show Grad-CAM explanation"):
                    detector = ImageDeepfakeDetector()
                    st.image(make_gradcam(detector.model, image), caption="Grad-CAM attention visualization. This is not a pixel-level proof of manipulation.")
            except Exception as exc:
                st.caption(f"Grad-CAM could not be generated: {exc}")

with tab_video:
    st.subheader("Analyze a video")
    video = st.file_uploader("Upload MP4, MOV or AVI", type=["mp4", "mov", "avi"], key="vid")
    if video and st.button("Analyze video", type="primary"):
        suffix = Path(video.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video.getbuffer())
            temp_path = tmp.name
        try:
            with st.spinner("Extracting and analyzing sampled frames..."):
                from detection.video_detector import VideoDeepfakeDetector
                result = VideoDeepfakeDetector().predict(temp_path)
                save_detection(video.name, "video", result)
                st.session_state["last_video_result"] = result
                st.session_state["last_video_name"] = video.name
        except Exception as exc:
            st.error(str(exc))
        finally:
            Path(temp_path).unlink(missing_ok=True)
    result = st.session_state.get("last_video_result")
    if result and st.session_state.get("last_video_name") == (video.name if video else None):
        c1, c2, c3 = st.columns(3)
        c1.metric("Prediction", result["label"])
        c2.metric("Fake probability", f"{result['fake_probability']:.1%}")
        c3.metric("Frames analyzed", result["frames_analyzed"])
        st.progress(result["fake_probability"], text="Average sampled-frame fake probability")
        frame_df = pd.DataFrame([{
            "Frame": r["frame_number"],
            "Time (s)": r["timestamp_seconds"],
            "Fake probability": r["fake_probability"],
            "Prediction": r["label"]
        } for r in result["frame_results"]])
        st.dataframe(frame_df, use_container_width=True)
        st.info(result["note"])
        pdf = create_pdf_report(video.name, "Video", result)
        st.download_button("Download video PDF report", pdf, file_name="deepfake_video_report.pdf", mime="application/pdf")

with tab_history:
    st.subheader("Recent detection history")
    history = get_history()
    if history:
        st.dataframe(pd.DataFrame(history, columns=["ID","Filename","Type","Prediction","Fake probability","Real probability","Created at"]), use_container_width=True)
    else:
        st.info("No detections recorded yet.")

with tab_about:
    st.markdown("""
    ### Project scope
    - Image classification with EfficientNet-B0 transfer learning.
    - Video frame sampling and aggregation of frame predictions.
    - SQLite detection history and PDF report generation.
    - Grad-CAM visualization for model interpretability.

    ### Current limitations
    - No audio deepfake detection.
    - No temporal neural network; video result aggregates sampled frames.
    - Haar face detection is a lightweight baseline.
    - The system can fail on unseen generators, heavy compression, non-face content or distribution shifts.
    """)
