import os
from pathlib import Path
import tempfile

import pandas as pd
from PIL import Image
import streamlit as st
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"
SAMPLE_IMAGE_PATH = BASE_DIR / "test_images" / "China_Drone_000008.jpg"

DAMAGE_NAMES = {
    0: "Longitudinal Crack",
    1: "Transverse Crack",
    2: "Alligator Crack",
    3: "Pothole",
    4: "Repair",
}


def get_severity(confidence: float) -> str:
    """Return a confidence-based severity tier."""
    if confidence >= 0.70:
        return "High"
    if confidence >= 0.40:
        return "Medium"
    return "Low"


def get_recommendation(severity: str) -> str:
    """Return a maintenance recommendation matching the severity tier."""
    if severity == "High":
        return "Priority inspection is recommended. Schedule maintenance as soon as possible."
    if severity == "Medium":
        return "Schedule maintenance and monitor the damaged area for further deterioration."
    return "Monitor the area and perform maintenance if damage increases."


def extract_detections(result, model_names: dict) -> list[dict]:
    """Extract structured detection records from a single Ultralytics YOLO result."""
    detections: list[dict] = []
    if result.boxes is None or len(result.boxes) == 0:
        return detections

    boxes = result.boxes
    for i in range(len(boxes)):
        class_id = int(boxes.cls[i].item())
        confidence = float(boxes.conf[i].item())
        damage_type = DAMAGE_NAMES.get(class_id, model_names.get(class_id, "Unknown"))
        severity = get_severity(confidence)
        recommendation = get_recommendation(severity)
        detections.append(
            {
                "Damage Type": damage_type,
                "Confidence": confidence,
                "Severity": severity,
                "Maintenance Recommendation": recommendation,
            }
        )
    return detections


@st.cache_resource
def load_yolo_model():
    """Load the trained YOLO road damage model."""
    return YOLO(MODEL_PATH)


def main() -> None:
    st.set_page_config(
        page_title="Smart Road Damage Detection",
        page_icon="🛣️",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        .main-title { font-size: 42px; font-weight: 700; text-align: center; margin-bottom: 5px; }
        .subtitle { font-size: 19px; text-align: center; color: #666; margin-bottom: 20px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="main-title">🛣️ Smart Road Damage Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">AI-powered road damage detection using Ultralytics YOLO</div>', unsafe_allow_html=True)

    try:
        model = load_yolo_model()
    except Exception as exc:
        st.error("❌ Unable to load the YOLO model.")
        st.error(str(exc))
        st.stop()

    with st.sidebar:
        st.header("⚙️ Detection Settings")
        conf_threshold = st.slider("Confidence Threshold", 0.10, 0.90, 0.20, 0.05)
        use_sample = st.checkbox(
            "Use Built-in Sample Road Image",
            value=False,
            disabled=not SAMPLE_IMAGE_PATH.exists(),
        )
        st.divider()
        st.markdown("**Model:** YOLO (`best.pt`)")
        st.markdown("**Input Size:** 640 × 640")
        st.markdown("**Classes:** D00, D10, D20, D40, D43")

    st.subheader("📤 Upload Road Image")
    uploaded_file = st.file_uploader(
        "Upload a clear road image to detect possible road damage.",
        type=["jpg", "jpeg", "png"],
    )

    image: Image.Image | None = None
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
    elif use_sample and SAMPLE_IMAGE_PATH.exists():
        image = Image.open(SAMPLE_IMAGE_PATH).convert("RGB")

    if image is not None:
        col_orig, col_det = st.columns(2)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
            image.save(temp_file.name)
            temp_image_path = temp_file.name

        try:
            with st.spinner("🔍 Detecting road damage..."):
                results = model.predict(
                    source=temp_image_path,
                    conf=conf_threshold,
                    imgsz=640,
                    verbose=False,
                )
        finally:
            if os.path.exists(temp_image_path):
                os.remove(temp_image_path)

        result = results[0]
        # Ultralytics plot() returns BGR numpy array; convert to RGB for Streamlit display.
        annotated_image = result.plot()[:, :, ::-1]

        with col_orig:
            st.subheader("🖼️ Input Road Image")
            st.image(image, caption="Uploaded / Sample Road Image", use_container_width=True)

        with col_det:
            st.subheader("🎯 Detection Visualization")
            st.image(annotated_image, caption="Detected Road Damage", use_container_width=True)

        st.subheader("📊 Detection Results")
        detections = extract_detections(result, model.names)

        if detections:
            st.success(f"✅ {len(detections)} damage detection(s) found.")
            df = pd.DataFrame(detections)
            display_df = df.copy()
            display_df["Confidence"] = (display_df["Confidence"] * 100).round(2).astype(str) + "%"
            st.dataframe(display_df, use_container_width=True, hide_index=True)

            damage_counts = df["Damage Type"].value_counts().reset_index()
            damage_counts.columns = ["Damage Type", "Number of Detections"]
            st.subheader("📈 Damage Type Summary")
            st.dataframe(damage_counts, use_container_width=True, hide_index=True)
        else:
            st.warning("⚠️ No road damage was detected at the current confidence threshold.")

    st.divider()
    st.caption("AI-Based Smart Road Damage Detection | YOLO Road Damage Model")


if __name__ == "__main__":
    main()
