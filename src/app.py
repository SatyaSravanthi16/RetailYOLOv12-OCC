from pathlib import Path
import streamlit as st
import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "weights" / "best.pt"
st.set_page_config(
    page_title="RetailYOLOv12-OCC",
    page_icon="🛒",
    layout="wide"
)

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))

st.title("🛒 RetailYOLOv12-OCC")
st.subheader("YOLOv12-Based Retail Product Detection")
st.write(
    "An occlusion-aware retail object detection system "
    "using CLAHE preprocessing and OAFusion."
)

with st.sidebar:
    st.header("Detection Settings")
    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.35,
        step=0.05
    )
    iou_threshold = st.slider(
        "IoU Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.70,
        step=0.05
    )
    st.write("Image size: 320 × 320")
    st.write("Model: YOLOv12n + OAFusion")

uploaded_file = st.file_uploader(
    "Upload a supermarket or retail shelf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    if st.button("Detect Products", type="primary"):
        if not MODEL_PATH.exists():
            st.error(f"Model checkpoint not found: {MODEL_PATH}")
            st.stop()

        with st.spinner("Loading model and detecting products..."):
            try:
                model = load_model()
                device = 0 if torch.cuda.is_available() else "cpu"

                results = model.predict(
                    source=np.array(image),
                    imgsz=320,
                    conf=confidence,
                    iou=iou_threshold,
                    device=device,
                    verbose=False
                )

                result = results[0]
                annotated = result.plot()
                annotated = annotated[:, :, ::-1]

                boxes = result.boxes
                count = len(boxes)

                with col2:
                    st.subheader("Detection Result")
                    st.image(
                        annotated,
                        use_container_width=True
                    )

                st.divider()
                st.subheader("Detection Summary")

                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("Detected Objects", count)
                metric2.metric(
                    "Average Confidence",
                    f"{float(boxes.conf.mean()):.2%}" if count else "0%"
                )
                metric3.metric(
                    "Device",
                    "GPU" if torch.cuda.is_available() else "CPU"
                )

                if count:
                    st.subheader("Individual Detection Details")
                    details = []
                    for i, box in enumerate(boxes):
                        details.append({
                            "Detection": i + 1,
                            "Class": model.names[int(box.cls.item())],
                            "Confidence": round(float(box.conf.item()), 4)
                        })

                    for d in details:
                        st.write(
                            f"{d['Detection']}. {d['Class']} - "
                            f"Confidence: {d['Confidence']}"
                        )
                else:
                    st.info("No objects detected. Try lowering the confidence threshold.")

                st.success("Detection completed successfully!")

            except Exception as e:
                st.error(f"Detection failed: {e}")

else:
    st.info("Upload an image to begin product detection.")

st.divider()
st.caption("RetailYOLOv12-OCC | Final Year Project")
