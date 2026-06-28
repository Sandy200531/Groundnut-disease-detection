"""
============================================================
  GROUNDNUT DISEASE DETECTION - STREAMLIT WEB APP
============================================================
Run:  streamlit run app.py
"""

import os
import json
import time
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title = "Groundnut Disease Detector",
    page_icon  = "🌿",
    layout     = "centered",
)

MODEL_PATH       = "outputs/best_model.keras"
CLASS_NAMES_PATH = "outputs/class_names.json"
IMG_SIZE         = (224, 224)
CONFIDENCE_THRESH = 0.60

# ── Disease info dictionary ──────────────────
DISEASE_INFO = {
    "Healthy": {
        "color": "#27ae60",
        "desc" : "The leaf shows no visible signs of disease. Ensure continued proper irrigation and pest management.",
        "action": "No action needed. Maintain regular monitoring.",
    },
    "Leaf Spot": {
        "color": "#2980b9",
        "desc" : "Caused by *Cercospora arachidicola*. Circular spots with yellow halos appear on the upper surface.",
        "action": "Apply fungicide (Mancozeb or Chlorothalonil). Remove heavily infected leaves.",
    },
    "Rust": {
        "color": "#e67e22",
        "desc" : "Caused by *Puccinia arachidis*. Orange-brown powdery pustules appear on the lower leaf surface.",
        "action": "Apply Triadimefon or Tebuconazole-based fungicide. Avoid overhead irrigation.",
    },
    "Early Leaf Blight": {
        "color": "#c0392b",
        "desc" : "Caused by *Cercospora arachidicola*. Dark brown spots with yellow halos; leads to premature defoliation.",
        "action": "Apply Carbendazim + Mancozeb mix. Practice crop rotation to break disease cycle.",
    },
}


# ─────────────────────────────────────────────
#  MODEL LOADER (cached so it's loaded once)
# ─────────────────────────────────────────────
@st.cache_resource
def load_resources():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_NAMES_PATH) as f:
        class_names = json.load(f)
    return model, class_names


# ─────────────────────────────────────────────
#  PREDICTION LOGIC
# ─────────────────────────────────────────────
def predict(pil_image: Image.Image, model, class_names: list) -> dict:
    img  = ImageOps.fit(pil_image.convert("RGB"), IMG_SIZE, Image.LANCZOS)
    arr  = np.array(img, dtype="float32") / 255.0
    arr  = np.expand_dims(arr, axis=0)

    probs      = model.predict(arr, verbose=0)[0]
    class_idx  = int(np.argmax(probs))
    label      = class_names[class_idx]
    confidence = float(probs[class_idx])

    return {
        "label"      : label,
        "confidence" : confidence,
        "probs"      : dict(zip(class_names, probs.tolist())),
    }


# ─────────────────────────────────────────────
#  UI
# ─────────────────────────────────────────────
def main():
    st.title("🌿 Groundnut Disease Detection")
    st.markdown("Upload a groundnut leaf image to diagnose its health using a Deep CNN model.")

    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown(
            "This app uses a **Deep Convolutional Neural Network (DCNN)** trained on "
            "groundnut / peanut leaf images to classify diseases.\n\n"
            "**Classes:**\n"
        )
        for cls in DISEASE_INFO:
            st.markdown(f"- {cls}")
        st.markdown("---")
        st.markdown("**Tech stack:** Python · TensorFlow · Keras · OpenCV · Streamlit")

    # Upload widget
    uploaded = st.file_uploader(
        "📁 Upload leaf image (JPG / PNG)",
        type=["jpg", "jpeg", "png"],
        help="Ideally a clear, well-lit close-up of a single leaf.",
    )

    if uploaded is not None:
        image = Image.open(uploaded)
        col1, col2 = st.columns([1, 1])

        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)

        # Load model and predict
        with st.spinner("🔍 Analysing leaf …"):
            try:
                model, class_names = load_resources()
            except Exception as e:
                st.error(f"❌ Could not load model: {e}\n\nMake sure `{MODEL_PATH}` exists.")
                return

            t0     = time.perf_counter()
            result = predict(image, model, class_names)
            t1     = time.perf_counter()

        label      = result["label"]
        confidence = result["confidence"]
        probs      = result["probs"]
        info       = DISEASE_INFO.get(label, {})
        color      = info.get("color", "#888")

        with col2:
            # ── Prediction badge ───────────────────────
            low_conf_warn = " ⚠️ Low confidence" if confidence < CONFIDENCE_THRESH else ""
            st.markdown(
                f"""
                <div style='background:{color};padding:18px;border-radius:10px;text-align:center'>
                  <h2 style='color:white;margin:0'>{label}</h2>
                  <p style='color:white;font-size:18px;margin:4px 0'>
                    {confidence*100:.1f}% confident{low_conf_warn}
                  </p>
                  <p style='color:rgba(255,255,255,0.7);font-size:13px'>
                    Inference time: {(t1-t0)*1000:.0f} ms
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### All class probabilities")
            for cls, prob in sorted(probs.items(), key=lambda x: -x[1]):
                c = DISEASE_INFO.get(cls, {}).get("color", "#888")
                st.markdown(
                    f"<div style='display:flex;align-items:center;margin-bottom:6px'>"
                    f"  <span style='width:170px;font-size:13px'>{cls}</span>"
                    f"  <div style='flex:1;background:#eee;border-radius:4px;height:16px'>"
                    f"    <div style='width:{prob*100:.0f}%;background:{c};height:100%;border-radius:4px'></div>"
                    f"  </div>"
                    f"  <span style='width:50px;text-align:right;font-size:13px'>{prob*100:.1f}%</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        # ── Disease information card ───────────────
        if info:
            st.markdown("---")
            st.markdown(f"### 🔬 About *{label}*")
            st.info(info.get("desc", ""))
            st.markdown(f"**✅ Recommended Action:** {info.get('action', '')}")

        if confidence < CONFIDENCE_THRESH:
            st.warning(
                "⚠️ The model is not very confident about this prediction. "
                "Please try a clearer, well-lit close-up photo of the leaf."
            )


if __name__ == "__main__":
    main()
