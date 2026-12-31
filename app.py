"""Streamlit interface for the trained MNIST digit classifier."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from model import predict_digit

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "mnist_cnn.keras"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"
MATRIX_PATH = ROOT / "artifacts" / "confusion_matrix.npy"

st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="✍️")
st.title("✍️ Handwritten Character Recognition")
st.caption("CodeAlpha Machine Learning Internship | CNN + MNIST")
st.info("This version recognizes handwritten digits 0–9. The CodeAlpha task lists MNIST for digits and EMNIST for broader character recognition.")

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python train.py` first from the project folder.")
    st.stop()

@st.cache_resource
def load_model(path):
    return tf.keras.models.load_model(path)

model = load_model(str(MODEL_PATH))
st.subheader("Upload one handwritten digit")
uploaded = st.file_uploader("Choose a PNG or JPG image", type=["png", "jpg", "jpeg"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", width=260)
    try:
        result = predict_digit(model, image)
        a, b = st.columns(2)
        a.metric("Predicted digit", str(result["digit"]))
        b.metric("Confidence", f"{result['confidence']:.1%}")
        st.markdown("#### Probability by digit")
        st.bar_chart(pd.DataFrame({"Probability": result["probabilities"]},
                                  index=[str(i) for i in range(10)]))
    except ValueError as exc:
        st.error(str(exc))

st.divider()
st.subheader("Model evaluation")
if METRICS_PATH.exists():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    st.metric("MNIST test accuracy", f"{metrics['test_accuracy']:.2%}")
    st.caption(f"Training epochs: {metrics['epochs']}; batch size: {metrics['batch_size']}")
    if MATRIX_PATH.exists():
        matrix = np.load(MATRIX_PATH)
        st.dataframe(pd.DataFrame(matrix, index=[f"Actual {i}" for i in range(10)],
                                  columns=[f"Predicted {i}" for i in range(10)]),
                     use_container_width=True)
else:
    st.warning("Metrics will appear after training.")
st.caption("Confidence is not a guarantee of correctness. Results may vary for images unlike MNIST.")
