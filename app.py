"""Streamlit app: upload a chest X-ray -> disease prediction + lung-region colour map.

Run:  streamlit run app.py
"""
import os
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from dataset import load_config
from model import load_model
from gradcam import Explainer
from colorize import LungSegmenter, analyze

st.set_page_config(page_title="Lung Disease Detection", page_icon="🫁", layout="wide")
cfg = load_config("config.yaml")


@st.cache_resource(show_spinner="Loading models...")
def load_models(ckpt_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_model(ckpt_path, device)
    explainer = Explainer(model, ckpt["classes"], ckpt["image_size"], device)
    segmenter = LungSegmenter(cfg.get("lung_mask_threshold", 0.5), device)
    return explainer, segmenter, ckpt


st.title("Detection and Localization of Lung Diseases in Chest X-rays")
st.caption("DenseNet121 classifier · Grad-CAM localization · TorchXRayVision lung segmentation")
st.warning("**This is a student research project, NOT a medical diagnosis.** "
           "Results must not be used for clinical decisions. Always consult a qualified physician.")

if not os.path.exists(cfg["checkpoint"]):
    st.error(f"Model checkpoint not found at `{cfg['checkpoint']}`. Train the model (see README) and place "
             "`best_model.pth` in `checkpoints/`.")
    st.stop()

explainer, segmenter, ckpt = load_models(cfg["checkpoint"])
with st.sidebar:
    st.header("Model")
    st.write(f"Classes: {', '.join(ckpt['classes'])}")
    if "val_f1" in ckpt:
        st.write(f"Validation macro-F1: **{ckpt['val_f1']:.3f}** (epoch {ckpt.get('epoch', '?')})")
    st.header("Colour thresholds")
    st.write(f"🔴 Diseased: Grad-CAM ≥ {cfg['red_threshold']}")
    st.write(f"🟡 Possibly diseased: {cfg['yellow_threshold']} – {cfg['red_threshold']}")
    st.write(f"🟢 Healthy: < {cfg['yellow_threshold']}")
    st.caption("Grad-CAM is normalized 0–1 inside the lungs only. If the prediction is Normal or "
               f"P(disease) = 1 − P(Normal) < {cfg['disease_prob_threshold']}, the whole lung is green.")

uploaded = st.file_uploader("Upload a chest X-ray (PNG / JPG)", type=["png", "jpg", "jpeg"])
if uploaded is None:
    st.info("Upload a frontal (PA/AP) chest X-ray to begin.")
    st.stop()

gray = np.array(Image.open(uploaded).convert("L"))
with st.spinner("Analyzing..."):
    probs, colored, info = analyze(gray, explainer, segmenter, cfg)

classes = ckpt["classes"]
pred = info["prediction"]
conf = float(probs[classes.index(pred)])

if pred == cfg.get("normal_class", "Normal"):
    st.success(f"### Prediction: {pred}  ({conf:.1%})")
else:
    st.error(f"### Prediction: {pred}  ({conf:.1%})")
st.write(f"Probability of any disease (1 − P(Normal)): **{info['disease_prob']:.1%}**")
if info["warning"]:
    st.warning("⚠️ " + info["warning"])

col1, col2 = st.columns(2)
with col1:
    st.subheader("Original X-ray")
    st.image(gray, width="stretch", clamp=True)
with col2:
    st.subheader("Lung regions")
    st.image(colored, width="stretch")
    fr = info["fractions"]
    st.caption(f"Lung area — 🔴 {fr['red']:.0%} · 🟡 {fr['yellow']:.0%} · 🟢 {fr['green']:.0%}")

st.subheader("Class probabilities")
df = pd.DataFrame({"Class": classes, "Probability": probs.astype(float)}).sort_values("Probability", ascending=False)
for _, row in df.iterrows():
    st.write(f"{row.Class}: **{row.Probability:.1%}**")
    st.progress(float(row.Probability))
