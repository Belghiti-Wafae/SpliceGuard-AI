import json
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.inference import predict_arrays
from src.model import SplicingDetector
from src.utils import get_device

st.set_page_config(page_title="Image Splicing Detector", layout="wide")
st.title("Détection de falsification — Image Splicing")
st.write("Classification binaire et localisation indicative de la région falsifiée.")

DEVICE = get_device()
MODEL_PATH = ROOT / "models" / "best_model.pth"
THR_PATH = ROOT / "results" / "thresholds.json"
thr = json.loads(THR_PATH.read_text()) if THR_PATH.exists() else {"cls_thr": 0.5, "seg_thr": 0.5}


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    model = SplicingDetector(pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    return model.eval()


uploaded = st.file_uploader("Importer une image", type=["jpg", "jpeg", "png", "tif", "tiff"])
if uploaded:
    arr = np.array(Image.open(uploaded).convert("RGB"))
    st.image(arr, caption="Image importée", use_container_width=True)
    if st.button("Analyser"):
        model = load_model()
        if model is None:
            st.error("Modèle absent. Entraîner le modèle dans le notebook 04.")
        else:
            # même prétraitement que l'entraînement (src.preprocessing.rgb_to_array)
            probs, maps = predict_arrays(model, [arr], DEVICE)
            prob = float(probs[0])
            mask = cv2.resize((maps[0] >= thr["seg_thr"]).astype(np.uint8),
                              (arr.shape[1], arr.shape[0]), interpolation=cv2.INTER_NEAREST)
            overlay = arr.copy()
            red = np.zeros_like(overlay)
            red[:, :, 0] = 255
            overlay = np.where(mask[:, :, None] > 0, (.55 * overlay + .45 * red).astype(np.uint8), overlay)
            c1, c2 = st.columns(2)
            c1.metric("Probabilité splicing", f"{prob:.1%}")
            c2.metric("Décision", "Falsifiée" if prob >= thr["cls_thr"] else "Authentique")
            st.image(overlay, caption="Superposition du masque prédit", use_container_width=True)
            st.caption(f"Seuils (calibrés sur la validation) : classification {thr['cls_thr']:.2f}, "
                       f"segmentation {thr['seg_thr']:.2f}. Estimation du modèle, pas une preuve médico-légale.")
