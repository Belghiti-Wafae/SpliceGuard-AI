from pathlib import Path
import sys
import numpy as np
import cv2
import streamlit as st
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.model import SplicingDetector

st.set_page_config(page_title="Image Splicing Detector",layout="wide")
st.title("Détection de falsification — Image Splicing")
st.write("Classification binaire et localisation indicative de la région falsifiée.")

DEVICE=torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MODEL_PATH=ROOT/"models"/"best_model.pth"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    model=SplicingDetector(pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH,map_location=DEVICE))
    model.eval()
    return model

uploaded=st.file_uploader("Importer une image",type=["jpg","jpeg","png","tif","tiff"])
if uploaded:
    image=Image.open(uploaded).convert("RGB")
    arr=np.array(image)
    st.image(image,caption="Image importée",use_container_width=True)
    if st.button("Analyser"):
        model=load_model()
        if model is None:
            st.error("Modèle absent. Entraîner le modèle dans le notebook 04.")
        else:
            resized=cv2.resize(arr,(256,256)).astype(np.float32)/255.
            mean=np.array([.485,.456,.406]); std=np.array([.229,.224,.225])
            x=(resized-mean)/std
            tensor=torch.tensor(np.transpose(x,(2,0,1))[None],dtype=torch.float32,device=DEVICE)
            with torch.no_grad():
                cls,seg=model(tensor)
            prob=torch.sigmoid(cls).item()
            mask=(torch.sigmoid(seg)[0,0].cpu().numpy()>=.5).astype(np.uint8)
            mask=cv2.resize(mask,(arr.shape[1],arr.shape[0]),interpolation=cv2.INTER_NEAREST)
            overlay=arr.copy()
            red=np.zeros_like(overlay); red[:,:,0]=255
            overlay=np.where(mask[:,:,None]>0,(.55*overlay+.45*red).astype(np.uint8),overlay)
            c1,c2=st.columns(2)
            with c1: st.metric("Probabilité splicing",f"{prob:.1%}")
            with c2: st.metric("Décision","Falsifiée" if prob>=.5 else "Authentique")
            st.image(overlay,caption="Superposition du masque prédit",use_container_width=True)
            st.caption("La sortie est une estimation du modèle, pas une preuve médico-légale.")
