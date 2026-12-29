import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

BASE = Path(__file__).parent
MODEL = {"MobileNetV2": "mobilenetv2", "Custom CNN": "cnn"}
NAMA = {"freshapples": "Apel segar", "freshbanana": "Pisang segar",
        "freshoranges": "Jeruk segar", "rottenapples": "Apel busuk",
        "rottenbanana": "Pisang busuk", "rottenoranges": "Jeruk busuk"}
kelas = json.loads((BASE / "models/class_names.json").read_text())

st.set_page_config(page_title="FreshCheck AI", page_icon="🍎", layout="wide")
st.markdown("""
<style>
[data-testid="stSidebar"] {background: linear-gradient(180deg, #FFE0B2, #FFF3C4);}
[data-testid="stSidebar"] [role="radiogroup"] label {
    background: white; border-radius: 20px; padding: 8px 14px; margin-bottom: 6px;}
[data-testid="stFileUploader"] button, [data-testid="stCameraInput"] button {
    background: linear-gradient(90deg, #FF7043, #FFB300); color: white;
    border: none; border-radius: 25px; font-weight: bold;}
[data-testid="stFileUploader"] button:hover, [data-testid="stCameraInput"] button:hover {
    transform: scale(1.05); color: white;}
.banner {background: linear-gradient(90deg, #C5E1A5, #FFE082, #FFAB91);
    border-radius: 18px; padding: 14px; text-align: center; font-size: 28px;}
</style>
<div class="banner">🍎 🍌 🍊 Segar atau Busuk? 🍊 🍌 🍎</div>
""", unsafe_allow_html=True)
import base64

pola = """<svg xmlns='http://www.w3.org/2000/svg' width='220' height='220'>
<g font-size='48' opacity='0.14'>
<text x='15' y='60'>🍎</text><text x='125' y='100'>🍌</text><text x='50' y='180'>🍊</text>
</g></svg>"""
latar = base64.b64encode(pola.encode()).decode()

st.markdown(f"""
<style>
[data-testid="stAppViewContainer"] {{
    background-image: url("data:image/svg+xml;base64,{latar}");}}
[data-testid="stHeader"] {{background: transparent;}}
.banner {{font-size: 22px;}}
</style>
""", unsafe_allow_html=True)
@st.cache_resource
def muat(file):
    return tf.keras.models.load_model(BASE / f"models/{file}_model.keras")

st.sidebar.title("🍎 FreshCheck AI")
halaman = st.sidebar.radio("Menu", ["Deteksi", "Performa Model", "Tentang"])
st.sidebar.caption("Mengenali apel, pisang, dan jeruk")

if halaman == "Deteksi":
    st.title("Cek Kesegaran Buah")
    st.write("Gunakan foto satu buah dengan cahaya cukup dan latar polos.")
    sumber = st.radio("Sumber foto", ["Unggah", "Kamera"], horizontal=True)
    if sumber == "Unggah":
        berkas = st.file_uploader("Pilih foto", type=["jpg", "jpeg", "png"])
    else:
        berkas = st.camera_input("Ambil foto")

    if berkas:
        img = ImageOps.exif_transpose(Image.open(berkas)).convert("RGB")
        x = tf.cast(tf.image.resize(np.array(img), (128, 128)), tf.uint8)
        st.image(img, width=300)
        for kolom, (nama, file) in zip(st.columns(2), MODEL.items()):
            with kolom:
                st.subheader(nama)
                prob = muat(file).predict(x[None], verbose=0)[0]
                i = int(prob.argmax())
                teks = f"{NAMA[kelas[i]]} ({prob[i]:.1%})"
                if prob[i] < 0.7:
                    st.warning("Kurang yakin: " + teks)
                elif kelas[i].startswith("fresh"):
                    st.success(teks)
                else:
                    st.error(teks)
                st.bar_chart(pd.Series(prob, index=[NAMA[k] for k in kelas]))

elif halaman == "Performa Model":
    st.title("Performa Model (data test)")
    hasil = pd.read_csv(BASE / "results/model_comparison.csv")
    for kolom, baris in zip(st.columns(2), hasil.itertuples()):
        kolom.metric(f"Akurasi {baris.model}", f"{baris.accuracy:.2%}")
    st.dataframe(hasil, hide_index=True)
    for tab, file in zip(st.tabs(list(MODEL)), MODEL.values()):
        with tab:
            st.image(str(BASE / f"results/{file}_accuracy_loss.png"))
            st.image(str(BASE / f"results/{file}_confusion_matrix.png"), width=600)

else:
    st.title("Tentang")
    st.write("Klasifikasi buah segar dan busuk dengan Custom CNN dan MobileNetV2.")
    st.write("Dataset: Fruits fresh and rotten for classification (Kaggle, sriramr).")
    st.info("Objek selain apel, pisang, dan jeruk tetap dimasukkan ke salah satu kelas.")