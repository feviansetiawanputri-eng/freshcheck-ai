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