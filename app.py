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

st.set_page_config(page_title="FreshCheck AI", page_icon="🍎")

@st.cache_resource
def muat(file):
    return tf.keras.models.load_model(BASE / f"models/{file}_model.keras")

halaman = st.sidebar.radio("Menu", ["Deteksi", "Performa Model", "Tentang"])
st.title("🍎 FreshCheck AI")

if halaman == "Deteksi":
    pilihan = st.selectbox("Model", list(MODEL))
    unggah = st.file_uploader("Unggah foto apel, pisang, atau jeruk",
                              type=["jpg", "jpeg", "png"])
    if unggah:
        img = ImageOps.exif_transpose(Image.open(unggah)).convert("RGB")
        st.image(img, width=350)
        x = tf.cast(tf.image.resize(np.array(img), (128, 128)), tf.uint8)
        prob = muat(MODEL[pilihan]).predict(x[None], verbose=0)[0]
        i = int(prob.argmax())
        label = NAMA[kelas[i]]
        if prob[i] < 0.7:
            st.warning(f"Kurang yakin: {label} ({prob[i]:.1%})")
        elif kelas[i].startswith("fresh"):
            st.success(f"{label} ({prob[i]:.1%})")
        else:
            st.error(f"{label} ({prob[i]:.1%})")
        st.bar_chart(pd.Series(prob, index=[NAMA[k] for k in kelas]))

elif halaman == "Performa Model":
    st.dataframe(pd.read_csv(BASE / "results/model_comparison.csv"), hide_index=True)
    for nama, file in MODEL.items():
        st.subheader(nama)
        st.image(str(BASE / f"results/{file}_accuracy_loss.png"))
        st.image(str(BASE / f"results/{file}_confusion_matrix.png"))

else:
    st.write("Klasifikasi kesegaran apel, pisang, dan jeruk menggunakan "
             "Custom CNN dan MobileNetV2.")
    st.write("Dataset: Fruits fresh and rotten for classification (Kaggle, sriramr).")
    st.info("Model hanya mengenal tiga jenis buah. Foto objek lain tetap akan "
            "dimasukkan ke salah satu dari enam kelas.")