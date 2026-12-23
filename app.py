
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Klasifikasi Kesegaran Ikan",
    page_icon="🐟"
)

st.title("🐟 Klasifikasi Tingkat Kesegaran Ikan")

st.write(
    "Aplikasi berbasis Artificial Intelligence "
    "untuk mengklasifikasikan tingkat kesegaran ikan "
    "menggunakan metode CNN."
)

@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model(
        "model_ikan_cnn.keras"
    )

kelas_ikan = [
    "Fresh",
    "Moderate Freshness",
    "Spoiled"
]

uploaded_file = st.file_uploader(
    "Upload gambar ikan",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    img = Image.open(uploaded_file).convert("RGB")

    st.image(
        img,
        caption="Gambar ikan yang diunggah",
        use_container_width=True
    )

    if st.button("Prediksi Kesegaran Ikan"):

        model = load_my_model()

        img_resize = img.resize((150, 150))

        img_array = np.array(img_resize) / 255.0

        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        hasil = model.predict(img_array)

        indeks = np.argmax(hasil[0])

        prediksi = kelas_ikan[indeks]

        confidence = hasil[0][indeks] * 100

        st.subheader("Hasil Klasifikasi")

        st.success(f"Hasil: {prediksi}")

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

        st.subheader("Probabilitas Setiap Kelas")

        for nama, nilai in zip(
            kelas_ikan,
            hasil[0]
        ):

            st.write(
                f"{nama}: {nilai*100:.2f}%"
            )

            st.progress(float(nilai))

st.divider()

st.caption(
    "Tugas Besar Artificial Intelligence - "
    "Klasifikasi Kesegaran Ikan Menggunakan CNN"
)
