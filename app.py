
%%writefile app.py
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# =========================
# KONFIGURASI HALAMAN
# =========================
st.set_page_config(
    page_title="FishFresh AI",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================
# DESAIN CSS
# =========================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #eef8fc, #f7fbff);
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #063b59, #087e9c);
    padding: 35px;
    border-radius: 22px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(0, 70, 100, 0.15);
}

.hero h1 {
    color: white;
    font-size: 38px;
    margin-bottom: 10px;
}

.hero p {
    color: #e0f7ff;
    font-size: 16px;
}

.info-card {
    background: white;
    border: 1px solid #dcecf3;
    padding: 22px;
    border-radius: 17px;
    text-align: center;
    min-height: 125px;
    box-shadow: 0 4px 15px rgba(0, 60, 90, 0.05);
}

.result-card {
    background: white;
    padding: 25px;
    border-radius: 18px;
    border-left: 6px solid #0796a8;
    box-shadow: 0 5px 20px rgba(0, 60, 90, 0.08);
    margin-top: 15px;
}

.section-title {
    color: #064b68;
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
}

.footer {
    text-align: center;
    color: #718096;
    font-size: 13px;
    padding: 25px 0 5px 0;
}

.stButton > button {
    background: linear-gradient(90deg, #087e9c, #06a6b5);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
    min-height: 48px;
}

.stButton > button:hover {
    background: #065b78;
    color: white;
    border: none;
}

[data-testid="stFileUploader"] {
    background: white;
    padding: 18px;
    border-radius: 15px;
    border: 1px dashed #0796a8;
}
</style>
""", unsafe_allow_html=True)

# =========================
# HEADER
# =========================
st.markdown("""
<div class="hero">
    <h1>🐟 FishFresh AI</h1>
    <p>Sistem Cerdas Klasifikasi Tingkat Kesegaran Ikan</p>
    <p>Teknologi Artificial Intelligence dengan Convolutional Neural Network (CNN)</p>
</div>
""", unsafe_allow_html=True)

# =========================
# INFORMASI
# =========================
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="info-card">
        <h2>🧠</h2>
        <b>Teknologi CNN</b>
        <p>Deep Learning</p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="info-card">
        <h2>🐟</h2>
        <b>3 Kategori</b>
        <p>Klasifikasi Ikan</p>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="info-card">
        <h2>⚡</h2>
        <b>Prediksi AI</b>
        <p>Hasil Otomatis</p>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# =========================
# MODEL
# =========================
MODEL_PATH = "model_ikan_cnn.keras"

# Pastikan urutan ini sama dengan urutan kelas saat training
class_names = [
    "Fresh",
    "Moderate Freshness",
    "Spoiled"
]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    st.error("File model_ikan_cnn.keras tidak ditemukan.")
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

# =========================
# UPLOAD GAMBAR
# =========================
st.markdown('<div class="section-title">📸 Unggah Foto Ikan</div>',
            unsafe_allow_html=True)

st.write("Pilih gambar ikan untuk dianalisis oleh sistem AI.")

uploaded_file = st.file_uploader(
    "Pilih foto ikan",
    type=["jpg", "jpeg", "png"],
    help="Format gambar JPG, JPEG, atau PNG."
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.image(
            image,
            caption="Gambar ikan yang diunggah",
            use_container_width=True
        )

    with right:
        st.markdown("### 🔍 Siap Dianalisis")
        st.write("Pastikan objek ikan terlihat jelas pada gambar.")
        st.write("Tekan tombol di bawah untuk memulai klasifikasi.")

        analyze = st.button(
            "🚀 ANALISIS KESEGARAN IKAN",
            use_container_width=True
        )

    if analyze:
        with st.spinner("AI sedang menganalisis gambar..."):

            resized = image.resize((150, 150))
            image_array = np.array(resized).astype("float32") / 255.0
            image_array = np.expand_dims(image_array, axis=0)

            prediction = model.predict(image_array, verbose=0)[0]

            predicted_index = int(np.argmax(prediction))
            predicted_class = class_names[predicted_index]
            confidence = float(prediction[predicted_index]) * 100

        st.markdown("---")
        st.markdown(
            '<div class="section-title">📊 Hasil Analisis AI</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="result-card">
                <h3>Hasil Klasifikasi</h3>
                <h1 style="color:#087e9c;">{predicted_class}</h1>
                <p>Keyakinan model: <b>{confidence:.2f}%</b></p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.progress(confidence / 100)

        st.markdown("### Persentase Setiap Kategori")

        for i, name in enumerate(class_names):
            score = float(prediction[i]) * 100
            st.write(f"**{name} — {score:.2f}%**")
            st.progress(score / 100)

        st.info(
            "Catatan: Hasil merupakan prediksi berdasarkan gambar "
            "dan bukan jaminan keamanan atau kelayakan konsumsi ikan."
        )

else:
    st.info("Silakan unggah foto ikan terlebih dahulu untuk memulai analisis.")

# =========================
# FOOTER
# =========================
st.markdown("""
<div class="footer">
    <hr>
    <b>FishFresh AI</b><br>
    Proyek Tugas Besar Artificial Intelligence<br>
    Klasifikasi Tingkat Kesegaran Ikan Menggunakan CNN
</div>
""", unsafe_allow_html=True)
