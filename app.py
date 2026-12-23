
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="FishFresh AI",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CSS TAMPILAN
# ==========================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #eef7ff, #f8fcff);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(120deg, #063b55, #087e8b);
    padding: 35px;
    border-radius: 20px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 42px;
    margin-bottom: 10px;
}

.hero p {
    color: #e4f5fa;
    font-size: 17px;
}

.info-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0 4px 15px rgba(0,0,0,0.06);
    border: 1px solid #e1edf5;
    min-height: 140px;
}

.info-card h3 {
    color: #07516b;
    margin-bottom: 8px;
}

.info-card p {
    color: #526575;
}

.team-card {
    background: #f0f7fb;
    padding: 12px;
    border-radius: 12px;
    margin-bottom: 12px;
    color: #16445a;
}

.team-avatar {
    display: inline-flex;
    width: 38px;
    height: 38px;
    background: #087e8b;
    color: white;
    border-radius: 50%;
    align-items: center;
    justify-content: center;
    font-weight: bold;
    margin-right: 10px;
}

div.stButton > button {
    background: #087e8b;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 25px;
    font-weight: bold;
}

div.stButton > button:hover {
    background: #063b55;
    color: white;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. TIM DEVELOPER
# ==========================================

tim_developer = [
    ("I", "Izza Muzayyana", "Project Founder & Lead Developer"),
    ("N", "Nahya Maulidia", "AI Research & Development"),
    ("M", "Munawarah", "UI/UX & Documentation")
]


# ==========================================
# 4. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 🐟 FishFresh AI")

    st.markdown("""
    <div style="
        background:#eaf4ff;
        padding:16px;
        border-radius:12px;
        color:#174b78;
        line-height:1.7;
    ">
        <b>Proyek Tugas Besar</b><br><br>
        Mata Kuliah Pengolahan Citra
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("## 👩‍💻 Tim Developer")

    for inisial, nama, jabatan in tim_developer:

        st.markdown(f"""
        <div class="team-card">
            <span class="team-avatar">{inisial}</span>
            <b>{nama}</b><br>
            <small>{jabatan}</small>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("© 2026 FishFresh AI")


# ==========================================
# 5. MEMUAT MODEL CNN
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "model_ikan_cnn.keras"
    )

try:
    model = load_model()

except Exception as e:
    st.error("Model tidak berhasil dimuat.")
    st.write(
        "Pastikan file model_ikan_cnn.keras "
        "tersedia di repository GitHub."
    )
    st.stop()


# ==========================================
# 6. NAMA KELAS
# ==========================================

# Urutan kelas harus sama dengan urutan
# kelas saat model dilatih di Google Colab.

class_names = [
    "Fresh",
    "Moderate Freshness",
    "Spoiled"
]


# ==========================================
# 7. HEADER UTAMA
# ==========================================

st.markdown("""
<div class="hero">
    <h1>🐟 FishFresh AI</h1>

    <p>
        Sistem Klasifikasi Tingkat Kesegaran Ikan
        Menggunakan Convolutional Neural Network (CNN)
    </p>

    <p>
        Proyek Tugas Besar Mata Kuliah Pengolahan Citra
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 8. INFORMASI APLIKASI
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h3>🧠 Teknologi CNN</h3>
        <p>
            Convolutional Neural Network
            untuk analisis citra ikan.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3>📊 3 Kategori</h3>
        <p>
            Fresh, Moderate Freshness,
            dan Spoiled.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h3>📷 Analisis Gambar</h3>
        <p>
            Unggah foto ikan untuk
            mendapatkan hasil klasifikasi.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# 9. UPLOAD GAMBAR IKAN
# ==========================================

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("## 📷 Upload Gambar Ikan")

st.write(
    "Silakan unggah gambar ikan "
    "dalam format JPG, JPEG, atau PNG."
)

uploaded_file = st.file_uploader(
    "Pilih gambar ikan",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# 10. PROSES PREDIKSI
# ==========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col_image, col_result = st.columns([1, 1])

    with col_image:

        st.markdown("### 🖼️ Gambar yang Diunggah")

        st.image(
            image,
            caption="Foto ikan",
            use_container_width=True
        )

    with col_result:

        st.markdown("### 🔍 Analisis Kesegaran Ikan")

        if st.button(
            "Mulai Analisis",
            use_container_width=True
        ):

            with st.spinner(
                "Sedang menganalisis gambar ikan..."
            ):

                # Mengubah ukuran gambar
                img = image.resize((150, 150))

                # Mengubah gambar menjadi array
                img_array = np.array(img)

                # Normalisasi gambar
                img_array = img_array / 255.0

                # Menambahkan dimensi batch
                img_array = np.expand_dims(
                    img_array,
                    axis=0
                )

                # Prediksi model CNN
                prediction = model.predict(
                    img_array,
                    verbose=0
                )

                # Mengambil hasil prediksi
                predicted_index = np.argmax(
                    prediction[0]
                )

                predicted_class = class_names[
                    predicted_index
                ]

                confidence = float(
                    prediction[0][predicted_index] * 100
                )

                # Menyimpan hasil
                st.session_state["predicted_class"] = predicted_class
                st.session_state["confidence"] = confidence
                st.session_state["prediction"] = prediction[0]


# ==========================================
# 11. MENAMPILKAN HASIL PREDIKSI
# ==========================================

if "predicted_class" in st.session_state:

    predicted_class = st.session_state["predicted_class"]
    confidence = st.session_state["confidence"]
    prediction = st.session_state["prediction"]

    st.markdown("---")
    st.markdown("## 📊 Hasil Analisis Kesegaran Ikan")

    if predicted_class == "Fresh":

        st.success("🐟 Kategori: FRESH")

        st.write(
            "Gambar ikan diklasifikasikan "
            "ke dalam kategori segar."
        )

    elif predicted_class == "Moderate Freshness":

        st.warning("🐟 Kategori: MODERATE FRESHNESS")

        st.write(
            "Gambar ikan diklasifikasikan "
            "ke dalam kategori kesegaran sedang."
        )

    else:

        st.error("🐟 Kategori: SPOILED")

        st.write(
            "Gambar ikan diklasifikasikan "
            "ke dalam kategori tidak segar."
        )

    # Tingkat keyakinan
    st.markdown(
        f"### Tingkat Keyakinan Prediksi: {confidence:.2f}%"
    )

    st.progress(confidence / 100)


# ==========================================
# 12. PERSENTASE SETIAP KATEGORI
# ==========================================

    st.markdown("---")
    st.markdown("### 📈 Persentase Setiap Kategori")

    for i, class_name in enumerate(class_names):

        percentage = float(prediction[i] * 100)

        st.write(
            f"**{class_name}: {percentage:.2f}%**"
        )

        st.progress(percentage / 100)


# ==========================================
# 13. KETERANGAN HASIL
# ==========================================

    st.markdown("---")
    st.markdown("### 📝 Keterangan Hasil")

    if predicted_class == "Fresh":

        st.info(
            "Model mengidentifikasi ciri visual pada "
            "gambar sebagai kategori ikan segar."
        )

    elif predicted_class == "Moderate Freshness":

        st.warning(
            "Model mengidentifikasi ciri visual pada "
            "gambar sebagai kategori kesegaran sedang."
        )

    else:

        st.error(
            "Model mengidentifikasi ciri visual pada "
            "gambar sebagai kategori ikan tidak segar."
        )

    st.caption(
        "Catatan: Hasil merupakan prediksi berdasarkan "
        "citra dan bukan jaminan keamanan pangan ikan."
    )


# ==========================================
# 14. TOMBOL HAPUS HASIL
# ==========================================

    if st.button("Hapus Hasil Analisis"):

        del st.session_state["predicted_class"]
        del st.session_state["confidence"]
        del st.session_state["prediction"]

        st.rerun()


# ==========================================
# 15. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <div style="
        text-align:center;
        padding:20px;
        color:#526575;
    ">

        <h3 style="color:#07516b;">
            🐟 FishFresh AI
        </h3>

        <p>
            Proyek Tugas Besar Pengolahan Citra
        </p>

        <p>
            Klasifikasi Tingkat Kesegaran Ikan
            Menggunakan Convolutional Neural Network (CNN)
        </p>

        <small>
            © 2026 FishFresh AI | All Rights Reserved
        </small>

    </div>
    """,
    unsafe_allow_html=True
)
