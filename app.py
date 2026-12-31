
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="FishFresh AI",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded"
)

IMAGE_SIZE = (150, 150)

# Urutan kelas sesuai flow_from_directory
class_names = [
    "Fresh",
    "Moderate Freshness",
    "Spoiled"
]

# Batas keyakinan yang diharapkan
MIN_CONFIDENCE = 90.0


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

    st.info(
        "Proyek Tugas Besar\n\n"
        "Mata Kuliah Pengolahan Citra"
    )

    st.markdown("---")
    st.markdown("## 👩‍💻 Tim Developer")

    for inisial, nama, jabatan in tim_developer:

        st.markdown(
            f"""
            <div class="team-card">
                <span class="team-avatar">{inisial}</span>
                <b>{nama}</b><br>
                <small>{jabatan}</small>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.caption("© 2026 FishFresh AI")


# ==========================================
# 5. MEMUAT MODEL CNN
# ==========================================

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        "model_ikan_cnn.keras",
        compile=False
    )

    return model


try:

    model = load_model()

    # Memastikan model memiliki 3 output
    if model.output_shape[-1] != len(class_names):
        st.error(
            "Jumlah output model tidak sesuai "
            "dengan jumlah kategori ikan."
        )
        st.stop()

except Exception as e:

    st.error("Model CNN gagal dimuat.")

    st.write(
        "Pastikan model_ikan_cnn.keras "
        "tersedia di repository GitHub."
    )

    st.code(str(e))
    st.stop()


# ==========================================
# 6. HEADER UTAMA
# ==========================================

st.markdown("---")

kolom_kiri, kolom_tengah, kolom_kanan = st.columns([1, 3, 1])

with kolom_tengah:

    st.title("🐟 FishFresh AI")

    st.subheader(
        "Sistem Klasifikasi Tingkat Kesegaran Ikan"
    )

    st.write(
        "Menggunakan Convolutional Neural Network (CNN)"
    )

    st.info(
        "Proyek Tugas Besar Mata Kuliah Pengolahan Citra"
    )

st.markdown("---")


# ==========================================
# 7. INFORMASI APLIKASI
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
# 8. UPLOAD GAMBAR
# ==========================================

st.markdown("---")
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
# 9. PROSES PREDIKSI CNN
# ==========================================

if uploaded_file is not None:

    try:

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

                with st.spinner("Sedang menganalisis gambar..."):

                    # Ukuran gambar sesuai pelatihan
                    img = image.resize(IMAGE_SIZE)

                    # Normalisasi piksel 0 sampai 1
                    img_array = np.array(
                        img,
                        dtype=np.float32
                    ) / 255.0

                    # Menambahkan dimensi batch
                    img_array = np.expand_dims(
                        img_array,
                        axis=0
                    )

                    # Prediksi menggunakan CNN
                    prediction = model.predict(
                        img_array,
                        verbose=0
                    )[0]

                    # Memeriksa hasil prediksi
                    if (
                        len(prediction) != 3
                        or not np.all(np.isfinite(prediction))
                    ):
                        st.error(
                            "Hasil prediksi model tidak valid."
                        )
                        st.stop()

                    # Mengambil probabilitas tertinggi
                    predicted_index = int(
                        np.argmax(prediction)
                    )

                    predicted_class = class_names[
                        predicted_index
                    ]

                    confidence = float(
                        prediction[predicted_index] * 100
                    )

                    # Menyimpan hasil
                    st.session_state["predicted_class"] = (
                        predicted_class
                    )

                    st.session_state["confidence"] = confidence

                    st.session_state["prediction"] = prediction

                    st.session_state["analysis_done"] = True

                    st.rerun()

    except Exception as e:

        st.error("Terjadi kesalahan saat memproses gambar.")
        st.code(str(e))


# ==========================================
# 10. MENAMPILKAN HASIL PREDIKSI
# ==========================================

if st.session_state.get("analysis_done", False):

    predicted_class = st.session_state["predicted_class"]

    confidence = st.session_state["confidence"]

    prediction = st.session_state["prediction"]

    st.markdown("---")

    st.markdown(
        "## 📊 Hasil Analisis Kesegaran Ikan"
    )

    # Menampilkan kategori
    if predicted_class == "Fresh":

        st.success("🐟 Kategori: FRESH")

        st.write(
            "Model mengidentifikasi ciri visual "
            "gambar sebagai kategori ikan segar."
        )

    elif predicted_class == "Moderate Freshness":

        st.warning(
            "🐟 Kategori: MODERATE FRESHNESS"
        )

        st.write(
            "Model mengidentifikasi ciri visual "
            "gambar sebagai kategori kesegaran sedang."
        )

    else:

        st.error("🐟 Kategori: SPOILED")

        st.write(
            "Model mengidentifikasi ciri visual "
            "gambar sebagai kategori ikan tidak segar."
        )

    # Menampilkan keyakinan sebenarnya
    st.markdown(
        f"### Tingkat Keyakinan Prediksi: {confidence:.2f}%"
    )

    st.progress(confidence / 100)

    # Status target 90%
    if confidence >= MIN_CONFIDENCE:

        st.success(
            "Tingkat keyakinan prediksi mencapai "
            "target minimal 90%."
        )

    else:

        st.warning(
            "Tingkat keyakinan belum mencapai 90%. "
            "Hasil prediksi perlu diperhatikan dan "
            "model perlu dievaluasi."
        )

    # ======================================
    # 11. PERSENTASE SETIAP KATEGORI
    # ======================================

    st.markdown("---")

    st.markdown("### 📈 Persentase Setiap Kategori")

    for i, class_name in enumerate(class_names):

        percentage = float(prediction[i] * 100)

        st.write(
            f"**{class_name}: {percentage:.2f}%**"
        )

        st.progress(percentage / 100)

    # ======================================
    # 12. KETERANGAN HASIL
    # ======================================

    st.markdown("---")

    st.markdown("### 📝 Keterangan Hasil")

    if confidence < MIN_CONFIDENCE:

        st.info(
            "Model masih memiliki tingkat keyakinan "
            "di bawah 90%. Disarankan menggunakan "
            "foto yang lebih jelas dan mengevaluasi "
            "model CNN."
        )

    elif predicted_class == "Fresh":

        st.success(
            "Model mengidentifikasi ciri visual "
            "pada gambar sebagai kategori ikan segar."
        )

    elif predicted_class == "Moderate Freshness":

        st.warning(
            "Model mengidentifikasi ciri visual "
            "pada gambar sebagai kategori kesegaran sedang."
        )

    else:

        st.error(
            "Model mengidentifikasi ciri visual "
            "pada gambar sebagai kategori ikan tidak segar."
        )

    st.caption(
        "Catatan: Hasil merupakan prediksi berdasarkan "
        "citra dan bukan jaminan keamanan pangan ikan."
    )

    # ======================================
    # 13. HAPUS HASIL
    # ======================================

    if st.button("Hapus Hasil Analisis"):

        for key in [
            "predicted_class",
            "confidence",
            "prediction",
            "analysis_done"
        ]:

            st.session_state.pop(key, None)

        st.rerun()


# ==========================================
# 14. FOOTER
# ==========================================

st.markdown("---")

kolom_kiri, kolom_tengah, kolom_kanan = st.columns([1, 3, 1])

with kolom_tengah:

    st.subheader("🐟 FishFresh AI")

    st.write("Proyek Tugas Besar Pengolahan Citra")

    st.write(
        "Klasifikasi Tingkat Kesegaran Ikan "
        "Menggunakan Convolutional Neural Network (CNN)"
    )

    st.caption(
        "© 2026 FishFresh AI | All Rights Reserved"
    )
