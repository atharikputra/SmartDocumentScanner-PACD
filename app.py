import io
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image


APP_DIR = Path(__file__).resolve().parent
SAMPLE_IMAGE_PATH = APP_DIR / "test.jpg"

# ==========================================
# 1. KONFIGURASI HALAMAN (Streamlit Setup)
# ==========================================
st.set_page_config(
    page_title="DocScanner - PACD Project",
    page_icon="DS",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. FUNGSI PENGATUR POSISI SUDUT
# ==========================================
def order_points(pts):
    """
    Buat apa: Indra peraba komputer untuk menentukan arah mata angin kertas.
    Penjelasan: Komputer butuh tahu mana sudut atas-kiri, atas-kanan, bawah-kanan,
    dan bawah-kiri. Kalau tertukar, hasil kertas yang diluruskan bisa terbalik
    atau robek secara visual.
    """
    rect = np.zeros((4, 2), dtype="float32")

    # atas-kiri memiliki jumlah koordinat (x+y) terkecil
    # bawah-kanan memiliki jumlah koordinat (x+y) terbesar
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # atas-kanan memiliki selisih koordinat (y-x) terkecil
    # bawah-kiri memiliki selisih koordinat (y-x) terbesar
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


# ==========================================
# 3. FUNGSI EFEK MELURUSKAN (Warping)
# ==========================================
def four_point_transform(image, pts):
    """
    Buat apa: Inti dari proses Dewarpering (meluruskan perspektif miring).
    Penjelasan: Bekerja seperti kita menarik 4 ujung taplak meja yang kusut
    sampai menjadi rata. Fungsi ini menghitung ukuran ideal dokumen jika dilihat
    dari atas (top-down view), lalu memetakan ulang semua piksel gambar ke
    posisi baru yang rata berbentuk persegi panjang.
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    # Hitung lebar dan tinggi dokumen baru
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    # Titik tujuan (koordinat target) untuk dokumen yang sudah didatarkan
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    # Hitung matriks transformasi homography dan aplikasikan efek tarikan (warp)
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    return warped


# ==========================================
# 4. OTAK DETEKSI OTOMATIS (Image Pipeline)
# ==========================================
def process_document(image):
    """
    Buat apa: Alur kerja utama untuk mencari letak kertas di dalam foto.
    Penjelasan: Ini adalah proses eliminasi visual.
    1. Ubah jadi hitam-putih dan buramkan (buang tekstur meja/background).
    2. Cari garis tajam (tepi kertas).
    3. Cari bentuk kotak yang punya 4 sudut terbesar, itu asumsi dokumen kita.
    """
    orig = image.copy()
    ratio = image.shape[0] / 500.0

    # Resize agar proses komputasi lebih ringan
    dim = (int(image.shape[1] * (500.0 / image.shape[0])), 500)
    resized = cv2.resize(image, dim, interpolation=cv2.INTER_AREA)

    # Langkah 1: Hitam-putih & blur (mengabaikan noise latar)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Langkah 2: Cari garis-garis kontras tinggi (deteksi tepi)
    edged = cv2.Canny(gray, 75, 200)

    # Langkah 3: Cari kontur poligon 4 sudut
    cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

    screenCnt = None
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)

        if len(approx) == 4:
            screenCnt = approx
            break

    if screenCnt is None:
        return None, None

    # Tandai dokumen yang ketemu dengan garis hijau
    cv2.drawContours(resized, [screenCnt], -1, (0, 255, 0), 2)

    # Tarik dan luruskan dokumen tersebut
    warped = four_point_transform(orig, screenCnt.reshape(4, 2) * ratio)

    return resized, warped


def load_uploaded_image(uploaded_file):
    image_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_cv = cv2.imdecode(image_bytes, 1)
    return cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)


def load_sample_image():
    if not SAMPLE_IMAGE_PATH.exists():
        return None

    img_cv = cv2.imread(str(SAMPLE_IMAGE_PATH))
    return cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)


# ==========================================
# 5. ANTARMUKA PENGGUNA & FILTER SENTUHAN AKHIR
# ==========================================
st.title("Smart Document Scanner & Dewarper")
st.markdown("""
Aplikasi ini mendeteksi dokumen dari foto yang miring, mengekstrak sudutnya, dan melakukan **Homography Warping** untuk menghasilkan dokumen rata dari sudut pandang atas (*top-down view*).
*Proyek Akhir Pengolahan Audio dan Citra Digital (PACD).*
""")
st.write("---")

source_mode = st.radio(
    "Pilih sumber gambar:",
    ["Upload gambar", "Gunakan gambar bawaan (test.jpg)"],
    horizontal=True
)

img_cv = None

if source_mode == "Upload gambar":
    uploaded_file = st.file_uploader("Upload Foto Dokumen (JPG, JPEG, PNG)", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        img_cv = load_uploaded_image(uploaded_file)
else:
    img_cv = load_sample_image()
    if img_cv is None:
        st.error("File test.jpg tidak ditemukan di folder aplikasi.")
    else:
        st.info("Menggunakan gambar bawaan: test.jpg")

if img_cv is not None:
    with st.spinner("Sedang memproses citra..."):
        img_contour, img_warped = process_document(img_cv)

    if img_warped is not None:
        # ---------------------------------------------------------
        # Buat apa: Memberikan opsi hasil akhir mirip scanner asli.
        # Penjelasan: Pengguna bebas memilih output; warna asli,
        # abu-abu, atau mode tinta hitam pekat (binarization)
        # agar teks kontras dan mudah dibaca.
        # ---------------------------------------------------------
        st.sidebar.header("Penyesuaian Citra")
        filter_mode = st.sidebar.radio("Pilih Filter Output:", ["Warna Asli", "Grayscale", "Black & White (Binarization)"])

        if filter_mode == "Grayscale":
            img_result = cv2.cvtColor(img_warped, cv2.COLOR_RGB2GRAY)
        elif filter_mode == "Black & White (Binarization)":
            img_gray = cv2.cvtColor(img_warped, cv2.COLOR_RGB2GRAY)
            img_result = cv2.adaptiveThreshold(img_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10)
        else:
            img_result = img_warped

        st.success("Dokumen berhasil dideteksi dan di-warp!")

        col1, col2, col3 = st.columns([1, 1, 1])
        with col1:
            st.markdown("### 1. Citra Asli")
            st.image(img_cv, use_container_width=True)
        with col2:
            st.markdown("### 2. Deteksi Kontur")
            st.image(img_contour, use_container_width=True)
        with col3:
            st.markdown("### 3. Hasil Warping")
            if len(img_result.shape) == 2:
                st.image(img_result, use_container_width=True, channels="GRAY")
            else:
                st.image(img_result, use_container_width=True)

        st.write("---")
        result_pil = Image.fromarray(img_result)
        buf = io.BytesIO()
        result_pil.save(buf, format="PNG")
        byte_im = buf.getvalue()

        st.download_button(
            label="Download Hasil Scan",
            data=byte_im,
            file_name="scanned_document.png",
            mime="image/png",
            use_container_width=True
        )

    else:
        st.error("Gagal mendeteksi dokumen. Pastikan kontras antara kertas dan meja cukup jelas, dan 4 sudut kertas terlihat di foto.")
