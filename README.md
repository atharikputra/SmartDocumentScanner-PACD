# Smart Document Scanner & Dewarper

Aplikasi Streamlit untuk mendeteksi dokumen dari foto, mengambil empat sudut dokumen, lalu melakukan perspective transform atau homography warping agar dokumen terlihat rata dari sudut pandang atas.

## Fitur

- Upload gambar dokumen dengan format JPG, JPEG, atau PNG.
- Menggunakan gambar bawaan `test.jpg` untuk pengujian cepat.
- Deteksi kontur dokumen otomatis menggunakan OpenCV.
- Warping perspektif agar dokumen menjadi lurus.
- Filter hasil akhir: warna asli, grayscale, dan black & white.
- Download hasil scan dalam format PNG.

## Struktur File

```text
230077_UAS/
|-- app.py
|-- test.jpg
|-- requirements.txt
`-- README.md
```

## Cara Menjalankan

1. Masuk ke folder project:

```bash
cd 230077_UAS
```

2. Install dependency:

```bash
pip install -r requirements.txt
```

3. Jalankan aplikasi Streamlit:

```bash
streamlit run app.py
```

4. Pilih sumber gambar di aplikasi:

- `Upload gambar` untuk memakai gambar sendiri.
- `Gunakan gambar bawaan (test.jpg)` untuk mencoba gambar yang sudah tersedia.

## Catatan

Hasil deteksi paling baik jika foto memiliki kontras yang jelas antara dokumen dan latar belakang, serta seluruh empat sudut dokumen terlihat.
