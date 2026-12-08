# Segmentasi Nasabah Kartu Kredit

Aplikasi web berbasis **Streamlit** untuk membandingkan tiga algoritma clustering, yaitu **K-Means**, **Agglomerative Clustering**, dan **DBSCAN**, pada data nasabah kartu kredit. Proyek tugas **Machine Learning Kelompok 2** (Program Studi Teknik Informatika).

- Aplikasi online: [https://segmentasi-nasabah-kelompok2.streamlit.app/]
- Repositori: https://github.com/iwp10/segmentasi-nasabah

## Fitur

- Antarmuka multi-halaman (`st.navigation` dan `st.Page`) dengan tampilan glassmorphism.
- Dataset bawaan di folder `data/`, atau unggah file CSV sendiri melalui sidebar.
- Eksplorasi data (statistik deskriptif, histogram, boxplot, korelasi) dan pengecekan nilai kosong serta duplikat.
- Preprocessing: pemilihan fitur numerik, opsi hapus duplikat, dan scaling dengan `RobustScaler`.
- Reduksi dimensi PCA untuk visualisasi 2D per cluster.
- Evaluasi dengan Silhouette Score, jumlah cluster, distribusi anggota, jumlah noise DBSCAN, dan profil median cluster.
- Prediksi cluster nasabah baru, satu per satu atau massal lewat CSV, serta unduhan hasil dalam format CSV.
- Nasabah baru dapat ditambahkan ke dataset sehingga model dilatih ulang otomatis (hanya berlaku selama sesi).

## Halaman Aplikasi

| Kelompok menu | Halaman | Fungsi |
| --- | --- | --- |
| Pengantar | Beranda | Judul, alur penggunaan, dan status dataset |
| Pengantar | Tentang Dataset | Ukuran data, nilai kosong, duplikat, preview, tipe data, deskripsi fitur |
| Pengantar | Eksplorasi Data (EDA) | Statistik deskriptif, histogram, boxplot, korelasi |
| Pengolahan & Model | Preprocessing | Pemilihan fitur, hapus duplikat, perbandingan sebelum dan sesudah scaling |
| Pengolahan & Model | Reduksi Dimensi (PCA) | Varians yang dijelaskan dan proyeksi 2D |
| Pengolahan & Model | Modelling & Evaluasi | Tabel evaluasi, grafik Silhouette Score, distribusi dan profil cluster, unduhan hasil |
| Penerapan | Prediksi Satu Pelanggan | Prediksi cluster satu nasabah |
| Penerapan | Prediksi Massal (CSV) | Prediksi banyak nasabah dari CSV |
| Penerapan | Kesimpulan & Saran | Ringkasan hasil percobaan terakhir |

## Dataset

Berkas: `data/Credit_Card_Customer_Data.csv` (660 baris, 7 kolom). Lima kolom numerik dipakai sebagai fitur clustering; kolom identitas (`Sl_No`, `Customer Key`) tidak dipakai.

| Fitur | Keterangan |
| --- | --- |
| `Avg_Credit_Limit` | Rata-rata limit kredit |
| `Total_Credit_Cards` | Jumlah kartu kredit |
| `Total_visits_bank` | Jumlah kunjungan ke bank |
| `Total_visits_online` | Jumlah kunjungan online |
| `Total_calls_made` | Jumlah panggilan ke layanan pelanggan |

## Struktur Proyek

```
segmentasi-nasabah/
|-- app.py                  # logika dan halaman aplikasi
|-- theme.py                # CSS glassmorphism dan gaya grafik
|-- requirements.txt        # daftar pustaka
|-- .gitignore
|-- .streamlit/
|   `-- config.toml         # tema dasar Streamlit
`-- data/
    `-- Credit_Card_Customer_Data.csv
```

## Cara Menjalankan Secara Lokal

Prasyarat: Python 3.10 atau lebih baru dan Git.

```bash
# 1. Kloning repositori
git clone https://github.com/iwp10/segmentasi-nasabah.git
cd segmentasi-nasabah

# 2. (Disarankan) buat virtual environment
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# macOS/Linux:          source .venv/bin/activate

# 3. Pasang dependensi
python -m pip install -r requirements.txt

# 4. Jalankan aplikasi
python -m streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`. Versi Streamlit minimal **1.36** karena `st.navigation` dan `st.Page` baru tersedia sejak versi tersebut.

## Cara Memakai

1. Buka aplikasi. Dataset bawaan dimuat otomatis, atau unggah CSV melalui sidebar.
2. Pilih minimal dua fitur numerik pada halaman **Preprocessing**.
3. Atur jumlah cluster (K-Means dan Agglomerative) serta `eps` dan `min_samples` (DBSCAN) di sidebar.
4. Klik **Jalankan perbandingan**, lalu lihat hasil di halaman **Reduksi Dimensi (PCA)** dan **Modelling & Evaluasi**.
5. Gunakan halaman **Prediksi** untuk menempatkan nasabah baru ke dalam cluster.

## Metodologi Singkat

1. Muat data, periksa ukuran, tipe, nilai kosong, dan duplikat.
2. Pilih fitur numerik, buang baris tidak valid (NaN atau tak hingga).
3. Scaling dengan `RobustScaler`.
4. Latih K-Means, Agglomerative Clustering (linkage `ward`), dan DBSCAN pada data yang sama.
5. Evaluasi dengan Silhouette Score. Pada DBSCAN, skor dihitung tanpa titik noise sehingga perlu dibaca bersama jumlah noise.
6. Prediksi data baru: K-Means memakai `predict`; Agglomerative memakai centroid terdekat (aproksimasi); DBSCAN memakai cluster titik inti terdekat bila jaraknya tidak melebihi `eps`, selain itu dilabeli noise.

## Hasil Konfigurasi Awal

Konfigurasi: K-Means dan Agglomerative dengan `k = 2`; DBSCAN dengan `eps = 0,8` dan `min_samples = 5`.

| Metode | Jumlah cluster | Silhouette Score | Data noise |
| --- | --- | --- | --- |
| K-Means | 2 | 0,6412 | 0 |
| Agglomerative | 2 | 0,6412 | 0 |
| DBSCAN | 3 | 0,5457 | 19 |

Hasil ini spesifik untuk parameter di atas dan bukan kesimpulan bahwa satu algoritma selalu lebih baik. Skor tertinggi belum tentu menghasilkan segmentasi yang paling informatif.

## Deployment (Streamlit Community Cloud)

1. Push proyek ke GitHub (cabang `main`).
2. Buka [share.streamlit.io](https://share.streamlit.io), masuk dengan akun GitHub, pilih **Create app**.
3. Isi Repository `iwp10/segmentasi-nasabah`, Branch `main`, Main file path `app.py`, lalu **Deploy**.
4. Setiap `git push` ke `main` men-deploy ulang aplikasi secara otomatis.

## Keterbatasan

- Nasabah baru yang ditambahkan hanya tersimpan selama sesi dan hilang saat halaman dimuat ulang.
- Prediksi Agglomerative untuk data baru adalah aproksimasi, bukan pelatihan ulang hierarki.
- Pengujian parameter memakai kisi nilai terbatas dan satu dataset, sehingga belum dapat digeneralisasi.
- Aplikasi di tier gratis Streamlit Community Cloud dapat tertidur bila lama tidak diakses.

## Tim

Machine Learning Kelompok 2, Program Studi Teknik Informatika:

- Muhammad Dwi Ramadhan
- Satria Nugraha 
- Dimas Bayu
