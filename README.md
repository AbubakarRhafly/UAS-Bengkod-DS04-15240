# Prediksi keinginan pindah kerja
**UAS Bengkel Koding Data Science**

**Nama** Abubakar Rhafly Eka Putera　 **NIM** A11.2023.15240

Perusahaan ingin mengenali peserta pelatihan yang sedang mencari pekerjaan baru. Target `ingin_pindah_kerja` bernilai **1** untuk ingin pindah dan **0** untuk tidak ingin pindah. Model memperkirakan label tersebut. Label ini tidak menyatakan peserta pasti menerima tawaran kerja.

## Hasil utama

Dari 25.000 baris, 5.842 salinan profil dengan ID berbeda dikeluarkan sebelum split. Tidak ada ID yang sama. Pembagian stratified menghasilkan 15.326 profil latih dan 3.832 profil uji. RandomOverSampler bekerja pada bagian latih setiap fold. Sepuluh masukan menghasilkan dua indikator tambahan untuk rentang pengalaman dan kelengkapan data perusahaan.

Random Forest hasil tuning memperoleh F1 validasi 0,6459 dan F1 uji 0,6520. Pada data uji, accuracy 79,38%, precision 56,27% dan recall 77,49%. Random Forest direct memperoleh F1 uji 0,8277 tetapi memakai informasi resign dan aktivitas lamaran yang waktu ketersediaannya belum jelas. Aplikasi hanya memakai model hasil tuning dengan fitur yang tersedia di formulir. Lihat hasil_9_model.csv untuk rincian.

## Menjalankan aplikasi

Gunakan Python 3.12. Buka terminal di folder yang memuat app.py. Muat hanya model dari sumber tepercaya.

```bash
python -m pip install -r requirements.txt
python uji_app.py
python -m streamlit run app.py
```

Pilih model, isi formulir, lalu tekan **Lihat prediksi**. Untuk demo, pilih **Bandingkan ketiganya**. Coba pengalaman 4 tahun dengan isian awal lainnya, lalu bandingkan hasil dengan pengalaman lebih dari 20 tahun. Hasil prediksi adalah bahan eksplorasi dan memerlukan konfirmasi peserta.

## Mengulang analisis

1. Gunakan lingkungan di atas dan jalankan `python -m pip install jupyterlab seaborn matplotlib`.
2. Unduh [dataset UAS](https://www.kaggle.com/datasets/muhaldo/prediksi-pindah-kerja) dan letakkan UAS_DS_BENGKOD.csv di folder kerja. CSV mentah tidak diperlukan untuk menjalankan aplikasi.
3. Buka notebook melalui `python -m jupyterlab` dan jalankan 1.1 hingga 6.7 secara berurutan. Sel 3.1 menulis ulang modul fitur. Hasil ekspor aplikasi berada di subfolder repo. Untuk memperbarui aplikasi, gunakan seluruh hasil ekspor bersama-sama.
4. Saat memakai Colab, unggah CSV ke Files. Jika versi pustaka berbeda, gunakan lingkungan Python 3.12 dengan dependensi yang disediakan untuk mereproduksi hasil.

## Publikasi

1. Masuk ke akun AbubakarRhafly. Buat [repositori GitHub](https://github.com/new) bernama UAS-Bengkod-DS04-15240, pilih Public dan buat repositori tanpa README otomatis karena paket sudah memuat README.md.
2. Pilih **uploading an existing file** atau **Add file → Upload files**. Unggah sembilan berkas hasil ekstraksi langsung pada tingkat teratas, termasuk notebook dan model.joblib. Pastikan app.py berada sejajar dengan requirements.txt. Klik **Commit changes** di main.
3. Masuk ke [Streamlit Community Cloud](https://share.streamlit.io/) dengan GitHub. Klik **Create app**, pilih deployment dari GitHub dan masukkan repositori yang baru dibuat, branch `main`, serta `app.py`. Di **Advanced settings** pilih Python 3.12, lalu klik **Deploy**.
4. Buka kedua tautan dari jendela privat. Periksa notebook, coba prediksi tunggal dan perbandingan tiga model. Periksa log aplikasi bila ada kesalahan dependensi.
5. Cantumkan nama, NIM, URL repositori dan URL aplikasi yang berhasil dijalankan dalam satu PDF pengumpulan.
