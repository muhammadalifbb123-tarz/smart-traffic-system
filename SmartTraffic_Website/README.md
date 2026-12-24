# Smart Traffic System — Website Terintegrasi Google Drive

Aplikasi Streamlit untuk menguji model YOLO26n hasil Google Colab pada gambar dan video lalu lintas. Model dapat dimuat dari tautan file Google Drive, sehingga Google Colab tidak perlu terus berjalan setelah training selesai.

## Fitur

- Mengunduh `best.pt` dari tautan berbagi FILE Google Drive.
- Opsi upload `best.pt` manual sebagai cadangan.
- Upload gambar JPG/JPEG/PNG/WEBP untuk deteksi `kendaraan` dan `helm`.
- Visualisasi bounding box, confidence score, dan jumlah objek pada gambar.
- Upload video MP4/AVI/MOV/MKV.
- Tracking kendaraan menggunakan ByteTrack.
- Garis hitung dapat diatur horizontal/vertikal dan posisinya dapat digeser.
- Download gambar dan video hasil anotasi.
- Tombol untuk memuat ulang model dari Drive setelah file model diperbarui.

> Catatan ilmiah: model saat ini hanya memiliki kelas `kendaraan` dan `helm`. Model belum membedakan motor/mobil/bus/truk dan belum menyimpulkan kepatuhan penggunaan helm. Hasil evaluasi Colab yang tercatat: validation mAP50 keseluruhan 92,21%, test mAP50 keseluruhan 93,53%, AP50 kendaraan pada test 87,06%, dan AP50 helm 100% pada hanya 4 objek test. Jangan menyatakan semua kelas telah memenuhi target 91%.

## 1. Hubungkan model dari Google Drive

Model hasil Cell 12 tersimpan di:

```text
MyDrive/SmartTrafficSystem/model/best.pt
```

Agar website dapat mengambilnya, lakukan satu kali pengaturan izin berbagi:

1. Buka Google Drive dan masuk ke `SmartTrafficSystem/model/`.
2. Klik kanan file `best.pt` lalu pilih **Share/Bagikan**.
3. Pada **General access/Akses umum**, pilih **Anyone with the link/Siapa saja yang memiliki link**.
4. Pilih peran **Viewer/Pelihat**, lalu klik **Copy link/Salin link**.
5. Simpan tautan tersebut.

**Penting:** tautan publik memungkinkan siapa pun yang memperoleh tautan mengunduh bobot model. Jangan gunakan cara ini untuk file yang bersifat rahasia. Alternatif yang lebih privat memerlukan integrasi Google Drive API dengan OAuth/Service Account dan konfigurasi kredensial terpisah.

### Saat website dibuka

- Tempel tautan berbagi file `best.pt` di kolom **Tautan file best.pt Google Drive** pada sidebar.
- Website akan mengambil dan memuat model secara otomatis.
- Setelah model baru disimpan dari Colab ke file Drive yang sama, tekan **Muat ulang model dari Drive** di sidebar untuk mengunduh ulang bobot terbaru.
- Jika unduhan Drive gagal, pastikan file dibagikan sebagai **Anyone with the link – Viewer**, lalu klik **Muat ulang model dari Drive**. Sebagai cadangan, unggah `best.pt` secara manual melalui bagian upload pada sidebar.

Tautan harus mengarah ke file `best.pt`, bukan tautan folder Drive.

### Opsional: simpan tautan sebagai Streamlit Secret

Untuk deploy online, agar tautan model sudah terisi saat pengunjung membuka aplikasi:

1. Buka pengaturan aplikasi di Streamlit Community Cloud.
2. Buka bagian **Secrets**.
3. Masukkan:

```toml
GDRIVE_MODEL_URL = "https://drive.google.com/file/d/FILE_ID/view?usp=sharing"
```

Ganti dengan tautan berbagi file `best.pt` milikmu. Jangan masukkan kredensial pribadi Google ke source code atau repository.

## 2. Jalankan di komputer Windows

Pasang Python 3.10 atau 3.11 (disarankan), ekstrak ZIP website, lalu buka Command Prompt di folder aplikasi.

```bash
py -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Browser biasanya terbuka di `http://localhost:8501`.

## 3. Deploy online dengan Streamlit Community Cloud

1. Buat repository GitHub baru, misalnya `smart-traffic-system`.
2. Upload `app.py`, `requirements.txt`, `README.md`, folder `.streamlit/`, dan `.gitignore`.
3. Tidak perlu mengunggah dataset atau `best.pt` ke repository jika memakai integrasi Google Drive.
4. Pastikan file utama bernama `app.py`.
5. Buka https://share.streamlit.io/ dan masuk menggunakan GitHub.
6. Pilih **Create app**, pilih repository, branch, dan main file `app.py`.
7. Klik **Deploy**.
8. Setelah aplikasi berhasil dibuat, buka pengaturan **Secrets** dan isi `GDRIVE_MODEL_URL` seperti contoh di atas.
9. Reboot/redeploy aplikasi. Website akan mengunduh `best.pt` dari Google Drive ketika dimuat.

Streamlit Community Cloud biasanya menjalankan aplikasi dengan CPU. Prediksi gambar relatif ringan, sedangkan video panjang dapat memerlukan waktu lama atau melebihi kapasitas hosting gratis. Maksimum frame dapat diatur di sidebar.

## 4. Cara pengujian

### Gambar

1. Pastikan model aktif dari Google Drive atau upload manual.
2. Buka tab **Uji Gambar**.
3. Upload foto jalan/CCTV. Untuk gambar Google Images, unduh gambarnya dahulu ke perangkat lalu upload, dan gunakan gambar yang boleh dipakai.
4. Periksa bounding box, confidence, dan jumlah kendaraan/helm.
5. Download hasil anotasi jika diperlukan.

### Video

1. Buka tab **Uji Video & Hitung**.
2. Upload video lalu lintas.
3. Pilih orientasi garis: vertikal untuk arus kiri–kanan, horizontal untuk arus atas–bawah.
4. Geser posisi garis agar memotong lintasan kendaraan.
5. Klik **Jalankan deteksi & tracking**.
6. Periksa ID tracking dan jumlah crossing. Jika masih nol, coba orientasi/posisi garis lain dan video yang benar-benar memperlihatkan kendaraan melintasi garis.

Penghitungan hanya menghitung ID tracking yang berpindah sisi garis. ID dapat berubah jika kendaraan tertutup atau hilang dari pandangan, sehingga hasil perlu diuji pada video independen.

## 5. Alur Colab → Drive → Website

```text
Google Colab: training YOLO26n
          |
          v
MyDrive/SmartTrafficSystem/model/best.pt
          |
          v
Google Drive file share link (Viewer)
          |
          v
Streamlit website downloads best.pt
          |
          v
Pengunjung menguji gambar dan video
```

Colab tidak perlu tetap aktif setelah training. Setelah training ulang, timpa/perbarui file `best.pt` di lokasi Drive yang sama lalu tekan tombol **Muat ulang model dari Drive** pada website. Bila Google Drive menghasilkan ID file baru, perbarui tautan di Streamlit Secrets atau sidebar.
