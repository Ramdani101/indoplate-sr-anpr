# Blueprint Eksekusi Proyek: Real-Time License Plate Super-Resolution, OCR, dan Klasifikasi Kendaraan Listrik

Dokumen ini merupakan panduan teknis end-to-end untuk membangun sistem *Automatic Number Plate Recognition* (ANPR) berbasis *Computer Vision* yang dilengkapi dengan modul *Super-Resolution* (SR), ekstraksi karakter (*Optical Character Recognition* / OCR), serta klasifikasi jenis kendaraan (Kendaraan Listrik / EV vs. Kendaraan Konvensional / ICE) secara *real-time*.

---

## 1. Mengapa Arsitektur Ini Lebih Efektif dan *Worth It*?

Pendekatan naif yang sering dilakukan pada proyek serupa adalah menjalankan model *Super-Resolution* pada seluruh *frame* kamera, lalu melatih model klasifikasi berat secara terpisah. Pendekatan tersebut hampir selalu gagal mencapai performa *real-time* dan rentan menghasilkan pembacaan OCR yang keliru.

Arsitektur **Cascaded Pipeline (Pemrosesan Berantai Berbasis ROI)** yang direkomendasikan di sini jauh lebih unggul dan *worth it* karena empat alasan teknis utama:

1. **Efisiensi Komputasi & Latensi Rendah (*Real-Time Capable*):**
   Model *Super-Resolution* memiliki kompleksitas komputasi yang tinggi. Menjalankan SR pada citra penuh beresolusi $1920 \times 1080$ piksel akan membuat *frame rate* anjlok di bawah $1\text{ FPS}$. Dengan mendeteksi lokasi plat terlebih dahulu dan memotongnya (*cropping* menjadi ukuran sekitar $64 \times 20$ piksel), beban komputasi model SR berkurang lebih dari $95\%$, sehingga sistem mampu berjalan mulus pada $15\text{--}30\text{ FPS}$.
2. **Mencegah Halusinasi Tekstur pada OCR:**
   Model SR generatif umum (seperti Real-ESRGAN standar) sering "menebak" piksel dan mengubah struktur huruf (misalnya huruf `B` direkonstruksi menjadi angka `8`). Dengan melatih model SR secara khusus menggunakan *degradation pipeline* yang mensimulasikan *motion blur* dan kompresi kamera pada font plat nomor Indonesia, model fokus memulihkan struktur geometris karakter, bukan sekadar menghaluskan gambar.
3. **Klasifikasi EV Tanpa *Overhead* Komputasi:**
   Berdasarkan regulasi TNKB Indonesia (Perpol No. 7 Tahun 2021), identitas utama kendaraan listrik adalah **strip berwarna biru pada bagian bawah plat nomor**. Menggabungkan deteksi kelas (`plat_ice` dan `plat_ev`) langsung ke dalam model detektor objek utama (YOLO) menghilangkan kebutuhan akan model klasifikasi tambahan (seperti ResNet), sehingga menghemat memori GPU dan memangkas waktu inferensi.
4. **Dapat Diukur Secara Objektif (*Scientifically Measurable*):**
   Arsitektur modular memungkinkan setiap komponen dievaluasi secara terpisah maupun terintegrasi menggunakan metrik standar industri: *Mean Average Precision* (mAP) untuk deteksi, PSNR/SSIM untuk kualitas resolusi citra, *Character Error Rate* (CER) untuk akurasi OCR, dan FPS untuk kecepatan *real-time*.

---

## 2. Desain Arsitektur Sistem (*Cascaded Pipeline*)

Alur pemrosesan data untuk setiap *frame* video yang masuk dari kamera/webcam dirancang sebagai berikut:

```text
[Input Frame Kamera / Video Stream]
                │
                ▼
┌───────────────────────────────────────────────────────────┐
│ TAHAP 1: Deteksi Objek & Klasifikasi Awal (YOLOv8n / 11n) │
│ • Output: Koordinat Bounding Box Plat                     │
│ • Output: Kelas Kendaraan (plat_ice vs plat_ev)           │
└───────────────┬───────────────────────────────────────────┘
                │ (Cropping ROI & Perspective Correction)
                ▼
┌───────────────────────────────────────────────────────────┐
│ TAHAP 2: Peningkatan Resolusi (Lightweight SR Model)      │
│ • Contoh: EDSR / SwinIR-Light / Fine-tuned Real-ESRGAN    │
│ • Upscaling 2x atau 4x (misal: 64x20 px -> 256x80 px)     │
└───────────────┬───────────────────────────────────────────┘
                │ (Citra Plat Tajam)
                ▼
┌───────────────────────────────────────────────────────────┐
│ TAHAP 3: Ekstraksi Teks & Validasi (PP-OCRv4 + Regex)     │
│ • Membaca karakter alfanumerik plat nomor                 │
│ • Koreksi heuristik format TNKB Indonesia                 │
└───────────────┬───────────────────────────────────────────┘
                │
                ▼
[Output Akhir: Visualisasi Bounding Box, Nomor Plat, & Status EV]
```

---

## 3. Strategi Pengumpulan & Persiapan Dataset

Keberhasilan model sangat bergantung pada kesesuaian dataset dengan karakteristik visual plat nomor di Indonesia (latar hitam tulisan putih, latar putih tulisan hitam, serta aksen strip biru untuk EV).

### A. Sumber Dataset Publik (Web)
Anda tidak perlu mengambil ribuan foto dari nol. Gunakan repositori dataset terbuka berikut sebagai fondasi:
1. **Roboflow Universe:**
   * Cari dengan kata kunci: `"Indonesian License Plate"`, `"Plat Nomor Indonesia"`, atau `"TNKB Indonesia"`.
   * Pilih dataset yang memiliki anotasi format YOLO dengan variasi sudut pengambilan gambar (*skewed*), pencahayaan siang/malam, dan jarak yang bervariasi (targetkan minimal $1.500\text{--}3.000$ gambar).
2. **Kaggle:**
   * Cari dataset dengan kata kunci `"Indonesia Vehicle License Plate"` atau `"Indonesian Plate Recognition"`. Dataset di Kaggle sering kali sudah menyertakan label teks (*ground truth* untuk pelatihan/evaluasi OCR).

### B. Penanganan Ketimpangan Data Plat Listrik (*Synthetic EV Augmentation*)
Jumlah gambar plat nomor kendaraan listrik di dataset publik biasanya masih sedikit. Untuk mengatasinya:
* Ambil $300\text{--}500$ gambar plat nomor biasa (dasar putih/hitam) dari dataset yang sudah diunduh.
* Gunakan skrip Python (OpenCV) untuk menambahkan persegi panjang berwarna biru khas TNKB listrik (`BGR: (200, 80, 0)` dengan sedikit variasi pencahayaan dan *blending*) pada $20\%$ area bagian bawah *bounding box* plat nomor.
* Beri label gambar hasil augmentasi ini sebagai kelas `plat_ev`.

### C. Pembuatan Dataset Pasangan untuk *Super-Resolution* (LR - HR)
Model SR membutuhkan pasangan gambar **Low-Resolution (LR)** sebagai input dan **High-Resolution (HR)** sebagai target (*ground truth*).
1. Potong (*crop*) seluruh area plat nomor yang tajam dan berukuran besar (lebar $> 160\text{ px}$) dari dataset utama. Kumpulan potongan ini menjadi **Dataset HR**.
2. Bangun **Degradation Pipeline** menggunakan pustaka `Albumentations` atau `OpenCV` untuk menghasilkan **Dataset LR** dari gambar HR secara otomatis. Jangan hanya menggunakan *resize* biasa; terapkan kombinasi degradasi berikut secara acak:
   * *Downsampling* (memperkecil ukuran gambar sebesar faktor $2\times$ atau $4\times$).
   * *Motion Blur* (mensimulasikan kendaraan yang sedang bergerak).
   * *Gaussian Blur* (mensimulasikan lensa kamera yang kurang fokus).
   * *JPEG Compression Noise* (mensimulasikan artefak kompresi aliran video *webcam*/CCTV).

---

## 4. Tahapan Eksekusi Proyek (Roadmap 4 Fase)

### Fase 1: Pembangunan *Baseline* (Deteksi, Klasifikasi EV, & OCR)
*Tujuan: Memastikan alur deteksi dan pembacaan teks berjalan end-to-end sebelum menambahkan kompleksitas Super-Resolution.*
1. Siapkan dataset dengan 2 kelas: `0: plat_ice` dan `1: plat_ev`.
2. Latih model **YOLOv8n** (varian *Nano* agar ringan untuk *real-time*) selama $50\text{--}100\text{ epochs}$.
3. Integrasikan hasil *crop* dari YOLO ke modul **PaddleOCR (PP-OCRv4)** (gunakan konfigurasi bahasa Inggris/Latin karena karakter plat Indonesia menggunakan alfanumerik standar).
4. Tambahkan fungsi *post-processing* berbasis **Regex** format plat Indonesia (`^[A-Z]{1,2}\s?\d{1,4}\s?[A-Z]{1,3}$`) untuk memperbaiki ambiguitas karakter berdasarkan posisinya (contoh: karakter pada blok tengah dipaksa menjadi angka sehingga `O` dikoreksi menjadi `0` dan `S` menjadi `5`).

### Fase 2: Pelatihan Model *Super-Resolution*
*Tujuan: Melatih model yang mampu memulihkan ketajaman huruf pada citra plat yang buram dan beresolusi rendah.*
1. Pilih arsitektur SR yang ringan agar tidak menjadi *bottleneck*, seperti **EDSR (Enhanced Deep Residual Networks)** versi ringan, **SRResNet**, atau **Real-ESRGAN (varian anime/compact)** yang di-*fine-tune*.
2. Latih model menggunakan pasangan data **LR - HR** dari Fase Persiapan Dataset.
3. **Konfigurasi Loss Function:** Gunakan kombinasi **L1 Loss** (untuk akurasi piksel) dan **Perceptual Loss / VGG Loss** (untuk menjaga ketajaman tepi huruf dan mencegah hasil gambar terlihat kabur).
4. Validasi hasil pelatihan dengan menghitung nilai **PSNR** dan **SSIM** pada data uji, lalu bandingkan hasilnya dengan metode interpolasi *Bicubic*.

### Fase 3: Integrasi & Penyelarasan *Pipeline*
*Tujuan: Menggabungkan model SR ke dalam sistem utama dan memastikan SR benar-benar membantu akurasi OCR.*
1. Sisipkan model SR terlatih di antara output *crop* YOLO dan input PaddleOCR.
2. Tambahkan modul **Perspective Transform (Warping)** sederhana sebelum masuk ke SR jika sudut kemiringan plat terlalu ekstrem, sehingga teks berada pada posisi horizontal yang ideal.
3. Lakukan pengujian komparatif (*Ablation Study*): uji video dengan resolusi rendah/jarak jauh menggunakan dua skenario (Tanpa SR vs. Dengan SR), lalu catat selisih penurunan *Character Error Rate* (CER).
4. *(Opsional berdasarkan rubrik penilaian)*: Terapkan logika *Conditional SR* (hanya menjalankan SR jika lebar *crop* plat $< 150\text{ px}$) untuk memaksimalkan FPS, atau biarkan aktif terus-menerus jika penguji mewajibkan setiap deteksi melewati modul SR.

### Fase 4: Optimasi *Real-Time* & Pembangunan Antarmuka Demo
*Tujuan: Memastikan sistem berjalan mulus saat demonstrasi langsung dan memvisualisasikan kinerja setiap modul secara jelas.*
1. **Akselerasi Inferensi:** Ekspor model YOLO dan model SR ke format **ONNX** (`.onnx`), lalu jalankan menggunakan **ONNX Runtime** (dengan *execution provider* CUDA jika memakai GPU NVIDIA, atau OpenVINO jika memakai CPU Intel). Langkah ini umumnya meningkatkan kecepatan inferensi sebesar $2\times$ hingga $3\times$.
2. **Pengembangan Dashboard Demo:** Gunakan OpenCV, Streamlit, atau PyQt untuk membangun tampilan antarmuka presentasi yang memuat 4 elemen informasi utama:
   * **Layar Utama:** *Live stream* kamera dengan *bounding box* berwarna berbeda (misal hijau untuk `plat_ice`, biru untuk `plat_ev`) beserta teks nomor plat dan indikator FPS.
   * **Panel Perbandingan Visual (Krusial untuk Penilaian):** Menampilkan 3 kotak kecil secara berdampingan untuk plat yang sedang terdeteksi:
     1. *Raw Crop* (input asli yang kecil/buram).
     2. *Bicubic Upscale* (pembanding standar).
     3. *Super-Resolution Output* (hasil rekonstruksi model Anda).
   * **Panel Log Hasil:** Daftar riwayat plat nomor yang berhasil dibaca beserta status jenis kendaraannya.

---

## 5. Ringkasan Metrik Evaluasi untuk Laporan Akhir

Gunakan tabel metrik berikut sebagai standar pembuktian keberhasilan sistem dalam laporan atau presentasi akhir:

| Komponen Sistem | Metrik Evaluasi | Target / Indikator Keberhasilan |
| :--- | :--- | :--- |
| **Deteksi & Klasifikasi EV** | mAP@50 & Precision/Recall | mAP@50 $> 90\%$; mampu membedakan strip biru EV dengan akurat. |
| **Modul Super-Resolution** | PSNR (dB) & SSIM | Nilai PSNR dan SSIM lebih tinggi dibandingkan metode *Bicubic Upsampling*. |
| **Modul OCR (End-to-End)** | Character Error Rate (CER) | Terjadi penurunan nilai CER yang signifikan setelah citra melewati modul SR. |
| **Performa Sistem** | Latency (ms) & FPS | Mampu berjalan stabil secara *real-time* ($\ge 15\text{ FPS}$ pada video *stream*). |
