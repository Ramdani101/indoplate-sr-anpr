# Pembagian Tugas Tim (5 Orang): Proyek ANPR Super-Resolution & Klasifikasi EV

Agar pengerjaan proyek berjalan cepat, paralel, dan minim hambatan (*bottleneck*), tim dibagi menjadi **5 peran spesialis** yang memetakan langsung arsitektur *Cascaded Pipeline* sistem. Setiap anggota memiliki tanggung jawab modul, skrip, serta metrik evaluasi spesifik yang harus diserahkan pada tahap integrasi.

---

## 1. Struktur Peran & Tanggung Jawab Teknis

### Anggota 1: Data & Augmentation Engineer
*Fokus Utama: Ketersediaan, kualitas, dan variasi dataset untuk seluruh tim.*

* **Pengumpulan Dataset Utama:** Mengunduh dan menggabungkan dataset plat nomor Indonesia dari Roboflow Universe dan Kaggle (target minimal $1.500\text{--}3.000$ gambar) serta memastikan format anotasi seragam (format YOLO).
* **Sintesis Data Kendaraan Listrik (*Synthetic EV Data*):** Membuat skrip otomatis (OpenCV) untuk menambahkan strip biru standar Korlantas pada $300\text{--}500$ gambar plat biasa agar kelas `plat_ev` seimbang.
* **Pembangunan *Degradation Pipeline* (Untuk SR):** Memotong (*crop*) plat nomor beresolusi tinggi sebagai *Ground Truth* (HR), lalu membuat skrip degradasi acak (*motion blur*, *Gaussian blur*, *downsampling*, *JPEG compression*) untuk menghasilkan pasangan dataset *Low-Resolution* (LR).
* **Dataset Uji *End-to-End*:** Menyiapkan $100\text{--}200$ potongan gambar/video uji lengkap dengan anotasi teks plat nomor asli sebagai standar pengujian akurasi OCR (*Character Error Rate*).

### Anggota 2: Object Detection & Geometric Preprocessing Engineer
*Fokus Utama: Lokalisasi plat nomor, klasifikasi EV/ICE, dan pelurusan sudut plat.*

* **Pelatihan Detektor Objek:** Melatih model **YOLOv8n** atau **YOLOv11n** dengan 2 kelas (`0: plat_ice`, `1: plat_ev`).
* **Evaluasi Deteksi:** Mengukur performa model menggunakan metrik **mAP@50**, *Precision*, dan *Recall*, khususnya memastikan tidak ada kesalahan klasifikasi antara plat biasa dan plat berstrip biru.
* **Modul *Cropping* & *Perspective Warping*:** Membangun fungsi pemotongan area plat (*Region of Interest* / ROI) dengan *padding* yang tepat, serta menambahkan koreksi perspektif (*deskewing*) agar plat yang miring menjadi lurus horizontal sebelum masuk ke tahap berikutnya.
* **Ekspor Model:** Menyediakan bobot model terbaik (`best.pt` dan versi `.onnx`) untuk tahap integrasi.

### Anggota 3: Super-Resolution (SR) Specialist
*Fokus Utama: Peningkatan resolusi citra plat buram tanpa merusak struktur karakter.*

* **Eksperimen & Pelatihan Model SR:** Memilih dan melatih arsitektur SR ringan (seperti **EDSR-light**, **SwinIR-light**, atau **Real-ESRGAN compact**) menggunakan pasangan dataset LR–HR dari Anggota 1.
* **Optimasi *Loss Function*:** Mengonfigurasi kombinasi *L1 Loss* dan *Perceptual Loss (VGG)* agar tepi huruf dan angka tetap tajam dan tidak mengalami halusinasi bentuk.
* **Evaluasi Kualitas Citra:** Melakukan pengujian komparatif antara metode standar (*Bicubic Upsampling*) dengan model SR terlatih menggunakan metrik **PSNR** dan **SSIM**.
* **Ekspor Model:** Mengonversi model SR ke format `.onnx` dan memastikan latensi inferensi untuk satu *crop* plat berada di bawah $15\text{--}20\text{ ms}$.

### Anggota 4: OCR & Heuristic Post-Processing Engineer
*Fokus Utama: Ekstraksi teks yang akurat dan koreksi karakter berbasis aturan TNKB.*

* **Integrasi Mesin OCR:** Mengimplementasikan **PaddleOCR (PP-OCRv4)** (atau PARSeq) untuk membaca karakter dari potongan citra plat nomor.
* **Algoritma *Post-Processing* (Regex TNKB):** Membangun modul validasi berbasis *Regular Expression* format plat Indonesia (`^[A-Z]{1,2}\s?\d{1,4}\s?[A-Z]{1,3}$`) untuk mengoreksi kesalahan bacaan klasik (misal: mengonversi `O` menjadi `0` atau `S` menjadi `5` pada blok angka, serta `8` menjadi `B` pada blok huruf).
* **Studi Ablasi (*Ablation Study*):** Mengukur dan membandingkan nilai **Character Error Rate (CER)** pada dua skenario: citra buram langsung ke OCR vs. citra buram yang telah melewati model SR dari Anggota 3.

### Anggota 5: System Integrator, Real-Time Optimizer & UI/Demo Lead
*Fokus Utama: Penggabungan seluruh modul, optimasi FPS, dan antarmuka presentasi.*

* **Arsitektur Pipeline Utama:** Menyusun kerangka kode utama (*main pipeline*) yang menghubungkan kamera/video $\rightarrow$ YOLO $\rightarrow$ SR $\rightarrow$ OCR secara berurutan.
* **Akselerasi *Real-Time*:** Mengoptimalkan seluruh inferensi menggunakan **ONNX Runtime** (CUDA/OpenVINO) serta mengimplementasikan logika *Conditional SR* (opsional sesuai rubrik) agar sistem stabil di atas $15\text{--}25\text{ FPS}$.
* **Pembangunan Dashboard Demo:** Membuat antarmuka visual (menggunakan OpenCV/Streamlit/PyQt) yang menampilkan *live stream* kamera, indikator FPS, log riwayat kendaraan, serta **panel perbandingan visual 3 kotak** (*Raw Crop* vs. *Bicubic* vs. *Hasil SR*).
* **Manajemen Repositori & Laporan:** Mengelola struktur repositori Git tim dan mengompilasi seluruh grafik/tabel metrik dari Anggota 1–4 ke dalam laporan akhir.

---

## 2. Alur Kerja Paralel & Jadwal Mingguan (4 Minggu)

Agar Anggota 3 dan Anggota 4 tidak perlu menunggu Anggota 2 selesai melatih YOLO di minggu pertama, seluruh tim bekerja secara paralel menggunakan kontrak antarmuka (*input/output format*) yang telah disepakati sejak Hari ke-1.

| Minggu | Anggota 1 (Data) | Anggota 2 (Deteksi & EV) | Anggota 3 (Super-Res) | Anggota 4 (OCR & Regex) | Anggota 5 (Integrasi & UI) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Minggu 1** | Kumpulkan dataset publik, gabungkan label, dan buat skrip *synthetic EV strip*. | Siapkan skrip pelatihan YOLOv8n dan eksperimen *baseline* deteksi. | Siapkan arsitektur model SR dan skrip perhitungan metrik PSNR/SSIM. | Bangun modul PaddleOCR + fungsi koreksi Regex plat Indonesia. | Buat kerangka repositori Git, *template* UI demo, dan *video stream reader*. |
| **Minggu 2** | **Handoff 1:** Serahkan dataset deteksi ke A2, dan dataset pasangan LR–HR ke A3. | Latih model YOLOv8n (`plat_ice` & `plat_ev`) + bangun fungsi *perspective warping*. | Mulai pelatihan model SR menggunakan dataset LR–HR dari A1. | Uji akurasi OCR + Regex pada dataset HR bersih untuk mendapatkan *baseline* CER. | Integrasikan modul A2 + A4 terlebih dahulu menjadi *Baseline Pipeline* (tanpa SR). |
| **Minggu 3** | Siapkan video uji jalan raya/parkiran untuk simulasi *real-time* dan data *ground truth* uji. | **Handoff 2:** Serahkan model YOLO terbaik (`.onnx`) & hitung mAP@50. | **Handoff 3:** Serahkan model SR terbaik (`.onnx`) & tabel PSNR/SSIM. | **Handoff 4:** Uji CER *Before vs After SR* menggunakan output model dari A3. | Sisipkan modul SR (A3) ke dalam *pipeline* utama dan optimasi dengan ONNX Runtime. |
| **Minggu 4** | Bantu pengujian lapangan / pengambilan rekaman *webcam* untuk validasi akhir. | Validasi performa deteksi pada *stream* video akhir dan bantu penulisan bab deteksi. | Finalisasi visualisasi perbandingan *Raw vs Bicubic vs SR* untuk laporan. | Finalisasi tabel analisis penurunan *Character Error Rate* (CER). | Finalisasi dashboard UI, uji kestabilan FPS *real-time*, dan gladi bersih demo. |

---

## 3. Standar Kontrak Antarmuka (*Interface Contract*) Tim

Untuk mencegah konflik kode saat tahap penggabungan di Minggu ke-2 dan ke-3, seluruh anggota wajib mematuhi standar format data berikut:

1. **Format Pertukaran Citra Antar-Modul:**
   Seluruh fungsi pemrosesan citra menggunakan format array NumPy standar OpenCV dengan urutan kanal warna **BGR** (`uint8`, rentang nilai piksel $0\text{--}255$). Konversi ke RGB atau normalisasi tensor ($0.0\text{--}1.0$) dilakukan di dalam masing-masing *wrapper* fungsi modul.
2. **Standar Keluaran Deteksi (Anggota 2 $\rightarrow$ Anggota 5):**
   Fungsi deteksi mengembalikan *list of dictionaries* untuk setiap *frame*:
   ```python
   {
       "bbox": [x1, y1, x2, y2],       # Koordinat integer
       "class_name": "plat_ev",        # "plat_ice" atau "plat_ev"
       "confidence": 0.92,             # Float
       "cropped_plate": np.ndarray     # Citra hasil crop & perspective warp
   }
   ```
3. **Standar Keluaran Super-Resolution (Anggota 3 $\rightarrow$ Anggota 4 & 5):**
   Fungsi SR menerima `cropped_plate` (BGR) dan mengembalikan citra beresolusi $2\times$ atau $4\times$ lebih besar dalam format BGR (`np.ndarray`) dengan dimensi yang konsisten.
4. **Standar Keluaran OCR (Anggota 4 $\rightarrow$ Anggota 5):**
   Fungsi OCR menerima citra hasil SR dan mengembalikan tuple `(raw_text, cleaned_text, ocr_confidence)`.
