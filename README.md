# Klasifikasi Gerakan Shalat dengan MediaPipe Pose + Hand dan BiLSTM

**"Aplikasi Evaluasi Gerakan Shalat Berbasis Computer Vision pada Perangkat Mobile"**.

Sistem mengenali **10 gerakan shalat** dari video dengan alur berikut:

```
video (15 fps) → MediaPipe Pose (33 titik) + MediaPipe Hand (21 titik/tangan)
→ window 15 frame (1 detik) → fitur 151 per frame → BiLSTM → logika urutan gerakan
→ evaluasi postur berbasis aturan → tampilan hasil
```

Kelas: Duduk di antara Dua Sujud, I'tidal, Qiyam, Qunut, Rukuk, Salam, Sujud, Tahyat Akhir, Tahyat Awal, Takbiratul Ihram.

## Struktur repositori

| File / folder | Isi |
|---|---|
| `anotasi_video.py` | Membuat anotasi detik mulai gerakan inti per video → `anotasi_hasil.csv` |
| `anotasi_hasil.csv` | Anotasi detik mulai gerakan (dipakai untuk membuang window transisi) |
| `ekstraksi_landmark_v3.py` | Ekstraksi landmark MediaPipe Pose + Hand, normalisasi, dan pembuatan window |
| `output_landmark_v4/` | Hasil ekstraksi 270 video: `dataset_windows.npz`, `label_map.json`, `log_deteksi.csv`, `sequences/` |
| `BILSTM_Data_270.ipynb` | Notebook pelatihan BiLSTM di Google Colab (beserta output, log epoch, dan hasil evaluasi) |
| `model_final/` | Model terlatih (`bilstm_final.keras`, `bilstm_final.tflite`), `config_model.json`, grafik, dan hasil evaluasi |
| `Models/` | Model MediaPipe Tasks: `pose_landmarker_lite.task`, `hand_landmarker.task` |
| `uji_realtime_laptop.py` | Aplikasi uji di laptop (webcam atau file video) memakai bobot tersimpan |
| `logika_shalat.py` | Logika urutan gerakan (state machine) dan penghitungan rakaat |
| `evaluasi_gerakan.py` | Evaluasi ketepatan postur berbasis aturan dari landmark |
| `visualisasi_video.py` | Visualisasi hasil pada video |
| `hasil_evaluasi_shalat.png`, `prediksi_log.csv`, `ringkasan_shalat.csv`, `detail_evaluasi.csv` | Contoh hasil inferensi pada video baru (di luar data latih) |

## Dataset

- Data primer: **270 video** gerakan shalat dari **6 subjek** (3 laki-laki, 3 perempuan) di tiga TPQ di Kota Batam,
  direkam dari tiga sudut kamera (depan, kiri, kanan) dalam dua sesi perekaman.
- **Video asli tidak diunggah** karena berisi rekaman wajah subjek. Repositori ini hanya memuat landmark hasil ekstraksi
  (`output_landmark_v4/`).
- Pembagian data **per subjek** (subjek yang sama tidak muncul di dua subset):
  latih = subjek 3–6, validasi = subjek 2, uji = subjek 1.

## Hasil utama (dari `BILSTM_Data_270.ipynb`)

| Data | Akurasi | Macro F1 |
|---|---|---|
| Validasi | 67,28% | 0,6603 |
| Uji (per window) | 67,80% | 0,6731 |
| Uji (rata-rata 3 window terakhir) | 68,06% | 0,6789 |

- Window dipakai: latih 1.097 (3.624 setelah augmentasi), validasi 593, uji 792.
- Model: BiLSTM 64 → BiLSTM 32 → Dense 64 → Softmax 10, dropout 0,4, **156.618 parameter**.
- Pelatihan: Adam (learning rate 0,001), batch size 16, maksimal 100 epoch, early stopping dan checkpoint berdasarkan
  validation macro F1, ReduceLROnPlateau, class weight seimbang, seed 42. Epoch terbaik: 4.
- Perangkat: Google Colab, GPU NVIDIA T4 (lama pelatihan ±9,3 menit).

Detail lengkap ada di output notebook dan di `model_final/hasil_evaluasi.txt`, `model_final/history_training.json`,
`model_final/grafik_training.png`, serta `model_final/confusion_matrix.png`.

## Cara menjalankan

### 1. Instalasi (laptop, Python 3.10–3.12 disarankan)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 2. Ekstraksi landmark (opsional, hasilnya sudah ada di `output_landmark_v4/`)

Letakkan video di folder `video/<nama_kelas>/`, lalu:

```bash
python ekstraksi_landmark_v3.py
```

### 3. Pelatihan (Google Colab)

1. Buka `BILSTM_Data_270.ipynb` di Google Colab dan pilih runtime GPU (T4).
2. Unggah `output_landmark_v4/dataset_windows.npz` dan `anotasi_hasil.csv` ke `/content`.
3. Jalankan sel. Hasilnya tersimpan di `/content/model_final` dan `model_final_bilstm_v4.zip`.

### 4. Uji di laptop (webcam atau video baru)

```bash
python uji_realtime_laptop.py 0 subuh depan                   # webcam
python uji_realtime_laptop.py rekaman.mp4 magrib kiri         # file video
```

Argumen: sumber (`0` = webcam atau path video), nama shalat (subuh/dzuhur/ashar/magrib/isya),
posisi kamera (depan/kiri/kanan). Tekan `Q` atau `Esc` untuk keluar.
Hasil disimpan ke `prediksi_log.csv`, `ringkasan_shalat.csv`, `detail_evaluasi.csv`, dan `hasil_evaluasi_shalat.png`.

## Referensi pustaka dan model

- MediaPipe Pose Landmarker dan Hand Landmarker (Google), https://github.com/google-ai-edge/mediapipe
- TensorFlow / Keras, https://github.com/tensorflow/tensorflow
- scikit-learn (metrik evaluasi, class weight), https://github.com/scikit-learn/scikit-learn

## Pernyataan penggunaan AI

<menggunakan claude untuk semua code dan laporan di bantu Chat GPT untuk merapikan kalimat>
