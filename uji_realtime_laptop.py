"""
UJI MODEL DI LAPTOP (REAL-TIME WEBCAM ATAU FILE VIDEO)
=======================================================
Alur sama persis dengan training:
  frame (15 fps) -> MediaPipe Pose + Hand (crop wrist) -> buffer 15 frame
  -> normalisasi per window -> fitur (sudut, kecepatan, dll) -> standarisasi
  -> model (TFLite atau Keras) -> penghalusan prediksi -> tampil di layar

Letakkan file ini di folder Skripsi_sholat (sejajar ekstraksi_landmark_v3.py),
lalu taruh isi model_final_bilstm.zip di folder model_final/.

Cara pakai (jumlah rakaat otomatis dari nama shalat; posisi kamera: depan / kiri / kanan):
    python uji_realtime_laptop.py shalat_magrib_kiri.MOV   # shalat & kamera dibaca dari nama file
    python uji_realtime_laptop.py rekaman.mp4 isya depan   # ditulis langsung
    python uji_realtime_laptop.py 0 subuh kanan            # webcam
  Jika nama shalat / posisi kamera tidak ditemukan, program menanyakannya di terminal.

Hasil:
    prediksi_log.csv           tebakan model per window + gerakan hasil logika urutan
    ringkasan_shalat.csv       daftar gerakan per rakaat + hasil evaluasi postur
    hasil_evaluasi_shalat.png  layar hasil evaluasi (kesesuaian gerakan, per rakaat)

Tombol: Q / ESC = keluar
"""

import os
import sys
import json
import time
from collections import deque

import cv2
import numpy as np

import ekstraksi_landmark_v3 as ek   # fungsi MediaPipe & normalisasi yang SAMA dengan ekstraksi
from logika_shalat import PengurutShalat, NAMA_TAMPIL
import evaluasi_gerakan as ev        # logika evaluasi postur (aturan dari landmark)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model_final")
CONFIG_PATH = os.path.join(MODEL_DIR, "config_model.json")
TFLITE_PATH = os.path.join(MODEL_DIR, "bilstm_final.tflite")
KERAS_PATH = os.path.join(MODEL_DIR, "bilstm_final.keras")

DISPLAY_HEIGHT = 600     # kecilkan jika jendela terpotong layar
SIMPAN_LOG = True       # simpan log & ringkasan ke CSV
# Pengaturan logika urutan (lihat logika_shalat.py)
STABIL_DETIK = 0.5      # gerakan baru diterima jika stabil selama ini
LOMPAT_DETIK = 2.0      # gerakan yang melompati urutan harus stabil lebih lama
MIN_PROB = 0.6          # keyakinan minimal kelompok posisi
# Salam = masih duduk akhir tetapi kepala menoleh lebih dari ambang ini
# (selisih hidung terhadap tengah telinga, dibagi lebar bahu, dibanding awal duduk)
AMBANG_TOLEH = 0.025   # dari data uji nyata: kepala diam ~0.005, saat salam ~0.03-0.05
# Mode Pembelajaran = teguran suara saat gerakan kurang tepat; Mode Silent = tanpa suara
MODE_SUARA = True       # teguran suara bahasa Indonesia (lihat class Suara); False = Mode Silent
DETIK_SEBELUM_TEGURAN = 0.5   # teguran suara jika gerakan kurang tepat selama ini
HAND_CROP_REALTIME = True     # False = lebih ringan/cepat (deteksi tangan crop dimatikan)
LEBAR_PANEL = 330       # lebar panel informasi di kanan video (piksel)
TAMPIL_WAJAH = True     # gambar 11 titik wajah (hidung, mata, telinga, mulut) dari MediaPipe Pose

# Confidence MediaPipe KHUSUS uji realtime (tidak mengubah ekstraksi_landmark_v3.py).
# 0.3 = lebih mudah mendeteksi tubuh/tangan (mis. saat sujud), tetapi bisa lebih berisik.
# Isi None untuk memakai nilai yang sama dengan ekstraksi (0.5).
POSE_DET_CONF = 0.3
POSE_PRES_CONF = 0.3
POSE_TRACK_CONF = 0.3
HAND_DET_CONF = 0.3
HAND_PRES_CONF = 0.3
HAND_TRACK_CONF = 0.3

# ============================================================
# KONFIGURASI MODEL
# ============================================================
with open(CONFIG_PATH, encoding="utf-8") as f:
    CFG = json.load(f)
KELAS = CFG["kelas"]
WINDOW = CFG["window_frame"]
FPS = CFG["fps_proses"]
MU = np.array(CFG["mean"], dtype=np.float32)
SD = np.array(CFG["std"], dtype=np.float32)
uf = CFG["urutan_fitur"]
USE_HAND = uf.get("tangan_kiri_xy") is not None
USE_ANGLE = uf.get("sudut_dan_posisi") is not None
USE_VELOCITY = uf.get("kecepatan_pose") is not None
USE_TELUNJUK = uf.get("telunjuk") is not None
assert ek.WINDOW == WINDOW, "WINDOW di ekstraksi_landmark_v3.py harus sama dengan model"

# ============================================================
# FITUR (SAMA DENGAN build_features DI SKRIP TRAINING)
# ============================================================
NOSE, L_EAR, R_EAR = 0, 7, 8
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28


def angle(a, b, c):
    ba, bc = a - b, c - b
    cos = np.sum(ba * bc, -1) / (np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1) + 1e-6)
    return np.arccos(np.clip(cos, -1, 1)) / np.pi


def skor_telunjuk(X):
    """Sama dengan skrip training: (N, T, 152) -> (N, T, 2)."""
    out = []
    for a, flag in ((66, 150), (108, 151)):
        h = X[..., a:a + 42].reshape(*X.shape[:-1], 21, 2)
        sc = np.linalg.norm(h[..., 9, :] - h[..., 0, :], axis=-1) + 1e-6
        tel = np.linalg.norm(h[..., 8, :] - h[..., 0, :], axis=-1) / sc
        lain = np.mean([np.linalg.norm(h[..., t, :] - h[..., 0, :], axis=-1) for t in (12, 16, 20)], 0) / sc
        out.append(np.where(X[..., flag] > 0.5, np.clip(tel - lain, -1.5, 1.5), 0.0))
    return np.stack(out, -1)


def build_features(X):
    """X (N, T, 152) -> (N, T, F)."""
    vm = np.any(X[..., :66] != 0, axis=-1)
    pose = X[..., :66].reshape(*X.shape[:-1], 33, 2)
    feats = [X[..., :66]]
    if USE_HAND:
        feats.append(X[..., 66:152])
    if USE_ANGLE:
        P = lambda i: pose[..., i, :]
        sh_mid = (P(L_SH) + P(R_SH)) / 2
        hip_mid = (P(L_HIP) + P(R_HIP)) / 2
        trunk = sh_mid - hip_mid
        ang = [
            angle(P(L_SH), P(L_EL), P(L_WR)), angle(P(R_SH), P(R_EL), P(R_WR)),
            angle(P(L_EL), P(L_SH), P(L_HIP)), angle(P(R_EL), P(R_SH), P(R_HIP)),
            angle(P(L_SH), P(L_HIP), P(L_KN)), angle(P(R_SH), P(R_HIP), P(R_KN)),
            angle(P(L_HIP), P(L_KN), P(L_AN)), angle(P(R_HIP), P(R_KN), P(R_AN)),
            np.arctan2(np.abs(trunk[..., 0]), -trunk[..., 1]) / np.pi,
            P(NOSE)[..., 0] - (P(L_EAR)[..., 0] + P(R_EAR)[..., 0]) / 2,
            P(L_WR)[..., 1] - P(L_SH)[..., 1], P(R_WR)[..., 1] - P(R_SH)[..., 1],
            P(NOSE)[..., 1] - hip_mid[..., 1],
            P(L_SH)[..., 1] - P(R_SH)[..., 1],
            P(L_HIP)[..., 1] - P(R_HIP)[..., 1],
            trunk[..., 0],
            P(L_KN)[..., 1] / 2 + P(R_KN)[..., 1] / 2 - hip_mid[..., 1],
        ]
        feats.append(np.stack(ang, -1))
    if USE_VELOCITY:
        vel = np.zeros_like(X[..., :66])
        both = vm[:, 1:] & vm[:, :-1]
        vel[:, 1:] = (X[:, 1:, :66] - X[:, :-1, :66]) * both[..., None]
        feats.append(vel)
    if USE_TELUNJUK:
        feats.append(skor_telunjuk(X))
    F = np.concatenate(feats, -1).astype(np.float32)
    F[~vm] = 0.0
    return F, vm


def siapkan_input(buf_pose, buf_left, buf_right):
    """Buffer mentah (piksel) -> input model (1, WINDOW, F), atau None jika frame valid kurang."""
    valid = [p is not None for p in buf_pose]
    seq, valid_after, scale = ek.build_sequence(list(buf_pose), list(buf_left), list(buf_right), valid)
    if valid_after.mean() < ek.MIN_VALID_RATIO:
        return None
    X = ek.apply_scale(seq, valid_after, scale)[None]          # (1, WINDOW, 152)
    F, vm = build_features(X)
    assert F.shape[-1] == MU.shape[0], f"Jumlah fitur {F.shape[-1]} != model {MU.shape[0]}"
    F = (F - MU) / SD
    F[~vm] = 0.0
    return F.astype(np.float32)


# ============================================================
# MODEL
# ============================================================
def muat_model():
    if os.path.exists(TFLITE_PATH):
        try:
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError:
                import tensorflow as tf
                Interpreter = tf.lite.Interpreter
            it = Interpreter(model_path=TFLITE_PATH)
            it.allocate_tensors()
            i_in, i_out = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]

            def prediksi(x):
                it.set_tensor(i_in, x)
                it.invoke()
                return it.get_tensor(i_out)[0]
            prediksi(np.zeros((1, WINDOW, MU.shape[0]), np.float32))   # tes sekali
            print("Model: TFLite")
            return prediksi
        except Exception as err:
            print("TFLite gagal dipakai:", str(err)[:150])
    import tensorflow as tf
    m = tf.keras.models.load_model(KERAS_PATH, compile=False)
    print("Model: Keras (.keras)")
    return lambda x: m.predict(x, verbose=0)[0]


def tulis(img, teks, y, skala, warna, tebal):
    """Tulis teks; ukuran huruf dikecilkan otomatis jika tidak muat."""
    lebar = img.shape[1] - 16
    (tw, _), _ = cv2.getTextSize(teks, 0, skala, tebal)
    if tw > lebar:
        skala *= lebar / tw
    cv2.putText(img, teks, (8, y), 0, skala, warna, tebal)


SHALAT = {"subuh": 2, "dzuhur": 4, "ashar": 4, "magrib": 3, "isya": 4}
EJAAN = {"subuh": ["subuh", "shubuh", "subu"], "dzuhur": ["dzuhur", "zuhur", "dhuhur", "duhur", "zhuhur"],
         "ashar": ["ashar", "asar"], "magrib": ["magrib", "maghrib", "mahgrib"],
         "isya": ["isya", "isha", "isyak"]}


def cari_shalat(teks):
    teks = teks.lower()
    for nama, ejaan in EJAAN.items():
        if any(e in teks for e in ejaan):
            return nama
    return None


def pilih_kamera(sumber, argumen):
    """Posisi kamera dari argumen, lalu dari nama file, lalu ditanyakan di terminal."""
    for teks in (argumen, "" if sumber.isdigit() else os.path.basename(sumber)):
        t = teks.lower()
        for k in ("depan", "kiri", "kanan"):
            if k in t:
                return k
    while True:
        jawab = input("Posisi kamera? (depan / kiri / kanan): ").strip().lower()
        if jawab in ("depan", "kiri", "kanan"):
            return jawab


def pilih_shalat(sumber, argumen):
    """Nama shalat dari argumen, lalu dari nama file, lalu ditanyakan di terminal."""
    nama = cari_shalat(argumen) if argumen else None
    if nama is None and not sumber.isdigit():
        nama = cari_shalat(os.path.basename(sumber))
    while nama is None:
        jawab = input("Shalat apa? (subuh / dzuhur / ashar / magrib / isya): ")
        nama = cari_shalat(jawab)
    return nama, SHALAT[nama]


HIJAU, MERAH, ABU, PUTIH, KUNING = (60, 170, 60), (50, 50, 220), (90, 90, 90), (255, 255, 255), (0, 220, 255)


def tulis_xy(img, teks, x, y, skala, warna, tebal=1, lebar_maks=None):
    lebar_maks = lebar_maks or (img.shape[1] - x - 8)
    (tw, _), _ = cv2.getTextSize(teks, 0, skala, tebal)
    if tw > lebar_maks:
        skala *= lebar_maks / tw
    cv2.putText(img, teks, (x, y), 0, skala, warna, tebal, cv2.LINE_AA)


def tanda(img, x, y, ok, ukuran=9):
    """Gambar centang (ok=True) atau silang (ok=False) berpusat di (x, y)."""
    if ok:
        cv2.line(img, (x - ukuran, y), (x - ukuran // 3, y + ukuran * 2 // 3), HIJAU, 3, cv2.LINE_AA)
        cv2.line(img, (x - ukuran // 3, y + ukuran * 2 // 3), (x + ukuran, y - ukuran), HIJAU, 3, cv2.LINE_AA)
    else:
        cv2.line(img, (x - ukuran, y - ukuran), (x + ukuran, y + ukuran), MERAH, 3, cv2.LINE_AA)
        cv2.line(img, (x - ukuran, y + ukuran), (x + ukuran, y - ukuran), MERAH, 3, cv2.LINE_AA)


def pecah_baris(teks, n=34):
    kata, baris, cur = teks.split(), [], ""
    for k in kata:
        if len(cur) + len(k) + 1 > n and cur:
            baris.append(cur)
            cur = k
        else:
            cur = (cur + " " + k).strip()
    if cur:
        baris.append(cur)
    return baris


class KameraTerbaru:
    """Webcam dibaca di thread terpisah dan hanya frame TERBARU yang dipakai,
    sehingga tampilan tidak tertinggal (tanpa antrean frame lama)."""

    def __init__(self, cap):
        import threading
        self.cap, self.frame, self.ok, self.jalan = cap, None, True, True
        self.kunci = threading.Lock()
        self.baru = threading.Event()
        threading.Thread(target=self._baca, daemon=True).start()

    def _baca(self):
        while self.jalan:
            ok, fr = self.cap.read()
            with self.kunci:
                self.ok, self.frame = ok, fr
            self.baru.set()
            if not ok:
                break

    def read(self):
        self.baru.wait(1.0)
        self.baru.clear()
        with self.kunci:
            return self.ok, (None if self.frame is None else self.frame.copy())

    def release(self):
        self.jalan = False
        self.cap.release()


class Suara:
    """Teguran suara BAHASA INDONESIA (Mode Pembelajaran) tanpa menghentikan video.

    Urutan mesin suara:
      1. pyttsx3 dengan suara Windows bahasa Indonesia (mis. "Microsoft Andika")
         -> pasang dulu: Settings > Time & language > Speech > Add voices > Indonesian
      2. Jika suara Indonesia tidak ditemukan: gTTS (suara Google bahasa Indonesia).
         Butuh internet hanya saat kalimat pertama kali dibuat; hasilnya disimpan di
         folder suara_cache/ sehingga berikutnya bisa tanpa internet.
         -> pip install gTTS playsound3
    """

    def __init__(self, aktif):
        self.aktif, self.antre, self.sudah, self.mesin = False, None, set(), None
        if not aktif:
            return
        import threading, queue
        self.antre = queue.Queue()
        id_suara = self._cari_suara_indonesia()
        if id_suara is not None:
            self.mesin = "pyttsx3"
        else:
            try:
                import gtts, playsound3  # noqa: F401
                self.mesin = "gtts"
            except Exception:
                print("Suara bahasa Indonesia tidak ditemukan.\n"
                      "  Pilihan 1: Settings > Time & language > Speech > Add voices > Indonesian\n"
                      "  Pilihan 2: pip install gTTS playsound3\n"
                      "  Teguran tetap tampil di layar (tanpa suara).")
                return

        def kerja():
            if self.mesin == "pyttsx3":
                import pyttsx3
                m = pyttsx3.init()
                m.setProperty("voice", id_suara)
                m.setProperty("rate", 165)
            while True:
                teks = self.antre.get()
                try:
                    if self.mesin == "pyttsx3":
                        m.say(teks)
                        m.runAndWait()
                    else:
                        self._ucap_gtts(teks)
                except Exception as err:
                    print("Gagal memutar suara:", err)

        threading.Thread(target=kerja, daemon=True).start()
        if self.mesin == "gtts":
            # siapkan semua kalimat teguran di awal agar saat dipakai tidak menunggu internet
            def siapkan():
                import evaluasi_gerakan as evg
                kalimat = set()
                for nama, aturan in ((n, a) for d in evg.ATURAN_KAMERA.values() for n, a in d.items()):
                    for k in aturan:
                        for psn in (k.pesan_min, k.pesan_max):
                            kalimat.add(f"{evg.NAMA_TAMPIL.get(nama, nama)}. {psn}")
                for t in kalimat:
                    try:
                        self._ucap_gtts(t, putar=False)
                    except Exception:
                        break
            threading.Thread(target=siapkan, daemon=True).start()
        self.aktif = True
        print("Suara teguran:", "Windows (bahasa Indonesia)" if self.mesin == "pyttsx3" else "gTTS (bahasa Indonesia)")

    @staticmethod
    def _cari_suara_indonesia():
        try:
            import pyttsx3
            m = pyttsx3.init()
            semua = m.getProperty("voices")
            for v in semua:
                teks = f"{v.id} {v.name} {getattr(v, 'languages', '')}".lower()
                if any(k in teks for k in ("indones", "andika", "gadis", "id-id", "id_id")):
                    return v.id
            print("Suara Windows yang terpasang:", ", ".join(v.name for v in semua) or "-")
        except Exception as err:
            print("pyttsx3 tidak bisa dipakai:", err)
        return None

    @staticmethod
    def _ucap_gtts(teks, putar=True):
        import hashlib
        from gtts import gTTS
        from playsound3 import playsound
        folder = os.path.join(BASE_DIR, "suara_cache")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, hashlib.md5(teks.encode("utf-8")).hexdigest() + ".mp3")
        if not os.path.exists(path):
            gTTS(teks, lang="id").save(path)      # butuh internet sekali saja per kalimat
        if putar:
            playsound(path)

    def ucap(self, teks, kunci=None):
        kunci = kunci or teks
        if self.aktif and kunci not in self.sudah:
            self.sudah.add(kunci)
            self.antre.put(teks)


def gabung_hasil(ringkas, hasil_eval):
    """Gabungkan hasil logika urutan (terdeteksi/terlewat) dengan hasil evaluasi postur."""
    daftar = []
    for c in ringkas:
        if c["gerakan"] == "Peringatan":
            daftar.append(dict(c, evaluasi="PERINGATAN", catatan=c["status"].replace("peringatan: ", "")))
            continue
        if c["status"] == "terdeteksi" or c["status"].startswith("perkiraan"):
            h = hasil_eval.get((c["rakaat"], c["gerakan"], c["ke"]))
            if h is None:
                daftar.append(dict(c, evaluasi="tidak dinilai", catatan=""))
            else:
                daftar.append(dict(c, evaluasi=h["status"], catatan="; ".join(h["pesan"]) or "Sesuai"))
        else:
            daftar.append(dict(c, evaluasi="SALAH", catatan="Gerakan " + c["status"]))
    return daftar


def layar_hasil(daftar, judul_shalat, jumlah_rakaat):
    """Gambar layar hasil seperti desain aplikasi: kesesuaian gerakan + daftar per rakaat."""
    gerakan = [d for d in daftar if d["gerakan"] != "Peringatan"]
    dinilai = [d for d in gerakan if d["evaluasi"] != "tidak dinilai"]
    benar = sum(d["evaluasi"] == "BENAR" for d in dinilai)
    persen = benar / len(dinilai) * 100 if dinilai else 0.0
    W, H = 520, 400 + 90 * len(daftar) + 60 * jumlah_rakaat      # dipotong sesuai isi di akhir
    img = np.full((H, W, 3), 245, np.uint8)
    tulis_xy(img, "HASIL EVALUASI SHALAT", 20, 38, 0.8, (40, 40, 40), 2)
    tulis_xy(img, judul_shalat + f" ({jumlah_rakaat} rakaat)", 20, 66, 0.55, (90, 90, 90), 1)
    # kartu kesesuaian
    cv2.rectangle(img, (15, 85), (W - 15, 300), PUTIH, -1)
    tulis_xy(img, f"Kesesuaian Gerakan: {persen:.0f}%", 30, 115, 0.65, (40, 40, 40), 2)
    c = (W // 2, 200)
    cv2.circle(img, c, 62, (225, 225, 225), 12, cv2.LINE_AA)
    warna = HIJAU if persen >= 75 else ((0, 160, 230) if persen >= 50 else MERAH)
    cv2.ellipse(img, c, (62, 62), -90, 0, 360 * persen / 100, warna, 12, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(f"{persen:.0f}%", 0, 1.1, 3)
    cv2.putText(img, f"{persen:.0f}%", (c[0] - tw // 2, c[1] + th // 2), 0, 1.1, (40, 40, 40), 3, cv2.LINE_AA)
    tulis_xy(img, f"Gerakan benar: {benar} dari {len(dinilai)}", 30, 288, 0.5, (90, 90, 90), 1)
    y = 330
    for r in range(1, jumlah_rakaat + 1):
        tulis_xy(img, f"Rakaat {r}", 20, y, 0.65, (40, 40, 40), 2)
        y += 30
        for d in daftar:
            if d["rakaat"] != r:
                continue
            if d["gerakan"] == "Peringatan":
                tulis_xy(img, "! " + d["catatan"], 30, y, 0.45, MERAH, 1)
                y += 40
                continue
            nama = NAMA_TAMPIL[d["gerakan"]] + (" (ke-2)" if d["ke"] == 2 else "")
            ok = d["evaluasi"] in ("BENAR", "tidak dinilai")
            tanda(img, 38, y - 6, ok)
            tulis_xy(img, nama, 60, y, 0.55, (40, 40, 40), 1)
            ket = "Sempurna" if d["evaluasi"] == "BENAR" else (
                "Tidak dapat dinilai" if d["evaluasi"] == "tidak dinilai" else d["catatan"])
            for i, b in enumerate(pecah_baris(ket, 52)):
                tulis_xy(img, b, 60, y + 20 + 18 * i, 0.45, (90, 90, 90) if ok else MERAH, 1)
            y += 30 + 18 * len(pecah_baris(ket, 52))
        y += 10
    return img[:y + 10], persen, benar, len(dinilai)


def kotak_sudut(P, y, info, x=12):
    """Kotak 'Sudut ... | Ideal ...' (selalu tampil)."""
    nama, nilai, ideal, sesuai, catatan = info
    tinggi_k = 54 + (18 if catatan else 0)
    cv2.rectangle(P, (8, y), (LEBAR_PANEL - 8, y + tinggi_k), (55, 55, 55), -1)
    tulis_xy(P, nama, x + 4, y + 20, 0.45, (200, 200, 200), 1, 140)
    warna = MERAH if sesuai is False else PUTIH
    tulis_xy(P, f"{nilai:.0f}°", x + 4, y + 46, 0.75, warna, 2)
    tulis_xy(P, "Ideal", x + 160, y + 20, 0.45, (200, 200, 200), 1)
    tulis_xy(P, ideal, x + 160, y + 46, 0.6, (120, 255, 120), 2, LEBAR_PANEL - x - 172)
    if catatan:
        tulis_xy(P, "(" + catatan + ")", x + 4, y + 66, 0.4, (160, 160, 160), 1)
    return y + tinggi_k + 12


def panel_info(tinggi, judul_shalat, jumlah_rakaat, st, status_eval, teks_pred, teks_prob,
               daftar_rakaat, teguran_aktif, info=None):
    P = np.full((tinggi, LEBAR_PANEL, 3), 30, np.uint8)
    x = 12
    tulis_xy(P, judul_shalat, x, 30, 0.65, (120, 255, 120), 2)
    if st["rakaat"] == 0:
        tulis_xy(P, "Bersiap", x, 58, 0.55, PUTIH, 1)
        tulis_xy(P, "silakan Takbiratul Ihram", x, 80, 0.5, (200, 200, 200), 1)
        y = 100
        if info:
            y = kotak_sudut(P, y, info)
    else:
        tulis_xy(P, ("Selesai - " if st["selesai"] else "") + f"Rakaat {st['rakaat']}/{jumlah_rakaat}",
                 x, 58, 0.6, KUNING, 2)
        # kotak gerakan (hijau = sesuai, merah = kurang tepat, abu = belum dinilai)
        merah = status_eval is not None and status_eval["status"] == "KURANG TEPAT"
        hijau = status_eval is not None and status_eval["status"] == "BENAR"
        warna = MERAH if merah else (HIJAU if hijau else ABU)
        if merah:
            baris = pecah_baris("; ".join(status_eval["pesan"]), 30)
        elif hijau:
            baris = pecah_baris(status_eval["pesan"][0], 30) if status_eval.get("pesan") else ["Sesuai"]
        elif status_eval is not None and status_eval.get("pesan"):
            baris = pecah_baris("; ".join(status_eval["pesan"]), 30)     # mis. salam: menunggu sisi 2
        else:
            baris = []
        tinggi_kotak = 44 + 22 * max(1, len(baris))
        cv2.rectangle(P, (8, 72), (LEBAR_PANEL - 8, 72 + tinggi_kotak), warna, -1)
        tulis_xy(P, "Gerakan: " + st["teks"], x + 4, 98, 0.6, PUTIH, 2)
        for i, b in enumerate(baris or ["(menilai...)"]):
            tulis_xy(P, ("Teguran: " if merah and i == 0 else "") + b, x + 4, 122 + 22 * i, 0.47, PUTIH, 1)
        y = 72 + tinggi_kotak + 12
        if info:
            y = kotak_sudut(P, y, info)
        if teguran_aktif:
            tulis_xy(P, "Mode Pembelajaran (suara)", x, y + 4, 0.42, (160, 160, 160), 1)
            y += 20
    if st["peringatan"]:
        b = pecah_baris(st["peringatan"], 32)
        cv2.rectangle(P, (8, y), (LEBAR_PANEL - 8, y + 30 + 20 * len(b)), (0, 0, 170), -1)
        tulis_xy(P, "PERINGATAN URUTAN", x + 4, y + 22, 0.5, PUTIH, 2)
        for i, t in enumerate(b):
            tulis_xy(P, t, x + 4, y + 44 + 20 * i, 0.45, PUTIH, 1)
        y += 40 + 20 * len(b)
    # daftar gerakan rakaat ini
    if daftar_rakaat:
        y += 8
        tulis_xy(P, f"Rakaat {st['rakaat']}:", x, y + 10, 0.5, (200, 200, 200), 1)
        y += 22
        for nama, ok, ket in daftar_rakaat[-8:]:
            if y > tinggi - 60:
                break
            tanda(P, x + 10, y + 4, ok, 7)
            tulis_xy(P, nama, x + 28, y + 9, 0.47, PUTIH, 1)
            if ket:
                tulis_xy(P, ket, x + 28, y + 27, 0.4, (150, 150, 255), 1)
                y += 18
            y += 26
    tulis_xy(P, f"model: {teks_pred} {teks_prob}" + ("  (transisi)" if st["transisi"] else ""),
             x, tinggi - 14, 0.42, (150, 150, 150), 1)
    return P


# ============================================================
# MAIN
# ============================================================
def main():
    sumber = sys.argv[1] if len(sys.argv) > 1 else "0"
    nama_shalat, jumlah_rakaat = pilih_shalat(sumber, sys.argv[2] if len(sys.argv) > 2 else "")
    kamera = pilih_kamera(sumber, " ".join(sys.argv[2:]))
    judul_shalat = f"Shalat {nama_shalat.capitalize()}"
    is_file = not sumber.isdigit()
    cap = cv2.VideoCapture(sumber if is_file else int(sumber))
    if not cap.isOpened():
        print("Tidak bisa membuka:", sumber)
        return
    print(f"Sumber: {sumber} | {judul_shalat} ({jumlah_rakaat} rakaat) | kamera {kamera}")
    if not is_file:
        cap = KameraTerbaru(cap)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    prediksi = muat_model()

    BaseOptions, vision, mp = ek.BaseOptions, ek.vision, ek.mp
    c = lambda nilai, bawaan: bawaan if nilai is None else nilai
    print(f"Confidence pose {c(POSE_DET_CONF, ek.POSE_DET_CONF)}, tangan {c(HAND_DET_CONF, ek.HAND_DET_CONF)}")
    pose_opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=ek.POSE_MODEL),
        running_mode=vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=c(POSE_DET_CONF, ek.POSE_DET_CONF),
        min_pose_presence_confidence=c(POSE_PRES_CONF, ek.POSE_PRES_CONF),
        min_tracking_confidence=c(POSE_TRACK_CONF, ek.POSE_TRACK_CONF))
    hand_opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=ek.HAND_MODEL),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=c(HAND_DET_CONF, ek.HAND_DET_CONF),
        min_hand_presence_confidence=c(HAND_PRES_CONF, ek.HAND_PRES_CONF),
        min_tracking_confidence=c(HAND_TRACK_CONF, ek.HAND_TRACK_CONF))
    hand_crop_opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=ek.HAND_MODEL),
        running_mode=vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=c(HAND_DET_CONF, ek.HAND_DET_CONF),
        min_hand_presence_confidence=c(HAND_PRES_CONF, ek.HAND_PRES_CONF))

    buf_pose, buf_left, buf_right = (deque(maxlen=WINDOW) for _ in range(3))
    pengurut = PengurutShalat(KELAS, jumlah_rakaat, nama_shalat, fps=FPS, min_prob=MIN_PROB,
                              stabil_detik=STABIL_DETIK, lompat_detik=LOMPAT_DETIK,
                              ambang_toleh=AMBANG_TOLEH)
    st = pengurut.status()
    log = []
    t0 = time.time()
    frame_idx, next_take, last_ts = 0, 0.0, -1
    step = max(src_fps / FPS, 1.0) if is_file else 1.0
    last_proc = 0.0
    teks_pred, teks_prob = "mengumpulkan frame...", ""
    gambar_pose, gambar_kiri, gambar_kanan = None, None, None   # kerangka terakhir (agar tidak berkedip)
    yaw = None
    evaluator = ev.Evaluator(fps=FPS, ambang_toleh=AMBANG_TOLEH, kamera=kamera)
    suara = Suara(MODE_SUARA)
    status_eval, merah_sejak = None, None
    tinggi_buf = deque(maxlen=5)       # tinggi kepala thd pinggul, 5 frame terakhir
    metrik_buf = deque(maxlen=5)       # metrik 5 frame terakhir (untuk kotak sudut)
    info = None

    with vision.PoseLandmarker.create_from_options(pose_opts) as pm, \
         vision.HandLandmarker.create_from_options(hand_opts) as hm, \
         vision.HandLandmarker.create_from_options(hand_crop_opts) as hcm:
        while True:
            t_frame = time.time()
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if is_file:
                ambil = frame_idx + 1e-6 >= next_take
                if ambil:
                    next_take += step
                ts = int(frame_idx * 1000 / src_fps)
            else:
                now = time.time() - t0
                ambil = now - last_proc >= 1.0 / FPS
                if ambil:
                    last_proc = now
                ts = int(now * 1000)
            frame_idx += 1
            ts = max(ts, last_ts + 1)

            if ambil:
                last_ts = ts
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                pr = pm.detect_for_video(img, ts)
                hr = hm.detect_for_video(img, ts)

                pose_px = None
                if pr.pose_landmarks:
                    lms = pr.pose_landmarks[0]
                    nv = sum((lm.visibility if lm.visibility is not None else 1.0)
                             >= ek.MIN_POSE_VISIBILITY for lm in lms)
                    if nv >= ek.MIN_VALID_LANDMARKS:
                        pose_px = ek.to_pixel(lms, w, h)
                hands_px = [ek.to_pixel(hl, w, h) for hl in hr.hand_landmarks[:2]] if hr.hand_landmarks else []
                lf, rf = ek.assign_hands(hands_px, pose_px)
                left = right = None
                if ek.USE_HAND_CROP and HAND_CROP_REALTIME and pose_px is not None:
                    left = ek.detect_hand_crop(hcm, rgb, pose_px, "L")
                    right = ek.detect_hand_crop(hcm, rgb, pose_px, "R")
                    if left is not None and right is not None and \
                            np.linalg.norm(left[0] - right[0]) < 0.05 * ek.body_scale(pose_px):
                        if np.linalg.norm(left[0] - pose_px[ek.L_WRIST]) <= np.linalg.norm(right[0] - pose_px[ek.R_WRIST]):
                            right = None
                        else:
                            left = None
                left = left if left is not None else lf
                right = right if right is not None else rf

                # arah kepala (positif/negatif = menoleh ke salah satu sisi)
                if pose_px is not None:
                    pinggul = (pose_px[23] + pose_px[24]) / 2
                    badan = np.linalg.norm((pose_px[11] + pose_px[12]) / 2 - pinggul) + 1e-6
                    # arah kepala dibagi PANJANG BADAN (stabil dari depan maupun samping;
                    # lebar bahu hampir nol dari samping sehingga angkanya melonjak-lonjak)
                    yaw = (pose_px[0][0] - (pose_px[7][0] + pose_px[8][0]) / 2) / badan
                    tinggi_buf.append((pose_px[0][1] - pinggul[1]) / badan)

                metrik = ev.hitung_metrik(pose_px, left, right) if pose_px is not None else None
                if metrik is not None:
                    metrik_buf.append(metrik)
                info = ev.info_tampil(st["gerakan"], list(metrik_buf), kamera) if pose_px is not None else None

                buf_pose.append(pose_px)
                buf_left.append(left)
                buf_right.append(right)

                if len(buf_pose) == WINDOW:
                    t_detik = ts / 1000
                    x = siapkan_input(buf_pose, buf_left, buf_right)
                    if x is None:
                        teks_pred, teks_prob = "pose tidak terdeteksi", ""
                        st = pengurut.update(t_detik, None)
                        k, pk = None, 0.0
                    else:
                        p = prediksi(x)
                        k = int(np.argmax(p))
                        pk = float(p[k])
                        teks_pred, teks_prob = KELAS[k], f"{pk * 100:.0f}%"
                        tinggi = float(np.median(tinggi_buf)) if tinggi_buf else None
                        st = pengurut.update(t_detik, [float(v) for v in p], yaw, tinggi)
                    if SIMPAN_LOG:
                        log.append([round(t_detik, 2), KELAS[k] if k is not None else "-", round(pk, 3),
                                    st["rakaat"], st["gerakan"],
                                    "" if yaw is None else round(float(yaw), 3),
                                    round(pengurut.toleh, 3),
                                    round(float(np.median(tinggi_buf)), 3) if tinggi_buf else "",
                                    int(left is not None), int(right is not None),
                                    "" if not metrik or metrik["telunjuk"] is None else round(metrik["telunjuk"], 3),
                                    "" if not metrik else round(metrik["badan"], 1),
                                    "" if not metrik else round(metrik["miring_bahu"], 3),
                                    "" if not metrik else round(metrik["rasio_bahu"], 3)])

                # ---- evaluasi postur gerakan yang sedang berlangsung ----
                if st["rakaat"] > 0:
                    kunci = (st["rakaat"], st["gerakan"], st["ke"])
                    evaluator.update(kunci, st["gerakan"], metrik, yaw if pose_px is not None else None,
                                     pengurut.obs_terakhir or "TIDAK_YAKIN")
                    status_eval = evaluator.status_sekarang()
                    if status_eval and status_eval["status"] == "KURANG TEPAT":
                        merah_sejak = merah_sejak if merah_sejak is not None else ts
                        if ts - merah_sejak >= DETIK_SEBELUM_TEGURAN * 1000:
                            suara.ucap(f"{ev.NAMA_TAMPIL.get(st['gerakan'], st['gerakan'])}. "
                                       f"{status_eval['pesan'][0]}", (kunci, status_eval["pesan"][0]))
                    else:
                        merah_sejak = None
                    if st["peringatan"]:
                        suara.ucap(st["peringatan"])

                gambar_pose, gambar_kiri, gambar_kanan = pose_px, left, right

            # gambar kerangka di SETIAP frame (pakai hasil deteksi terakhir)
            if gambar_pose is not None:
                for a, b in [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
                             (23, 24), (23, 25), (25, 27), (24, 26), (26, 28)]:
                    cv2.line(frame, tuple(gambar_pose[a].astype(int)), tuple(gambar_pose[b].astype(int)), (0, 255, 0), 3)
                if TAMPIL_WAJAH:
                    # 11 landmark wajah dari MediaPipe Pose: hidung (0), mata (1-6), telinga (7-8), mulut (9-10)
                    for a, b in [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10)]:
                        cv2.line(frame, tuple(gambar_pose[a].astype(int)), tuple(gambar_pose[b].astype(int)),
                                 (0, 255, 255), 2)
                    for i in range(11):
                        cv2.circle(frame, tuple(gambar_pose[i].astype(int)), 4,
                                   (0, 0, 255) if i == 0 else (0, 255, 255), -1)
            for hd, col in ((gambar_kiri, (255, 0, 0)), (gambar_kanan, (0, 0, 255))):
                if hd is not None:
                    for pt in hd.astype(int):
                        cv2.circle(frame, tuple(pt), 3, col, -1)

            s = DISPLAY_HEIGHT / frame.shape[0]
            video = cv2.resize(frame, (int(frame.shape[1] * s), DISPLAY_HEIGHT))
            daftar_rakaat = []
            for c in pengurut.catatan:
                if c["rakaat"] != st["rakaat"] or c["gerakan"] == "Peringatan":
                    continue
                h = evaluator.hasil.get((c["rakaat"], c["gerakan"], c["ke"]))
                nama = NAMA_TAMPIL[c["gerakan"]] + (" (ke-2)" if c["ke"] == 2 else "")
                if c["status"] == "terlewat":
                    daftar_rakaat.append((nama, False, "terlewat"))
                elif h is not None and h["status"] == "KURANG TEPAT":
                    daftar_rakaat.append((nama, False, h["pesan"][0]))
                elif h is not None:
                    daftar_rakaat.append((nama, True, ""))
            # kotak merah hanya jika kesalahan bertahan (bukan kedipan sesaat)
            eval_tampil = status_eval
            if status_eval and status_eval["status"] == "KURANG TEPAT" and (
                    merah_sejak is None or last_ts - merah_sejak < DETIK_SEBELUM_TEGURAN * 1000):
                eval_tampil = None
            panel = panel_info(DISPLAY_HEIGHT, f"{judul_shalat} | Kamera {kamera.capitalize()}", jumlah_rakaat,
                               st, eval_tampil,
                               teks_pred, teks_prob, daftar_rakaat, suara.aktif, info)
            tampil = np.hstack([video, panel])
            cv2.imshow("Uji model gerakan shalat", tampil)
            if is_file:
                # tunggu sisa waktu frame saja (waktu proses dikurangi), agar video tidak melambat
                sisa = 1000 / src_fps - (time.time() - t_frame) * 1000
                key = cv2.waitKey(max(1, int(sisa))) & 0xFF
            else:
                key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    cap.release()
    cv2.destroyAllWindows()
    hasil_eval = evaluator.selesai()
    ringkas = pengurut.ringkasan()
    daftar = gabung_hasil(ringkas, hasil_eval)
    print(f"\n===== RINGKASAN {judul_shalat.upper()} ({jumlah_rakaat} rakaat) =====")
    for r in range(1, jumlah_rakaat + 1):
        print(f"Rakaat {r}:")
        for c in ringkas:
            if c["rakaat"] == r:
                if c["gerakan"] == "Peringatan":
                    print(f"   >> {c['status'].replace('peringatan: ', 'PERINGATAN: ')}  (detik {c['detik']})")
                    continue
                nama = NAMA_TAMPIL[c["gerakan"]] + (" (ke-2)" if c["ke"] == 2 else "")
                tnd = "OK " if c["status"] == "terdeteksi" else "!! "
                print(f"   {tnd}{nama:28s} {c['status']}" + (f"  (detik {c['detik']})" if c["detik"] != "" else ""))
                h = hasil_eval.get((c["rakaat"], c["gerakan"], c["ke"]))
                if h is not None:
                    print(f"        evaluasi: {h['status']}" + (f" - {'; '.join(h['pesan'])}" if h["pesan"] else "")
                          + (f"  [kamera {h['kamera']}]" if h["kamera"] != "-" else ""))
    n_peringatan = sum(1 for c in ringkas if c["gerakan"] == "Peringatan")
    print(f"Tolehan kepala terbesar saat duduk akhir: {pengurut.toleh_maks:.3f} (ambang Salam {AMBANG_TOLEH})")
    print(f"Jumlah peringatan: {n_peringatan}")
    img_hasil, persen, benar, dinilai = layar_hasil(daftar, f"{judul_shalat} - kamera {kamera}", jumlah_rakaat)
    print(f"KESESUAIAN GERAKAN: {persen:.1f}% ({benar} dari {dinilai} gerakan benar)")
    cv2.imwrite(os.path.join(BASE_DIR, "hasil_evaluasi_shalat.png"), img_hasil)
    if SIMPAN_LOG:
        import csv
        with open(os.path.join(BASE_DIR, "prediksi_log.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["detik", "prediksi_model", "probabilitas", "rakaat", "gerakan_logika",
                        "arah_kepala", "toleh", "tinggi_kepala", "tangan_kiri", "tangan_kanan",
                        "telunjuk", "sudut_badan", "miring_bahu", "rasio_bahu"])
            w.writerows(log)
        with open(os.path.join(BASE_DIR, "ringkasan_shalat.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["detik", "rakaat", "gerakan", "ke", "status", "evaluasi", "catatan"])
            w.writeheader()
            w.writerows(daftar)
        # detail evaluasi: nilai setiap kriteria per gerakan (untuk mengecek sistem)
        with open(os.path.join(BASE_DIR, "detail_evaluasi.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["rakaat", "gerakan", "ke", "evaluasi", "kamera", "rasio_bahu", "kriteria",
                        "berlaku_kamera", "agregat", "nilai", "ideal", "frame", "frame_ada_data", "hasil"])
            for (r, g, k), h in sorted(hasil_eval.items(), key=lambda x: (x[0][0], str(x[0][1]))):
                if not h.get("detail"):
                    w.writerow([r, g, k, h["status"], h["kamera"], h.get("rasio_bahu", ""), "-", "", "",
                                str(h.get("nilai", "")), "", "", "", "; ".join(h["pesan"])])
                for d in h.get("detail", []):
                    w.writerow([r, g, k, h["status"], h["kamera"], h.get("rasio_bahu", ""), d["kriteria"],
                                d["kamera_kriteria"], d["agregat"], d["nilai"], d["ideal"], d["frame"],
                                d["frame_ada"], d["hasil"]])
        print("Tersimpan: prediksi_log.csv, ringkasan_shalat.csv, detail_evaluasi.csv, hasil_evaluasi_shalat.png")
    # tampilkan layar hasil (tekan tombol apa saja untuk menutup)
    tampil_h = img_hasil
    if tampil_h.shape[0] > 900:
        s = 900 / tampil_h.shape[0]
        tampil_h = cv2.resize(tampil_h, (int(tampil_h.shape[1] * s), 900))
    cv2.imshow("Hasil Evaluasi Shalat", tampil_h)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()