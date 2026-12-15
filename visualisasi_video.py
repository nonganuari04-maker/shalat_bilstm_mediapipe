"""
LOGIKA EVALUASI GERAKAN SHALAT (berbasis aturan dari landmark)
==============================================================
BiLSTM + logika urutan menentukan GERAKAN APA yang sedang dilakukan.
File ini menilai APAKAH POSISI GERAKAN ITU SUDAH BENAR, dengan aturan
(kriteria) yang dihitung dari landmark MediaPipe Pose + Hand.

Yang dinilai hanya POSTUR. Bacaan dan lama gerakan (tuma'ninah) tidak dinilai.

Batas setiap kriteria diambil dari DATASET (gerakan yang benar): rentang
persentil 5-95 nilai kriteria pada video latih, lalu dibulatkan (lihat
kalibrasi_evaluasi.py). Gerakan pengguna yang keluar dari rentang itu
dinilai "KURANG TEPAT" beserta pesan perbaikannya.

Sebagian kriteria hanya bisa diukur dari sudut kamera tertentu
(mis. sudut punggung saat rukuk hanya terlihat dari samping). Sudut kamera
dikenali otomatis dari perbandingan lebar bahu dan panjang badan.
"""
from collections import deque
import numpy as np

# Sudut kamera: lebar bahu / panjang badan >= ambang -> depan, selain itu samping
AMBANG_RASIO_DEPAN = 0.6
MIN_FRAME_DINILAI = 8          # minimal frame agar sebuah gerakan bisa dinilai
MIN_FRAME_TANGAN = 5           # minimal frame tangan terdeteksi untuk kriteria telunjuk

NAMA_TAMPIL = {
    "Takbiratul_Ihram": "Takbiratul Ihram", "Qiyam": "Qiyam", "Rukuk": "Rukuk",
    "I_tidal": "I'tidal", "Qunut": "Qunut", "Sujud": "Sujud",
    "Duduk_Diantara_Dua_Sujud": "Duduk Diantara Dua Sujud",
    "Tahyat_Awal": "Tahyat Awal", "Tahyat_Akhir": "Tahyat Akhir", "Salam": "Salam",
}

# Nama kriteria untuk ditampilkan
NAMA_METRIK = {
    "badan": "Sudut badan", "lutut": "Sudut lutut", "telunjuk": "Telunjuk",
    "tangan_bahu": "Tinggi tangan", "tangan_atas_hidung": "Tinggi tangan",
    "tangan_lutut": "Tangan-lutut", "tangan_jarak": "Jarak tangan",
    "tangan_lantai": "Tangan-lantai", "kepala_pinggul": "Kepala-pinggul",
    "miring_bahu": "Kemiringan bahu",
}


class Kriteria:
    def __init__(self, metrik, pesan, min=None, max=None, kamera="semua", agregat="median",
                 pesan_max=None):
        self.metrik, self.min, self.max = metrik, min, max
        self.kamera, self.agregat = kamera, agregat
        self.pesan_min = pesan                    # pesan jika nilai < min (atau satu-satunya pesan)
        self.pesan_max = pesan_max or pesan       # pesan jika nilai > max

    def berlaku(self, kamera):
        return self.kamera == "semua" or self.kamera == kamera

    def nilai(self, daftar):
        a = np.array([v for v in daftar if v is not None], dtype=float)
        if len(a) == 0:
            return None
        if self.agregat == "p90":          # cukup ada saat telunjuk terlihat menunjuk
            return float(np.percentile(a, 90))
        return float(np.median(a))

    def cek(self, v):
        """None jika sesuai, atau pesan kesalahan."""
        if self.min is not None and v < self.min:
            return self.pesan_min
        if self.max is not None and v > self.max:
            return self.pesan_max
        return None

    def ideal(self):
        derajat = self.metrik in ("badan", "lutut")
        f = (lambda x: f"{x:.0f}°") if derajat else (lambda x: f"{x:.2f}")
        if self.min is not None and self.max is not None:
            return f"{f(self.min)} - {f(self.max)}"
        return f">= {f(self.min)}" if self.min is not None else f"<= {f(self.max)}"


# ------------------------------------------------------------------
# KRITERIA PER GERAKAN (batas dari kalibrasi dataset, persentil 5-95)
#   badan        : sudut badan dari garis tegak (0° = tegak, 90° = mendatar)
#   lutut        : sudut pinggul-lutut-pergelangan kaki (180° = lurus)
#   tangan_bahu  : tinggi pergelangan tangan di atas bahu / panjang badan
#   tangan_atas_hidung : tinggi pergelangan di atas hidung / panjang badan
#   tangan_lutut : jarak pergelangan tangan ke lutut / panjang badan
#   tangan_jarak : jarak kedua pergelangan tangan / panjang badan
#   tangan_lantai: posisi pergelangan tangan di bawah lutut / panjang badan
#   kepala_pinggul: posisi hidung di bawah pinggul / panjang badan (+ = kepala lebih rendah)
#   miring_bahu  : selisih tinggi bahu kiri-kanan / panjang badan (tawarruk)
#   telunjuk     : skor telunjuk lurus & jari lain menekuk (Hand Landmarker)
# ------------------------------------------------------------------
ATURAN = {
    "Takbiratul_Ihram": [
        Kriteria("tangan_bahu", "Tangan kurang tinggi, angkat setinggi bahu/telinga", min=-0.35),
        Kriteria("tangan_atas_hidung", "Tangan terlalu tinggi, cukup setinggi telinga", max=0.30),
    ],
    "Qiyam": [
        Kriteria("tangan_bahu", "Tangan belum bersedekap di depan dada/perut", min=-0.75, max=-0.05),
        Kriteria("tangan_jarak", "Kedua tangan belum bersedekap", max=0.45, kamera="depan"),
        Kriteria("badan", "Badan kurang tegak", max=15, kamera="samping"),
    ],
    "Rukuk": [
        Kriteria("badan", "Punggung kurang bungkuk", min=25, max=105, kamera="samping",
                 pesan_max="Badan terlalu menunduk"),
        Kriteria("kepala_pinggul", "Punggung kurang bungkuk", min=-1.05, kamera="depan"),
        Kriteria("tangan_lutut", "Tangan belum memegang lutut", max=1.0),
    ],
    "I_tidal": [
        Kriteria("badan", "Badan belum tegak kembali", max=15, kamera="samping"),
        Kriteria("kepala_pinggul", "Badan belum tegak kembali", max=-1.1, kamera="depan"),
        Kriteria("lutut", "Lutut kurang lurus", min=160, kamera="samping"),
    ],
    "Qunut": [
        Kriteria("tangan_bahu", "Tangan kurang terangkat saat qunut", min=-0.5),
    ],
    "Sujud": [
        Kriteria("kepala_pinggul", "Kepala belum lebih rendah dari pinggul", min=-0.1),
        Kriteria("tangan_lantai", "Tangan belum menempel di lantai", min=-0.1),
        Kriteria("lutut", "Lutut kurang menekuk", max=130, kamera="samping"),
    ],
    "Duduk_Diantara_Dua_Sujud": [
        Kriteria("badan", "Duduk kurang tegak", max=25, kamera="samping"),
        Kriteria("tangan_lutut", "Tangan belum di atas paha", max=0.85),
    ],
    "Tahyat_Awal": [
        Kriteria("badan", "Duduk kurang tegak", max=25, kamera="samping"),
        Kriteria("miring_bahu", "Tahyat awal seharusnya duduk iftirasy (badan tidak miring)",
                 max=0.06, kamera="depan"),
        Kriteria("telunjuk", "Telunjuk belum menunjuk", min=0.25, agregat="p90"),
    ],
    "Tahyat_Akhir": [
        Kriteria("miring_bahu", "Belum duduk tawarruk (badan belum condong)", min=0.05, kamera="depan"),
        Kriteria("telunjuk", "Telunjuk belum menunjuk", min=0.25, agregat="p90"),
    ],
    "Salam": [],          # dinilai khusus: menoleh ke kanan DAN ke kiri (lihat Evaluator)
}

# Kriteria utama yang ditampilkan seperti "Sudut: 112° | Ideal: 90-100°"
UTAMA = {"Rukuk": "badan", "I_tidal": "badan", "Qiyam": "badan", "Duduk_Diantara_Dua_Sujud": "badan",
         "Tahyat_Awal": "telunjuk", "Tahyat_Akhir": "telunjuk", "Sujud": "lutut",
         "Takbiratul_Ihram": "tangan_bahu", "Qunut": "tangan_bahu"}


# ------------------------------------------------------------------
def _sudut(a, b, c):
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def skor_telunjuk(h):
    if h is None:
        return None
    sc = np.linalg.norm(h[9] - h[0]) + 1e-6
    tel = np.linalg.norm(h[8] - h[0]) / sc
    lain = np.mean([np.linalg.norm(h[t] - h[0]) for t in (12, 16, 20)]) / sc
    return float(np.clip(tel - lain, -1.5, 1.5))


def hitung_metrik(P, kiri=None, kanan=None):
    """P = 33 landmark pose (x, y), sumbu y ke bawah; kiri/kanan = 21 landmark tangan atau None.
    Semua ukuran berupa sudut atau perbandingan, jadi tidak bergantung ukuran gambar."""
    P = np.asarray(P, dtype=float)
    sh, hip = (P[11] + P[12]) / 2, (P[23] + P[24]) / 2
    t = sh - hip
    badan_len = np.linalg.norm(t) + 1e-9
    m = {
        "badan": float(np.degrees(np.arctan2(abs(t[0]), -t[1]))),
        "lutut": (_sudut(P[23], P[25], P[27]) + _sudut(P[24], P[26], P[28])) / 2,
        "tangan_bahu": float(np.mean([P[11][1] - P[15][1], P[12][1] - P[16][1]]) / badan_len),
        "tangan_atas_hidung": float(max(P[0][1] - P[15][1], P[0][1] - P[16][1]) / badan_len),
        "tangan_lutut": float(np.mean([np.linalg.norm(P[15] - P[25]),
                                       np.linalg.norm(P[16] - P[26])]) / badan_len),
        "tangan_jarak": float(np.linalg.norm(P[15] - P[16]) / badan_len),
        "tangan_lantai": float(np.mean([P[15][1] - P[25][1], P[16][1] - P[26][1]]) / badan_len),
        "kepala_pinggul": float((P[0][1] - hip[1]) / badan_len),
        "miring_bahu": float((P[11][1] - P[12][1]) / badan_len),
        "rasio_bahu": float(np.linalg.norm(P[11] - P[12]) / badan_len),
    }
    skor = [s for s in (skor_telunjuk(kiri), skor_telunjuk(kanan)) if s is not None]
    m["telunjuk"] = max(skor) if skor else None
    return m


def kenali_kamera(daftar_rasio):
    r = [v for v in daftar_rasio if v is not None]
    if not r:
        return "depan"
    return "depan" if float(np.median(r)) >= AMBANG_RASIO_DEPAN else "samping"


def nilai_gerakan(nama, daftar_metrik):
    """Nilai satu gerakan dari daftar metrik per frame.
    Hasil: dict(status, pesan[list], kamera, nilai{metrik: angka})."""
    if len(daftar_metrik) < MIN_FRAME_DINILAI:
        return {"status": "tidak dinilai", "pesan": ["data pose terlalu sedikit"], "kamera": "-", "nilai": {}}
    kamera = kenali_kamera([m["rasio_bahu"] for m in daftar_metrik])
    pesan, nilai, detail = [], {}, []
    for k in ATURAN.get(nama, []):
        data = [m[k.metrik] for m in daftar_metrik]
        n_ada = sum(v is not None for v in data)
        baris = {"kriteria": k.metrik, "kamera_kriteria": k.kamera, "ideal": k.ideal(),
                 "agregat": k.agregat, "frame": len(data), "frame_ada": n_ada, "nilai": "", "hasil": ""}
        detail.append(baris)
        if not k.berlaku(kamera):
            baris["hasil"] = f"dilewati (hanya untuk kamera {k.kamera})"
            continue
        if k.metrik == "telunjuk" and n_ada < MIN_FRAME_TANGAN:
            baris["hasil"] = "tidak dinilai (tangan jarang terdeteksi)"
            continue
        v = k.nilai(data)
        if v is None:
            baris["hasil"] = "tidak dinilai (tidak ada data)"
            continue
        nilai[k.metrik] = v
        baris["nilai"] = round(v, 3)
        p = k.cek(v)
        baris["hasil"] = "LOLOS" if p is None else "GAGAL: " + p
        if p and p not in pesan:
            pesan.append(p)
    return {"status": "BENAR" if not pesan else "KURANG TEPAT", "pesan": pesan,
            "kamera": kamera, "nilai": nilai, "detail": detail,
            "rasio_bahu": round(float(np.median([m["rasio_bahu"] for m in daftar_metrik])), 3)}


class Evaluator:
    """Dipanggil setiap frame. Menyimpan metrik per gerakan, menilai saat gerakan berganti,
    dan memberi status sementara (1 detik terakhir) untuk tampilan realtime."""

    def __init__(self, fps=15, ambang_toleh=0.025, salam_detik=3.0):
        self.fps = fps
        self.ambang_toleh = ambang_toleh
        self.n_salam = int(salam_detik * fps)
        self.kunci, self.nama, self.buf = None, None, []
        self.hasil = {}                       # (rakaat, gerakan, ke) -> hasil penilaian
        self.yaw_akhir, self.yaw_salam = [], []

    def _tutup(self):
        if self.kunci is None:
            return
        if self.nama == "Salam":
            self.hasil[self.kunci] = self._nilai_salam()
        elif self.nama in ATURAN:
            self.hasil[self.kunci] = nilai_gerakan(self.nama, self.buf)

    def _nilai_salam(self):
        if len(self.yaw_akhir) < 15 or not self.yaw_salam:
            return {"status": "tidak dinilai", "pesan": ["data arah kepala kurang"], "kamera": "-", "nilai": {}}
        patokan = float(np.median(self.yaw_akhir[:15]))
        dev = np.array(self.yaw_akhir[15:] + self.yaw_salam) - patokan
        kanan = int((dev > self.ambang_toleh).sum())
        kiri = int((dev < -self.ambang_toleh).sum())
        pesan = []
        if kanan < 4 or kiri < 4:
            pesan.append("Salam belum menoleh ke kedua sisi (kanan dan kiri)")
        return {"status": "BENAR" if not pesan else "KURANG TEPAT", "pesan": pesan, "kamera": "-",
                "nilai": {"toleh_sisi_1": kanan, "toleh_sisi_2": kiri}}

    def update(self, kunci, nama, metrik, yaw=None):
        """kunci = (rakaat, gerakan, ke); metrik = hasil hitung_metrik() atau None jika pose hilang."""
        if kunci != self.kunci:
            self._tutup()
            self.kunci, self.nama, self.buf = kunci, nama, []
            if nama == "Tahyat_Akhir":
                self.yaw_akhir = []
            if nama == "Salam":
                self.yaw_salam = []
        if metrik is not None:
            self.buf.append(metrik)
        if yaw is not None:
            if nama == "Tahyat_Akhir":
                self.yaw_akhir.append(yaw)
            elif nama == "Salam" and len(self.yaw_salam) < self.n_salam:
                self.yaw_salam.append(yaw)

    def status_sekarang(self):
        """Penilaian 1 detik terakhir untuk tampilan realtime."""
        if self.nama not in ATURAN or self.nama == "Salam":
            return None
        akhir = self.buf[-self.fps:]
        if len(akhir) < MIN_FRAME_DINILAI:
            return None
        h = nilai_gerakan(self.nama, akhir)
        utama = UTAMA.get(self.nama)
        h["utama"] = None
        for k in ATURAN[self.nama]:
            if k.metrik == utama and k.berlaku(h["kamera"]) and utama in h["nilai"]:
                h["utama"] = (NAMA_METRIK[utama], h["nilai"][utama], k.ideal(), utama in ("badan", "lutut"))
                break
        return h

    def selesai(self):
        self._tutup()
        self.kunci = None
        return self.hasil