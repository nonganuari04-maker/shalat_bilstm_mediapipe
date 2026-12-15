"""
LOGIKA EVALUASI GERAKAN SHALAT (berbasis aturan dari landmark)
==============================================================
BiLSTM + logika urutan menentukan GERAKAN APA yang sedang dilakukan.
File ini menilai APAKAH POSISI GERAKAN ITU SUDAH BENAR, dengan aturan
(kriteria) yang dihitung dari landmark MediaPipe Pose + Hand.

Yang dinilai hanya POSTUR. Bacaan dan lama gerakan (tuma'ninah) tidak dinilai.

POSISI KAMERA DIPILIH PENGGUNA: "depan", "kiri", atau "kanan".
Setiap posisi kamera punya kriteria & batas sendiri, karena kamera 2D melihat
sudut tubuh secara berbeda (mis. punggung rukuk hanya terlihat dari samping).

Batas setiap kriteria diambil dari DATASET (270 video gerakan yang benar),
terpisah untuk setiap posisi kamera (lihat kalibrasi_evaluasi.py):
  1. nilai kriteria dihitung untuk setiap video benar (median / persentil 90),
  2. video pencilan dibuang (lebih dari 3,5 MAD dari median),
  3. rentang = nilai terkecil..terbesar, diperlebar 10%,
  4. batas tidak boleh lebih ketat dari batas fisik yang wajar (mis. saat sujud
     kepala cukup lebih rendah dari pinggul).
Gerakan pengguna yang keluar dari rentang itu dinilai "KURANG TEPAT".
"""
from collections import deque
import numpy as np

KAMERA = ("depan", "kiri", "kanan")
MIN_FRAME_DINILAI = 8          # minimal frame agar sebuah gerakan bisa dinilai
MIN_FRAME_TANGAN = 5           # minimal frame tangan terdeteksi untuk kriteria telunjuk
DETIK_AWAL_DIABAIKAN = 0.0     # (tidak dipakai lagi; transisi sudah disaring dengan kelompok posisi)

# Kelompok posisi setiap gerakan. Hanya frame yang posisinya sesuai kelompok ini yang dinilai,
# sehingga frame transisi (mis. bangkit dari sujud, duduk sebelum berdiri) tidak ikut dinilai.
GRUP_GERAKAN = {
    "Qiyam": "BERDIRI", "I_tidal": "BERDIRI", "Takbiratul_Ihram": "TANGAN_ATAS", "Qunut": "TANGAN_ATAS",
    "Rukuk": "RUKUK", "Sujud": "SUJUD", "Duduk_Diantara_Dua_Sujud": "DUDUK", "Tahyat_Awal": "DUDUK",
    "Tahyat_Akhir": "DUDUK", "Salam": "DUDUK",
}

NAMA_TAMPIL = {
    "Takbiratul_Ihram": "Takbiratul Ihram", "Qiyam": "Qiyam", "Rukuk": "Rukuk",
    "I_tidal": "I'tidal", "Qunut": "Qunut", "Sujud": "Sujud",
    "Duduk_Diantara_Dua_Sujud": "Duduk Diantara Dua Sujud",
    "Tahyat_Awal": "Tahyat Awal", "Tahyat_Akhir": "Tahyat Akhir", "Salam": "Salam",
}

# Nama kriteria untuk ditampilkan
NAMA_METRIK = {
    "badan": "Sudut badan", "lutut": "Sudut lutut", "telunjuk": "Telunjuk",
    "angkat_tangan": "Sudut angkat tangan",
    "tangan_bahu": "Tinggi tangan", "tangan_atas_hidung": "Tinggi tangan",
    "tangan_lutut": "Tangan-lutut", "tangan_jarak": "Jarak tangan",
    "tangan_lantai": "Tangan-lantai", "kepala_pinggul": "Kepala-pinggul",
    "miring_bahu": "Kemiringan bahu",
}


class Kriteria:
    def __init__(self, metrik, pesan, min=None, max=None, kamera="semua", agregat="median",
                 pesan_max=None, dinilai=True):
        self.metrik, self.min, self.max = metrik, min, max
        self.dinilai = dinilai                    # False = hanya ditampilkan (acuan), tidak memengaruhi nilai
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
        derajat = self.metrik in ("badan", "lutut", "angkat_tangan")
        f = (lambda x: f"{x:.0f}°") if derajat else (lambda x: f"{x:.2f}")
        if self.min is not None and self.max is not None:
            return f"{f(self.min)} - {f(self.max)}"
        return f">= {f(self.min)}" if self.min is not None else f"<= {f(self.max)}"


# ------------------------------------------------------------------
# KRITERIA PER GERAKAN (batas dari kalibrasi dataset, persentil 5-95)
#   badan        : sudut badan dari garis tegak (0° = tegak, 90° = mendatar)
#   angkat_tangan: sudut lengan (bahu -> pergelangan) dari arah bawah (0° = tangan lurus ke bawah,
#                  90° = setinggi bahu, 180° = lurus ke atas)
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
ATURAN_KAMERA = {
    "depan": {
        "Takbiratul_Ihram": [
            Kriteria("tangan_bahu", "Tangan kurang tinggi, angkat setinggi bahu/telinga", min=-0.2, max=None, agregat="p90"),
            Kriteria("tangan_atas_hidung", "Tangan terlalu tinggi, cukup setinggi telinga", min=None, max=0.1),
        ],
        "Qiyam": [
            Kriteria("tangan_bahu", "Tangan belum bersedekap di depan dada/perut", min=-0.6, max=-0.15),
            Kriteria("tangan_jarak", "Kedua tangan belum bersedekap", min=None, max=0.4),
        ],
        "Rukuk": [
            Kriteria("kepala_pinggul", "Punggung kurang bungkuk", min=-1.12, max=None),
            Kriteria("tangan_lutut", "Tangan belum memegang lutut", min=None, max=1.77),
        ],
        "I_tidal": [
            Kriteria("kepala_pinggul", "Badan belum tegak kembali", min=None, max=-1.2),
        ],
        "Qunut": [
            Kriteria("tangan_bahu", "Tangan kurang terangkat saat qunut", min=-0.4, max=None, agregat="p90"),
        ],
        "Sujud": [
            Kriteria("kepala_pinggul", "Kepala belum lebih rendah dari pinggul", min=0, max=None),
            Kriteria("tangan_lantai", "Tangan belum menempel di lantai", min=0, max=None),
        ],
        "Duduk_Diantara_Dua_Sujud": [
            Kriteria("tangan_lutut", "Tangan belum di atas paha", min=None, max=1.08),
        ],
        "Tahyat_Awal": [
            Kriteria("telunjuk", "Telunjuk belum menunjuk", min=-0.05, max=None, agregat="p90"),
        ],
        "Tahyat_Akhir": [
            Kriteria("miring_bahu", "Belum duduk tawarruk (badan belum condong)", min=0.05, max=None),
            Kriteria("telunjuk", "Telunjuk belum menunjuk", min=-0.58, max=None, agregat="p90"),
        ],
    },
    "kiri": {
        "Takbiratul_Ihram": [
            Kriteria("tangan_bahu", "Tangan kurang tinggi, angkat setinggi bahu/telinga", min=-0.26, max=None, agregat="p90"),
            Kriteria("tangan_atas_hidung", "Tangan terlalu tinggi, cukup setinggi telinga", min=None, max=0.1),
        ],
        "Qiyam": [
            Kriteria("tangan_bahu", "Tangan belum bersedekap di depan dada/perut", min=-0.68, max=-0.15),
            Kriteria("badan", "Badan kurang tegak", min=None, max=16),
        ],
        "Rukuk": [
            Kriteria("badan", "Punggung kurang bungkuk", min=14, max=109, pesan_max="Badan terlalu menunduk"),
            Kriteria("tangan_lutut", "Tangan belum memegang lutut", min=None, max=0.8),
        ],
        "I_tidal": [
            Kriteria("badan", "Badan belum tegak kembali", min=None, max=12),
            Kriteria("lutut", "Lutut kurang lurus", min=165, max=None),
        ],
        "Qunut": [
            Kriteria("tangan_bahu", "Tangan kurang terangkat saat qunut", min=-0.42, max=None, agregat="p90"),
        ],
        "Sujud": [
            Kriteria("kepala_pinggul", "Kepala belum lebih rendah dari pinggul", min=-0.06, max=None),
            Kriteria("tangan_lantai", "Tangan belum menempel di lantai", min=-0.21, max=None),
            Kriteria("lutut", "Lutut kurang menekuk", min=None, max=161),
        ],
        "Duduk_Diantara_Dua_Sujud": [
            Kriteria("badan", "Duduk kurang tegak", min=None, max=16),
            Kriteria("tangan_lutut", "Tangan belum di atas paha", min=None, max=0.7),
        ],
        "Tahyat_Awal": [
            Kriteria("badan", "Duduk kurang tegak", min=None, max=15),
            Kriteria("telunjuk", "Telunjuk belum menunjuk", min=0.04, max=None, agregat="p90"),
        ],
        "Tahyat_Akhir": [
            Kriteria("telunjuk", "Telunjuk belum menunjuk", min=0.02, max=None, agregat="p90"),
        ],
    },
    "kanan": {
        "Takbiratul_Ihram": [
            Kriteria("tangan_bahu", "Tangan kurang tinggi, angkat setinggi bahu/telinga", min=-0.22, max=None, agregat="p90"),
            Kriteria("tangan_atas_hidung", "Tangan terlalu tinggi, cukup setinggi telinga", min=None, max=0.1),
        ],
        "Qiyam": [
            Kriteria("tangan_bahu", "Tangan belum bersedekap di depan dada/perut", min=-0.7, max=0.12),
            Kriteria("badan", "Badan kurang tegak", min=None, max=20),
        ],
        "Rukuk": [
            Kriteria("badan", "Punggung kurang bungkuk", min=9, max=112, pesan_max="Badan terlalu menunduk"),
            Kriteria("tangan_lutut", "Tangan belum memegang lutut", min=None, max=0.88),
        ],
        "I_tidal": [
            Kriteria("badan", "Badan belum tegak kembali", min=None, max=19),
            Kriteria("lutut", "Lutut kurang lurus", min=165, max=None),
        ],
        "Qunut": [
            Kriteria("tangan_bahu", "Tangan kurang terangkat saat qunut", min=-0.4, max=None, agregat="p90"),
        ],
        "Sujud": [
            Kriteria("kepala_pinggul", "Kepala belum lebih rendah dari pinggul", min=0, max=None),
            Kriteria("tangan_lantai", "Tangan belum menempel di lantai", min=0, max=None),
            Kriteria("lutut", "Lutut kurang menekuk", min=None, max=149),
        ],
        "Duduk_Diantara_Dua_Sujud": [
            Kriteria("badan", "Duduk kurang tegak", min=None, max=17),
            Kriteria("tangan_lutut", "Tangan belum di atas paha", min=None, max=0.9),
        ],
        "Tahyat_Awal": [
            Kriteria("badan", "Duduk kurang tegak", min=None, max=15),
            Kriteria("telunjuk", "Telunjuk belum menunjuk", min=0.12, max=None, agregat="p90"),
        ],
        "Tahyat_Akhir": [
            Kriteria("telunjuk", "Telunjuk belum menunjuk", min=-0.03, max=None, agregat="p90"),
        ],
    },
}

# Acuan tampilan saja (tidak memengaruhi penilaian): sudut angkat tangan
ACUAN = {
    "Takbiratul_Ihram": Kriteria("angkat_tangan", "Tangan kurang tinggi", min=45, dinilai=False),
    "Qunut": Kriteria("angkat_tangan", "Tangan kurang terangkat", min=20, dinilai=False),
}


def aturan(nama, kamera):
    return ATURAN_KAMERA.get(kamera, ATURAN_KAMERA["depan"]).get(nama, [])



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
        "angkat_tangan": float(np.mean([
            np.degrees(np.arccos(np.clip((P[w][1] - P[b][1]) / (np.linalg.norm(P[w] - P[b]) + 1e-9), -1, 1)))
            for b, w in ((11, 15), (12, 16))])),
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


def nilai_gerakan(nama, daftar_metrik, kamera="depan"):
    """Nilai satu gerakan dari daftar metrik per frame.
    Hasil: dict(status, pesan[list], kamera, nilai{metrik: angka})."""
    if len(daftar_metrik) < MIN_FRAME_DINILAI:
        return {"status": "tidak dinilai", "pesan": ["data pose terlalu sedikit"], "kamera": "-", "nilai": {}}
    pesan, nilai, detail = [], {}, []
    for k in aturan(nama, kamera):
        if not k.dinilai:
            continue
        data = [m[k.metrik] for m in daftar_metrik]
        n_ada = sum(v is not None for v in data)
        baris = {"kriteria": k.metrik, "kamera_kriteria": kamera, "ideal": k.ideal(),
                 "agregat": k.agregat, "frame": len(data), "frame_ada": n_ada, "nilai": "", "hasil": ""}
        detail.append(baris)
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


# Ukuran (derajat) yang SELALU ditampilkan untuk setiap gerakan
TAMPIL = {
    "Bersiap": ("angkat_tangan", "Takbiratul_Ihram"),      # saat bersiap: sudut angkat tangan untuk takbir
    "Takbiratul_Ihram": ("angkat_tangan", "Takbiratul_Ihram"),
    "Qunut": ("angkat_tangan", "Qunut"),
    "Qiyam": ("badan", "Qiyam"), "I_tidal": ("badan", "I_tidal"), "Rukuk": ("badan", "Rukuk"),
    "Sujud": ("lutut", "Sujud"), "Duduk_Diantara_Dua_Sujud": ("badan", "Duduk_Diantara_Dua_Sujud"),
    "Tahyat_Awal": ("badan", "Tahyat_Awal"), "Tahyat_Akhir": ("badan", "Duduk_Diantara_Dua_Sujud"),
}


def info_tampil(nama, metrik_terakhir, kamera="depan"):
    """Nilai ukuran utama SAAT INI (median beberapa frame terakhir) + ideal-nya.
    Hasil: (label, nilai, ideal, sesuai(True/False/None), catatan) atau None."""
    if nama not in TAMPIL or not metrik_terakhir:
        return None
    metrik, sumber = TAMPIL[nama]
    nilai = [m[metrik] for m in metrik_terakhir if m is not None and m.get(metrik) is not None]
    if not nilai:
        return None
    v = float(np.median(nilai))
    kr = ACUAN.get(sumber) if metrik == "angkat_tangan" else \
        next((k for k in aturan(sumber, kamera) if k.metrik == metrik), None)
    if kr is None:
        # kriteria ini tidak dinilai dari posisi kamera ini (mis. sudut punggung dari depan)
        return (NAMA_METRIK[metrik], v, "-", None, "tidak dinilai dari kamera " + kamera)
    sesuai = (kr.cek(v) is None) if kr.dinilai and nama != "Bersiap" else None
    return (NAMA_METRIK[metrik], v, kr.ideal(), sesuai, "")


class Evaluator:
    """Dipanggil setiap frame. Menyimpan metrik per gerakan, menilai saat gerakan berganti,
    dan memberi status sementara (1 detik terakhir) untuk tampilan realtime."""

    def __init__(self, fps=15, ambang_toleh=0.025, salam_detik=3.0, kamera="depan"):
        self.fps = fps
        self.kamera = kamera if kamera in KAMERA else "depan"
        self.ambang_toleh = ambang_toleh
        self.n_salam = int(salam_detik * fps)
        self.kunci, self.nama, self.buf = None, None, []
        self.hasil = {}                       # (rakaat, gerakan, ke) -> hasil penilaian
        self.yaw_akhir, self.yaw_salam = [], []
        self.rasio_akhir = []                 # untuk mengenali sudut kamera saat duduk akhir
        self.pra = deque(maxlen=fps)          # frame 1 detik terakhir sebelum gerakan diterima

    @staticmethod
    def _sesuai(nama, grup_obs):
        """Frame dipakai jika posisinya sesuai gerakan (grup_obs None = tidak diketahui -> dipakai)."""
        return grup_obs is None or grup_obs == "SEMUA" or grup_obs == GRUP_GERAKAN.get(nama)

    def _data_dinilai(self):
        """Frame gerakan tanpa bagian awal (transisi), jika sisanya masih cukup."""
        n_awal = int(DETIK_AWAL_DIABAIKAN * self.fps)
        sisa = self.buf[n_awal:]
        return sisa if len(sisa) >= MIN_FRAME_DINILAI else self.buf

    def _tutup(self):
        if self.kunci is None:
            return
        if self.nama == "Salam":
            self.hasil[self.kunci] = self._nilai_salam()
        elif self.nama in GRUP_GERAKAN:
            self.hasil[self.kunci] = nilai_gerakan(self.nama, self._data_dinilai(), self.kamera)

    def _nilai_salam(self):
        if len(self.yaw_akhir) < 15 or not self.yaw_salam:
            return {"status": "tidak dinilai", "pesan": ["data arah kepala kurang"], "kamera": "-", "nilai": {}}
        patokan = float(np.median(self.yaw_akhir[:15]))
        dev = np.array(self.yaw_akhir[15:] + self.yaw_salam) - patokan
        kanan = int((dev > self.ambang_toleh).sum())
        kiri = int((dev < -self.ambang_toleh).sum())
        kamera = self.kamera
        pesan, catatan = [], ""
        if kamera == "depan":
            # dari depan, tolehan ke kanan dan ke kiri sama-sama terlihat -> keduanya wajib
            if kanan < 4 or kiri < 4:
                pesan.append("Salam belum menoleh ke kedua sisi (kanan dan kiri)")
            ideal = "kedua sisi >= 4 frame"
        else:
            # dari samping kiri/kanan, tolehan MENJAUHI kamera tidak terlihat (wajah tertutup
            # kepala), jadi cukup satu tolehan yang jelas (yang menghadap kamera)
            if max(kanan, kiri) < 4:
                pesan.append("Salam belum menoleh")
            elif min(kanan, kiri) < 4:
                catatan = "sisi yang menjauhi kamera tidak terlihat dari kamera samping"
            ideal = f"minimal 1 sisi >= 4 frame (kamera {kamera})"
        detail = [{"kriteria": "toleh_kanan_kiri", "kamera_kriteria": "semua",
                   "ideal": f"{ideal} (ambang {self.ambang_toleh})", "agregat": "jumlah frame",
                   "frame": len(dev), "frame_ada": len(dev), "nilai": f"sisi 1: {kanan}, sisi 2: {kiri}",
                   "hasil": ("LOLOS" + (f" ({catatan})" if catatan else "")) if not pesan else "GAGAL: " + pesan[0]}]
        return {"status": "BENAR" if not pesan else "KURANG TEPAT", "pesan": pesan, "kamera": kamera,
                "nilai": {"toleh_sisi_1": kanan, "toleh_sisi_2": kiri}, "detail": detail, "catatan": catatan}

    def update(self, kunci, nama, metrik, yaw=None, grup_obs="SEMUA"):
        """kunci = (rakaat, gerakan, ke); metrik = hasil hitung_metrik() atau None jika pose hilang;
        grup_obs = kelompok posisi yang terlihat saat ini (BERDIRI/TANGAN_ATAS/RUKUK/SUJUD/DUDUK)."""
        if kunci != self.kunci:
            self._tutup()
            # frame sesaat sebelum gerakan diterima (masa stabil) ikut dinilai jika posisinya sesuai,
            # misalnya puncak angkat tangan saat takbir
            self.kunci, self.nama = kunci, nama
            self.buf = [m for g, m in self.pra if m is not None and self._sesuai(nama, g)]
            if nama == "Tahyat_Akhir":
                self.yaw_akhir, self.rasio_akhir = [], []
            if nama == "Salam":
                self.yaw_salam = []
        self.pra.append((grup_obs, metrik))
        if nama == "Tahyat_Akhir" and metrik is not None:
            self.rasio_akhir.append(metrik["rasio_bahu"])
        if metrik is not None and self._sesuai(nama, grup_obs):
            self.buf.append(metrik)
        if yaw is not None:
            if nama == "Tahyat_Akhir":
                self.yaw_akhir.append(yaw)
            elif nama == "Salam" and len(self.yaw_salam) < self.n_salam:
                self.yaw_salam.append(yaw)

    def status_sekarang(self):
        """Penilaian sementara (seluruh gerakan sejauh ini) untuk tampilan realtime."""
        if self.nama == "Salam":
            h = self._nilai_salam()
            if h["status"] == "tidak dinilai":
                return None
            k, l = h["nilai"]["toleh_sisi_1"], h["nilai"]["toleh_sisi_2"]
            if h["status"] != "BENAR":           # belum menoleh ke dua sisi: tunggu (bukan salah)
                h = dict(h, status="menunggu", pesan=[f"Menoleh: sisi 1 {'sudah' if k >= 4 else 'belum'}, "
                                                    f"sisi 2 {'sudah' if l >= 4 else 'belum'}"])
            elif h.get("catatan"):
                h = dict(h, pesan=["Sesuai (" + h["catatan"] + ")"])
            h["utama"] = None
            return h
        if self.nama not in GRUP_GERAKAN:
            return None
        n_awal = int(DETIK_AWAL_DIABAIKAN * self.fps)
        if len(self.buf) < n_awal + MIN_FRAME_DINILAI:
            return None                       # masih awal gerakan (transisi): belum dinilai
        # Dinilai dari SELURUH gerakan sejauh ini (bukan 1 detik terakhir), dengan cara yang
        # SAMA seperti penilaian akhir -> kotak merah di layar = tanda silang di hasil.
        return nilai_gerakan(self.nama, self.buf[n_awal:], self.kamera)

    def selesai(self):
        self._tutup()
        self.kunci = None
        return self.hasil