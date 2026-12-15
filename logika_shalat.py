"""
LOGIKA URUTAN GERAKAN SHALAT
============================
Model BiLSTM menebak gerakan per window (1 detik). Tebakan per window bisa
meloncat saat transisi. Kelas ini mengubah tebakan itu menjadi urutan
gerakan shalat yang masuk akal:

  1. Sebelum Takbiratul Ihram terdeteksi  -> status "Bersiap".
  2. Gerakan baru diterima hanya jika STABIL (default 0,5 detik) dan sesuai
     URUTAN shalat. Tebakan sesaat saat transisi diabaikan.
  3. Model cukup mengenali kelompok posisi (berdiri, tangan di atas, rukuk,
     sujud, duduk). Nama gerakan ditentukan oleh urutan, misalnya:
       - berdiri setelah takbir = Qiyam, berdiri setelah rukuk = I'tidal
       - duduk di antara dua sujud = Duduk Diantara Dua Sujud
       - duduk setelah sujud kedua rakaat 2 (shalat > 2 rakaat) = Tahyat Awal
       - duduk setelah sujud kedua rakaat terakhir = Tahyat Akhir
  4. Salam = masih duduk akhir tetapi kepala menoleh (aturan arah kepala).
  5. Qunut = tangan terangkat lama (>= 2 detik). Hanya benar saat I'tidal
     rakaat terakhir shalat Subuh. Di tempat lain -> PERINGATAN.
  6. Urutan salah: jika posisi yang stabil (default 2 detik) tidak sesuai urutan,
     sistem memberi PERINGATAN. Jika posisi itu ada di urutan rakaat yang SAMA
     (mis. Qiyam langsung Sujud), sistem pindah ke sana dan gerakan yang dilewati
     dicatat "terlewat". Rakaat TIDAK PERNAH bertambah karena lompatan; rakaat
     baru dimulai hanya setelah rakaat sebelumnya selesai (sujud kedua /
     tahyat awal, lalu berdiri).
  8. Pemeriksaan geometri: model kadang menebak Sujud saat bangkit dari rukuk atau
     saat awal duduk. Sujud hanya diterima jika KEPALA LEBIH RENDAH DARI PINGGUL.
     Jika kepala jelas di atas pinggul, tebakan Sujud diabaikan dan dipakai posisi
     lain yang paling mungkin.
  7. Jika pose hilang >= 1 detik tepat saat yang diharapkan Sujud (kamera depan,
     tubuh tertutup), Sujud dianggap terjadi dengan status "perkiraan".

File ini tidak bergantung pada MediaPipe/TensorFlow, sehingga mudah diuji
dan dipindahkan ke Dart (Flutter).
"""
from collections import deque

GRUP = {
    "Qiyam": "BERDIRI", "I_tidal": "BERDIRI",
    "Takbiratul_Ihram": "TANGAN_ATAS", "Qunut": "TANGAN_ATAS",
    "Rukuk": "RUKUK", "Sujud": "SUJUD",
    "Duduk_Diantara_Dua_Sujud": "DUDUK", "Tahyat_Awal": "DUDUK",
    "Tahyat_Akhir": "DUDUK", "Salam": "DUDUK",
}
BERDIRI_SEMUA = ("BERDIRI", "TANGAN_ATAS")

NAMA_TAMPIL = {
    "Takbiratul_Ihram": "Takbiratul Ihram", "Qiyam": "Qiyam", "Rukuk": "Rukuk",
    "I_tidal": "I'tidal", "Qunut": "Qunut", "Sujud": "Sujud",
    "Duduk_Diantara_Dua_Sujud": "Duduk Diantara Dua Sujud",
    "Tahyat_Awal": "Tahyat Awal", "Tahyat_Akhir": "Tahyat Akhir", "Salam": "Salam",
    "Peringatan": "PERINGATAN",
}
NAMA_POSISI = {"BERDIRI": "berdiri", "TANGAN_ATAS": "berdiri dengan tangan terangkat",
               "RUKUK": "rukuk", "SUJUD": "sujud", "DUDUK": "duduk"}


def buat_urutan(jumlah_rakaat):
    """Daftar gerakan wajib yang diharapkan, berurutan."""
    seq = [{"nama": "Takbiratul_Ihram", "rakaat": 1, "ke": 1}]
    for r in range(1, jumlah_rakaat + 1):
        seq += [{"nama": "Qiyam", "rakaat": r, "ke": 1},
                {"nama": "Rukuk", "rakaat": r, "ke": 1},
                {"nama": "I_tidal", "rakaat": r, "ke": 1},
                {"nama": "Sujud", "rakaat": r, "ke": 1},
                {"nama": "Duduk_Diantara_Dua_Sujud", "rakaat": r, "ke": 1},
                {"nama": "Sujud", "rakaat": r, "ke": 2}]
        if r == jumlah_rakaat:
            seq += [{"nama": "Tahyat_Akhir", "rakaat": r, "ke": 1},
                    {"nama": "Salam", "rakaat": r, "ke": 1}]
        elif r == 2:
            seq += [{"nama": "Tahyat_Awal", "rakaat": r, "ke": 1}]
    for s in seq:
        s["grup"] = GRUP[s["nama"]]
    return seq


def cocok(grup_obs, grup_target):
    """Berdiri dengan tangan di atas tetap dianggap berdiri (mis. mengangkat tangan
    saat bangkit), kecuali target memang 'tangan di atas' (Takbiratul Ihram)."""
    if grup_obs == grup_target:
        return True
    return grup_target == "BERDIRI" and grup_obs in BERDIRI_SEMUA


class PengurutShalat:
    def __init__(self, kelas, jumlah_rakaat=2, nama_shalat="", fps=15, min_prob=0.6, rata_window=3,
                 stabil_detik=0.5, lompat_detik=2.0, qunut_detik=2.0,
                 hilang_sujud_detik=1.0, ambang_toleh=0.025, patokan_toleh_detik=1.0,
                 ambang_kepala_sujud=0.0):
        self.kelas = list(kelas)
        self.jumlah_rakaat = jumlah_rakaat
        self.urutan = buat_urutan(jumlah_rakaat)
        self.qunut_boleh = nama_shalat.lower() == "subuh"   # qunut hanya di I'tidal rakaat terakhir Subuh
        self.peringatan, self.t_peringatan, self.t_sekarang = "", -99.0, 0.0
        self.sudah_diperingatkan = None      # agar satu kesalahan tidak diperingatkan berulang
        self.salah_kunci, self.n_salah = None, 0
        self.n_update, self.salah_update = 0, -9
        self.min_prob = min_prob
        self.n_stabil = max(1, round(stabil_detik * fps))
        self.n_lompat = max(1, round(lompat_detik * fps))
        self.n_qunut = max(1, round(qunut_detik * fps))
        self.n_hilang = max(1, round(hilang_sujud_detik * fps))
        self.n_patokan = max(1, round(patokan_toleh_detik * fps))
        self.ambang_toleh = ambang_toleh
        self.ambang_kepala_sujud = ambang_kepala_sujud
        self.yaw_buf = deque(maxlen=3)
        self.toleh_riwayat = deque(maxlen=max(1, round(fps)))   # ~1 detik terakhir
        self.toleh_maks = 0.0            # tolehan terbesar selama duduk akhir (untuk diagnosa)
        self.p_buf = deque(maxlen=rata_window)
        self.i = -1                      # indeks gerakan sekarang di self.urutan (-1 = bersiap)
        self.qunut = False               # sedang qunut (opsional, di luar urutan wajib)
        self.kandidat, self.n_kandidat = None, 0
        self.n_hilang_beruntun = 0
        self.yaw_patokan, self.toleh = [], 0.0
        self.catatan = []                # riwayat: gerakan yang diterima / terlewat
        self.selesai = False
        self.obs_terakhir = None

    # ------------------------------------------------------------
    def _catat(self, idx, t, status):
        g = self.urutan[idx]
        self.catatan.append({"detik": round(t, 2), "rakaat": g["rakaat"], "gerakan": g["nama"],
                             "ke": g["ke"], "status": status})

    def _peringatkan(self, t, teks, kunci):
        if self.sudah_diperingatkan == kunci:
            return
        self.sudah_diperingatkan = kunci
        self.peringatan, self.t_peringatan = teks, t
        rakaat = self.urutan[self.i]["rakaat"] if self.i >= 0 else 0
        self.catatan.append({"detik": round(t, 2), "rakaat": rakaat, "gerakan": "Peringatan",
                             "ke": 1, "status": "peringatan: " + teks})

    def _maju(self, j, t, status="terdeteksi"):
        if j > self.i + 1:
            dilewati = ", ".join(NAMA_TAMPIL[self.urutan[k]["nama"]] for k in range(self.i + 1, j))
            self._peringatkan(t, f"Urutan salah: {dilewati} terlewat", ("lompat", j))
        for k in range(self.i + 1, j):           # gerakan yang dilewati
            self._catat(k, t, "terlewat")
        self.i = j
        self.qunut = False
        self.kandidat, self.n_kandidat = None, 0
        self.yaw_patokan, self.toleh = [], 0.0
        self.toleh_riwayat.clear(); self.yaw_buf.clear()
        self._catat(j, t, status)
        if self.urutan[j]["nama"] == "Salam":
            self.selesai = True

    def _hitung(self, target, n_perlu):
        """Tambah hitungan kandidat; True jika sudah stabil cukup lama."""
        if self.kandidat != target:
            self.kandidat, self.n_kandidat = target, 0
        self.n_kandidat += 1
        return self.n_kandidat >= n_perlu

    # ------------------------------------------------------------
    def update(self, t, prob=None, yaw=None, tinggi_kepala=None):
        """tinggi_kepala = (y hidung - y tengah pinggul) / panjang badan, sumbu y ke bawah:
        positif = kepala lebih rendah dari pinggul (sujud), negatif = kepala di atas."""
        """t = detik; prob = probabilitas 10 kelas dari model (None jika pose tidak
        terdeteksi); yaw = arah kepala (hidung - tengah telinga) / lebar bahu."""
        self.t_sekarang = t
        self.n_update += 1
        if self.selesai:
            return self.status()

        # --- pose hilang ---
        if prob is None:
            self.n_hilang_beruntun += 1
            self.obs_terakhir = None
            j = self.i + 1
            if (self.i >= 0 and j < len(self.urutan) and self.urutan[j]["grup"] == "SUJUD"
                    and self.n_hilang_beruntun >= self.n_hilang):
                self._maju(j, t, "perkiraan (pose tidak terlihat)")
            return self.status()
        self.n_hilang_beruntun = 0

        # --- observasi: kelompok posisi dari rata-rata probabilitas beberapa window ---
        self.p_buf.append(list(prob))
        rata = [sum(p[c] for p in self.p_buf) / len(self.p_buf) for c in range(len(self.kelas))]
        skor = {}
        for c, nama in enumerate(self.kelas):
            g = GRUP[nama]
            skor[g] = skor.get(g, 0.0) + rata[c]
        g_obs = max(skor, key=skor.get)
        # Pemeriksaan geometri sujud
        if g_obs == "SUJUD" and tinggi_kepala is not None and tinggi_kepala < self.ambang_kepala_sujud:
            sisa = {g: v for g, v in skor.items() if g != "SUJUD"}
            total = sum(sisa.values()) + 1e-9
            skor = {g: v / total for g, v in sisa.items()}
            g_obs = max(skor, key=skor.get)
        self.obs_terakhir = g_obs if skor[g_obs] >= self.min_prob else None

        # --- duduk akhir: Tahyat Akhir -> Salam lewat tolehan kepala ---
        # Dicek SEBELUM tebakan model, karena saat menoleh model sering ragu
        # (salam/tahyat akhir/duduk bercampur) atau menebak kelas lain.
        if 0 <= self.i < len(self.urutan) - 1 and self.urutan[self.i + 1]["nama"] == "Salam":
            if yaw is not None:
                self.yaw_buf.append(yaw)
                yaw_halus = sorted(self.yaw_buf)[len(self.yaw_buf) // 2]
                if len(self.yaw_patokan) < self.n_patokan:
                    self.yaw_patokan.append(yaw_halus)      # patokan: ~1 detik pertama duduk akhir
                else:
                    pat = sorted(self.yaw_patokan)[len(self.yaw_patokan) // 2]
                    self.toleh = abs(yaw_halus - pat)
                    self.toleh_maks = max(self.toleh_maks, self.toleh)
                    # Salam: kepala menoleh pada sebagian besar frame dalam ~1 detik terakhir
                    # (tidak harus berturut-turut, karena deteksi kepala bisa goyang)
                    self.toleh_riwayat.append(self.toleh > self.ambang_toleh)
                    if sum(self.toleh_riwayat) >= self.n_stabil:
                        self._maju(self.i + 1, t)
            return self.status()

        if self.obs_terakhir is None:
            return self.status()            # tidak yakin: tetap di gerakan sekarang

        # --- sebelum takbir: bersiap ---
        if self.i < 0:
            if g_obs == "TANGAN_ATAS" and self._hitung(0, self.n_stabil):
                self._maju(0, t)
            elif g_obs != "TANGAN_ATAS":
                self.kandidat, self.n_kandidat = None, 0
            return self.status()

        sekarang = self.urutan[self.i]
        j = self.i + 1
        berikut = self.urutan[j] if j < len(self.urutan) else None

        if berikut is not None and berikut["nama"] == "Salam":
            return self.status()                # Tahyat Akhir -> Salam diurus di atas

        # --- gerakan berikutnya sesuai urutan ---
        if berikut is not None and cocok(g_obs, berikut["grup"]) and not cocok(g_obs, sekarang["grup"]):
            if self._hitung(j, self.n_stabil):
                self._maju(j, t)
            return self.status()
        if berikut is not None and cocok(g_obs, berikut["grup"]) and sekarang["grup"] == "TANGAN_ATAS":
            # Takbiratul Ihram -> Qiyam: tangan turun (berdiri biasa)
            if g_obs == "BERDIRI" and self._hitung(j, self.n_stabil):
                self._maju(j, t)
            return self.status()

        # --- masih di gerakan yang sama ---
        if cocok(g_obs, sekarang["grup"]) or (sekarang["grup"] in BERDIRI_SEMUA and g_obs in BERDIRI_SEMUA):
            if sekarang["nama"] in ("Qiyam", "I_tidal") and g_obs == "TANGAN_ATAS":
                if self._hitung("qunut", self.n_qunut):
                    benar = (sekarang["nama"] == "I_tidal" and self.qunut_boleh
                             and sekarang["rakaat"] == self.jumlah_rakaat)
                    if benar:
                        if not self.qunut:
                            self.catatan.append({"detik": round(t, 2), "rakaat": sekarang["rakaat"],
                                                 "gerakan": "Qunut", "ke": 1, "status": "terdeteksi"})
                        self.qunut = True
                    else:
                        self._peringatkan(t, f"Qunut tidak pada tempatnya (rakaat {sekarang['rakaat']}, "
                                             f"saat {NAMA_TAMPIL[sekarang['nama']]})", ("qunut", self.i))
            elif self.kandidat is not None:
                self.kandidat, self.n_kandidat = None, 0
            return self.status()

        # --- posisi tidak sesuai urutan ---
        # Lompat hanya ke gerakan di rakaat yang SAMA; rakaat tidak bertambah karena lompatan.
        for k in range(j + 1, len(self.urutan)):
            if self.urutan[k]["rakaat"] != sekarang["rakaat"]:
                break
            if cocok(g_obs, self.urutan[k]["grup"]) and self.urutan[k]["nama"] != "Salam":
                if self._hitung(k, self.n_lompat):
                    self._maju(k, t)
                return self.status()
        # Pengecualian agar sistem tidak macet: pengguna sudah sampai sujud di rakaat ini
        # lalu RUKUK stabil -> jelas sudah di rakaat berikutnya. Pindah rakaat dengan peringatan.
        if g_obs == "RUKUK" and sekarang["nama"] in ("Sujud", "Duduk_Diantara_Dua_Sujud") \
                and sekarang["rakaat"] < self.jumlah_rakaat:
            k = next(k for k in range(j, len(self.urutan))
                     if self.urutan[k]["rakaat"] == sekarang["rakaat"] + 1 and self.urutan[k]["nama"] == "Rukuk")
            if self._hitung(k, self.n_lompat):
                self._maju(k, t)
            return self.status()
        # Tidak ada tempatnya di rakaat ini: beri peringatan, tetap di gerakan sekarang
        # hitungan terpisah, agar tidak mengganggu hitungan gerakan berikutnya yang sah
        # dan harus BERTURUT-TURUT (tebakan salah yang selang-seling tidak dihitung)
        if self.salah_kunci != g_obs or self.salah_update != self.n_update - 1:
            self.salah_kunci, self.n_salah = g_obs, 0
        self.salah_update = self.n_update
        self.n_salah += 1
        if self.n_salah >= self.n_lompat:
            seharusnya = NAMA_TAMPIL[berikut["nama"]] if berikut else "-"
            self._peringatkan(t, f"Urutan salah: terdeteksi {NAMA_POSISI[g_obs]}, "
                                 f"seharusnya {seharusnya}", ("salah", self.i, g_obs))
        return self.status()

    # ------------------------------------------------------------
    def status(self):
        peringatan = self.peringatan if self.t_sekarang - self.t_peringatan <= 4.0 else ""
        if self.i < 0:
            return {"rakaat": 0, "gerakan": "Bersiap", "teks": "Bersiap - silakan Takbiratul Ihram", "ke": 0,
                    "transisi": False, "selesai": False, "peringatan": peringatan}
        g = self.urutan[self.i]
        nama = "Qunut" if self.qunut else g["nama"]
        teks = NAMA_TAMPIL[nama] + (" (ke-2)" if nama == "Sujud" and g["ke"] == 2 else "")
        return {"rakaat": g["rakaat"], "gerakan": nama, "teks": teks, "ke": g["ke"],
                "transisi": isinstance(self.kandidat, int), "selesai": self.selesai,
                "peringatan": peringatan}

    def ringkasan(self):
        """Semua gerakan wajib beserta statusnya (gerakan yang belum dicapai = 'tidak dilakukan')."""
        hasil = [dict(c) for c in self.catatan]
        for k in range(self.i + 1, len(self.urutan)):
            g = self.urutan[k]
            hasil.append({"detik": "", "rakaat": g["rakaat"], "gerakan": g["nama"], "ke": g["ke"],
                          "status": "tidak dilakukan / tidak terdeteksi"})
        return hasil