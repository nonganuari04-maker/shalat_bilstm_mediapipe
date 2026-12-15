"""
ALAT ANOTASI DETIK MULAI GERAKAN
=================================
Memutar setiap video frame demi frame dengan waktu (detik) tertulis di layar.
Tekan ENTER saat posisi gerakan target sudah tercapai -> detik tersimpan ke CSV.

Struktur folder (sama dengan ekstraksi):
    video/<kelas>/<nama>.MOV

Tombol:
    D  / L      : maju 1 frame
    A  / J      : mundur 1 frame
    W           : maju 0,5 detik
    S           : mundur 0,5 detik
    SPASI       : putar / jeda
    ENTER       : simpan detik sekarang sebagai "mulai gerakan", lanjut ke video berikutnya
    N           : lewati video ini (tidak disimpan)
    B           : kembali ke video sebelumnya
    Q / ESC     : keluar (hasil yang sudah disimpan tetap ada)

Hasil: anotasi_hasil.csv  (bisa dilanjutkan kapan saja; video yang sudah diisi dilewati)
"""

import os
import csv
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = os.path.join(BASE_DIR, "video")
OUT_CSV = os.path.join(BASE_DIR, "anotasi_hasil.csv")
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv")
DISPLAY_HEIGHT = 600          # tinggi jendela (piksel); kecilkan jika jendela terpotong layar
LEWATI_YANG_SUDAH = True      # False = tampilkan juga video yang sudah dianotasi


def daftar_video():
    out = []
    for kelas in sorted(os.listdir(VIDEO_DIR)):
        d = os.path.join(VIDEO_DIR, kelas)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(VIDEO_EXT):
                out.append((kelas, f, os.path.join(d, f)))
    return out


def baca_hasil():
    hasil = {}
    if os.path.exists(OUT_CSV):
        with open(OUT_CSV, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                hasil[r["video"]] = r
    return hasil


def simpan_hasil(hasil):
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video", "kelas", "durasi_detik", "mulai_detik"])
        w.writeheader()
        for k in sorted(hasil, key=lambda x: (hasil[x]["kelas"], x)):
            w.writerow(hasil[k])


def muat_frame(path):
    """Baca semua frame (diperkecil) ke memori agar bisa maju-mundur dengan cepat."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        s = DISPLAY_HEIGHT / h
        frames.append(cv2.resize(fr, (int(w * s), DISPLAY_HEIGHT)))
    cap.release()
    return frames, fps


def gambar(frame, teks_atas, teks_bawah):
    img = frame.copy()
    for i, t in enumerate(teks_atas):
        cv2.rectangle(img, (0, i * 30), (img.shape[1], i * 30 + 30), (0, 0, 0), -1)
        cv2.putText(img, t, (6, i * 30 + 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 if i == 0 else 0.42, (0, 255, 255) if i == 0 else (255, 255, 255),
                    2 if i == 0 else 1)
    baris = teks_bawah.split("|")
    y0 = img.shape[0] - 22 * len(baris)
    cv2.rectangle(img, (0, y0), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
    for j, b in enumerate(baris):
        cv2.putText(img, b.strip(), (6, y0 + 16 + 22 * j), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (200, 200, 200), 1)
    return img


def main():
    videos = daftar_video()
    hasil = baca_hasil()
    if not videos:
        print("Tidak ada video di", VIDEO_DIR)
        return

    i = 0
    if LEWATI_YANG_SUDAH:
        while i < len(videos) and videos[i][1] in hasil:
            i += 1

    win = "Anotasi mulai gerakan"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    while 0 <= i < len(videos):
        kelas, nama, path = videos[i]
        frames, fps = muat_frame(path)
        if not frames:
            print("Gagal dibuka:", nama)
            i += 1
            continue
        n = len(frames)
        durasi = n / fps
        k = 0
        if nama in hasil and hasil[nama]["mulai_detik"] != "":
            k = min(int(round(float(hasil[nama]["mulai_detik"]) * fps)), n - 1)
        main_putar = False
        selesai = sum(1 for v in videos if v[1] in hasil)

        while True:
            t = k / fps
            tersimpan = hasil.get(nama, {}).get("mulai_detik", "-")
            img = gambar(
                frames[k],
                [f"{t:5.2f} s / {durasi:.2f} s  (frame {k + 1}/{n})",
                 nama,
                 f"video {i + 1}/{len(videos)}  selesai {selesai}  tersimpan: {tersimpan}"],
                "D/A: +/-1 frame   W/S: +/-0,5 s   SPASI: putar|ENTER: simpan   N: lewati   B: kembali   Q: keluar",
            )
            cv2.imshow(win, img)
            key = cv2.waitKey(int(1000 / fps) if main_putar else 50) & 0xFF
            # jendela ditutup dengan tombol X -> keluar dengan aman
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                cv2.destroyAllWindows()
                print("Jendela ditutup. Hasil:", OUT_CSV)
                return
            if not main_putar and key == 255:
                continue

            if main_putar and key == 255:
                if k < n - 1:
                    k += 1
                else:
                    main_putar = False
                continue
            if key in (ord("d"), ord("l")):
                k = min(k + 1, n - 1); main_putar = False
            elif key in (ord("a"), ord("j")):
                k = max(k - 1, 0); main_putar = False
            elif key == ord("w"):
                k = min(k + int(round(0.5 * fps)), n - 1); main_putar = False
            elif key == ord("s"):
                k = max(k - int(round(0.5 * fps)), 0); main_putar = False
            elif key == ord(" "):
                main_putar = not main_putar
            elif key in (13, 10):            # ENTER
                hasil[nama] = {"video": nama, "kelas": kelas,
                               "durasi_detik": f"{durasi:.2f}", "mulai_detik": f"{t:.2f}"}
                simpan_hasil(hasil)
                print(f"Simpan: {nama} -> {t:.2f} s")
                i += 1
                break
            elif key == ord("n"):
                i += 1
                break
            elif key == ord("b"):
                i = max(i - 1, 0)
                break
            elif key in (ord("q"), 27):
                cv2.destroyAllWindows()
                print("Keluar. Hasil:", OUT_CSV)
                return

    cv2.destroyAllWindows()
    print("Selesai. Hasil:", OUT_CSV)


if __name__ == "__main__":
    main()
