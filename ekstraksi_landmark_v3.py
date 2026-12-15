"""
EKSTRAKSI LANDMARK MEDIAPIPE POSE + HAND (X, Y) UNTUK BiLSTM  -  v3
v3: window 1 detik (15 frame, geser 5 frame) agar gerakan pendek tetap terpakai,
    frame yang tidak diproses dilewati tanpa decode penuh (lebih cepat).
v2: deteksi tangan dengan crop di sekitar wrist, log penyebab frame gagal,
    posisi window (win_start, seq_len) disimpan untuk membuang window transisi.
MediaPipe Tasks API: PoseLandmarker & HandLandmarker (mode VIDEO)
=============================================================

Struktur folder (relatif terhadap lokasi file ini):
    video/
        Duduk_Diantara_Dua_Sujud/  Duduk_Diantara_Dua_Sujud_LK_Depan_01.MOV ...
        I_tidal/ ...
        ...
    Models/
        pose_landmarker_lite.task
        hand_landmarker.task

Pola nama file: <nama>_<LK|PR>_<Depan|Kiri|Kanan>_<01..03>.<ext>
    LK_01..03 -> subjek 1..3,  PR_01..03 -> subjek 4..6

Fitur per frame (152):
    [  0: 66]  Pose 33 landmark x,y
    [ 66:108]  Tangan kiri 21 x,y     (0 jika tidak ada)
    [108:150]  Tangan kanan 21 x,y    (0 jika tidak ada)
    [150]      flag tangan kiri ada  (1/0)
    [151]      flag tangan kanan ada (1/0)
Koordinat: dipusatkan ke tengah pinggul, dibagi median skala tubuh per window.
Frame yang Pose-nya gagal = 152 nilai nol (di-mask oleh layer Masking).

Output (output_landmark_v3/):
    dataset_windows.npz      -> X (N, WINDOW, 152), y, subject, view, video,
                                win_start, seq_len
    dataset_windows.csv      -> versi CSV (opsional, EXPORT_CSV)
    sequences/<kelas>/*.npy  -> sequence utuh per video (T, 152)
    label_map.json
    log_deteksi.csv
    frame_gagal/<kelas>/<video>/frame_xxxxxx.jpg
"""

import os
import re
import csv
import json

import cv2
import numpy as np
import mediapipe as mp

# ============================================================
# KONFIGURASI
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "video")
OUTPUT_DIR = os.path.join(BASE_DIR, "output_landmark_v4")   # 270 video (sesi 1 + sesi 2)
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv")

# Model .task -> gunakan model yang SAMA dengan aplikasi Flutter
POSE_MODEL = os.path.join(BASE_DIR, "Models", "pose_landmarker_lite.task")
HAND_MODEL = os.path.join(BASE_DIR, "Models", "hand_landmarker.task")

TARGET_FPS = 15          # samakan dengan FPS proses di aplikasi Flutter
WINDOW = 15              # panjang window (frame) = 1 detik pada 15 fps
STRIDE = 5               # geseran window
MIN_VALID_RATIO = 0.6    # window dibuang jika frame valid < 60%
MAX_GAP_INTERP = 5       # celah frame gagal <= 5 diisi interpolasi linear

# Confidence MediaPipe
POSE_DET_CONF = 0.5
POSE_PRES_CONF = 0.5
POSE_TRACK_CONF = 0.5
HAND_DET_CONF = 0.5      # coba 0.3 jika tangan sulit terdeteksi
HAND_PRES_CONF = 0.5
HAND_TRACK_CONF = 0.5

# Filter tambahan
MIN_POSE_VISIBILITY = 0.5
MIN_VALID_LANDMARKS = 20     # minimal landmark Pose terlihat (dari 33); coba 15
HAND_MAX_DIST_RATIO = 0.6    # tangan ditolak jika terlalu jauh dari wrist Pose; coba 1.0

# Deteksi tangan dengan crop di sekitar wrist Pose (tangan tampak lebih besar)
USE_HAND_CROP = True
HAND_CROP_RATIO = 0.9        # sisi kotak crop = 0.9 x skala tubuh
HAND_CROP_MIN_PX = 96        # sisi crop minimal (piksel)
HAND_CROP_SIZE = 256         # crop di-resize ke ukuran ini sebelum dideteksi
L_INDEX_POSE, R_INDEX_POSE = 19, 20

SAVE_FAILED_FRAMES = True
EXPORT_CSV = False   # set True jika butuh CSV (file besar)

SUBJECT_REGEX = re.compile(r"_([A-Za-z]+)_(depan|kiri|kanan)_(\d+)", re.IGNORECASE)
# Pola yang lebih longgar (urutan bebas), mis. Sujud_LK_Depan_01_v2, Sujud_LK_v2_Depan_01
RE_GENDER = re.compile(r"(?<![A-Za-z])(LK|PR)(?![A-Za-z])", re.IGNORECASE)
RE_VIEW_NO = re.compile(r"(depan|kiri|kanan)[_\s-]*(\d+)", re.IGNORECASE)
RE_GENDER_NO = re.compile(r"(?<![A-Za-z])(LK|PR)[_\s-]*(\d+)", re.IGNORECASE)
RE_VIEW = re.compile(r"(depan|kiri|kanan)", re.IGNORECASE)
RE_SESI = re.compile(r"(?:^|[_\s-])v(\d+)(?=$|[_\s.-])", re.IGNORECASE)   # _v2 = sesi/tempat ke-2

# ============================================================
# KONSTANTA FITUR
# ============================================================
N_POSE, N_HAND = 33, 21
FEAT_POSE = N_POSE * 2                               # 66
FEAT_HAND = N_HAND * 2                               # 42
FEATURES_PER_FRAME = FEAT_POSE + 2 * FEAT_HAND + 2   # 152

SL_POSE = slice(0, FEAT_POSE)
SL_LEFT = slice(FEAT_POSE, FEAT_POSE + FEAT_HAND)
SL_RIGHT = slice(FEAT_POSE + FEAT_HAND, FEAT_POSE + 2 * FEAT_HAND)
IDX_LEFT_FLAG = FEATURES_PER_FRAME - 2
IDX_RIGHT_FLAG = FEATURES_PER_FRAME - 1

L_SHOULDER, R_SHOULDER = 11, 12
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24

BaseOptions = mp.tasks.BaseOptions
vision = mp.tasks.vision


# ============================================================
# FUNGSI BANTU
# ============================================================
def parse_subject(file_name):
    """LK_01..03 -> 1..3, PR_01..03 -> 4..6, tidak cocok -> -1.
    Penanda sesi (_v2) tidak mengubah nomor subjek: orangnya sama."""
    stem = os.path.splitext(file_name)[0]
    m = SUBJECT_REGEX.search(stem)
    if m and m.group(1).upper() in ("LK", "PR"):
        kode, nomor = m.group(1).upper(), int(m.group(3))
    else:
        g = RE_GENDER.search(stem)
        n = RE_VIEW_NO.search(stem) or RE_GENDER_NO.search(stem)
        if not g or not n:
            return -1
        kode, nomor = g.group(1).upper(), int(n.group(2))
    return nomor if kode == "LK" else nomor + 3


def parse_view(file_name):
    m = RE_VIEW.search(os.path.splitext(file_name)[0])
    return m.group(1).lower() if m else "unknown"


def parse_sesi(file_name):
    """Sesi/tempat rekaman: tanpa penanda = 1, '_v2' = 2, dst."""
    m = RE_SESI.search(os.path.splitext(file_name)[0])
    return int(m.group(1)) if m else 1


def to_pixel(landmarks, w, h):
    """Landmark ternormalisasi MediaPipe -> koordinat piksel (rasio aspek benar)."""
    return np.array([[lm.x * w, lm.y * h] for lm in landmarks], dtype=np.float32)


def body_scale(pose_px):
    """Skala tubuh = max(panjang badan, lebar bahu) agar stabil saat rukuk/sujud."""
    sh_mid = (pose_px[L_SHOULDER] + pose_px[R_SHOULDER]) / 2
    hip_mid = (pose_px[L_HIP] + pose_px[R_HIP]) / 2
    torso = np.linalg.norm(sh_mid - hip_mid)
    shoulder = np.linalg.norm(pose_px[L_SHOULDER] - pose_px[R_SHOULDER])
    return max(torso, shoulder)


def assign_hands(hands_px, pose_px):
    """
    Tentukan tangan kiri/kanan berdasarkan kedekatan wrist Hand (titik 0)
    dengan wrist Pose (15 = kiri, 16 = kanan). Label handedness MediaPipe
    tidak dipakai karena sering tertukar pada kamera non-selfie.
    """
    left = right = None
    if pose_px is None or not hands_px:
        return left, right

    lw, rw = pose_px[L_WRIST], pose_px[R_WRIST]
    max_dist = HAND_MAX_DIST_RATIO * body_scale(pose_px)

    def dist(a, b):
        return float(np.linalg.norm(a - b))

    if len(hands_px) == 1:
        h0 = hands_px[0]
        d_l, d_r = dist(h0[0], lw), dist(h0[0], rw)
        if min(d_l, d_r) <= max_dist:
            if d_l <= d_r:
                left = h0
            else:
                right = h0
    else:
        h0, h1 = hands_px[0], hands_px[1]
        cost_a = dist(h0[0], lw) + dist(h1[0], rw)   # h0 kiri, h1 kanan
        cost_b = dist(h0[0], rw) + dist(h1[0], lw)   # h0 kanan, h1 kiri
        cand_l, cand_r = (h0, h1) if cost_a <= cost_b else (h1, h0)
        if dist(cand_l[0], lw) <= max_dist:
            left = cand_l
        if dist(cand_r[0], rw) <= max_dist:
            right = cand_r
    return left, right


def interpolate_gaps(arrays, valid, max_gap):
    """Isi celah tidak valid (<= max_gap frame) yang diapit frame valid."""
    arrays = list(arrays)
    valid = list(valid)
    n = len(valid)
    i = 0
    while i < n:
        if valid[i]:
            i += 1
            continue
        start = i
        while i < n and not valid[i]:
            i += 1
        end = i
        gap = end - start
        if start > 0 and end < n and gap <= max_gap:
            a, b = arrays[start - 1], arrays[end]
            for k in range(gap):
                t = (k + 1) / (gap + 1)
                arrays[start + k] = a + (b - a) * t
                valid[start + k] = True
    return arrays, valid


def build_sequence(pose_list, left_list, right_list, pose_valid):
    """
    Susun sequence (T, 152) yang dipusatkan ke tengah pinggul (belum dibagi
    skala) + skala tubuh per frame. Skala diterapkan per window.
    """
    T = len(pose_list)
    seq = np.zeros((T, FEATURES_PER_FRAME), dtype=np.float32)
    frame_scale = np.zeros(T, dtype=np.float32)

    left_valid = [x is not None for x in left_list]
    right_valid = [x is not None for x in right_list]

    pose_list, pose_valid = interpolate_gaps(pose_list, pose_valid, MAX_GAP_INTERP)
    left_list, left_valid = interpolate_gaps(left_list, left_valid, MAX_GAP_INTERP)
    right_list, right_valid = interpolate_gaps(right_list, right_valid, MAX_GAP_INTERP)

    for t in range(T):
        if not pose_valid[t]:
            continue
        pose = pose_list[t]
        center = (pose[L_HIP] + pose[R_HIP]) / 2
        frame_scale[t] = body_scale(pose)

        seq[t, SL_POSE] = (pose - center).reshape(-1)
        if left_valid[t] and left_list[t] is not None:
            seq[t, SL_LEFT] = (left_list[t] - center).reshape(-1)
            seq[t, IDX_LEFT_FLAG] = 1.0
        if right_valid[t] and right_list[t] is not None:
            seq[t, SL_RIGHT] = (right_list[t] - center).reshape(-1)
            seq[t, IDX_RIGHT_FLAG] = 1.0
    return seq, np.array(pose_valid, dtype=bool), frame_scale


def apply_scale(seq, valid, frame_scale):
    """Bagi koordinat dengan median skala tubuh frame valid (flag tidak ikut)."""
    out = seq.copy()
    scales = frame_scale[valid & (frame_scale > 1e-6)]
    scale = float(np.median(scales)) if len(scales) else 1.0
    out[:, :IDX_LEFT_FLAG] /= scale
    return out


def make_windows(seq, valid, frame_scale):
    """
    Potong sequence menjadi window berukuran tetap; skala per window.
    Mengembalikan list (window, frame_awal).
    """
    T = len(seq)
    windows = []
    if T == 0:
        return windows
    if T < WINDOW:
        if valid.mean() >= MIN_VALID_RATIO:
            w = apply_scale(seq, valid, frame_scale)
            pad = np.zeros((WINDOW - T, FEATURES_PER_FRAME), dtype=np.float32)
            windows.append((np.vstack([w, pad]), 0))
        return windows

    starts = list(range(0, T - WINDOW + 1, STRIDE))
    if starts[-1] != T - WINDOW:
        starts.append(T - WINDOW)
    for s in starts:
        e = s + WINDOW
        if valid[s:e].mean() >= MIN_VALID_RATIO:
            windows.append((apply_scale(seq[s:e], valid[s:e], frame_scale[s:e]), s))
    return windows


def detect_hand_crop(hand_crop_model, rgb, pose_px, side):
    """
    Deteksi satu tangan (side: 'L' / 'R') pada crop di sekitar wrist Pose.
    Mengembalikan landmark tangan (21, 2) dalam piksel frame penuh, atau None.
    """
    H, W = rgb.shape[:2]
    wr = pose_px[L_WRIST if side == "L" else R_WRIST]
    ix = pose_px[L_INDEX_POSE if side == "L" else R_INDEX_POSE]
    center = (wr + ix) / 2
    scale = body_scale(pose_px)
    half = max(HAND_CROP_RATIO * scale, HAND_CROP_MIN_PX) / 2

    x0, y0 = int(max(center[0] - half, 0)), int(max(center[1] - half, 0))
    x1, y1 = int(min(center[0] + half, W)), int(min(center[1] + half, H))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None

    crop = rgb[y0:y1, x0:x1]
    cw, ch = x1 - x0, y1 - y0
    crop = cv2.resize(crop, (HAND_CROP_SIZE, HAND_CROP_SIZE))
    mp_crop = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop))
    res = hand_crop_model.detect(mp_crop)
    if not res.hand_landmarks:
        return None

    best, best_d = None, None
    for hl in res.hand_landmarks:
        pts = np.array([[x0 + lm.x * cw, y0 + lm.y * ch] for lm in hl], dtype=np.float32)
        dd = float(np.linalg.norm(pts[0] - wr))
        if best_d is None or dd < best_d:
            best, best_d = pts, dd
    if best_d > HAND_MAX_DIST_RATIO * scale:
        return None
    return best


# ============================================================
# PROSES SATU VIDEO
# ============================================================
def process_video(video_path, failed_dir):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(src_fps / TARGET_FPS, 1.0)

    pose_list, left_list, right_list, pose_valid = [], [], [], []
    frame_idx, next_take = 0, 0.0
    n_failed_saved = 0
    n_frame_hand_raw = 0      # frame dengan >= 1 tangan terdeteksi (sebelum filter)
    n_hand_raw = 0            # total tangan terdeteksi (sebelum filter)
    n_pose_kosong = 0         # MediaPipe tidak menemukan pose
    n_pose_visib = 0          # pose ada, tapi landmark terlihat < MIN_VALID_LANDMARKS
    n_crop_hit = 0            # tangan didapat dari crop
    n_full_hit = 0            # tangan didapat dari frame penuh (cadangan)

    pose_opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=POSE_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=POSE_DET_CONF,
        min_pose_presence_confidence=POSE_PRES_CONF,
        min_tracking_confidence=POSE_TRACK_CONF,
    )
    hand_opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=HAND_DET_CONF,
        min_hand_presence_confidence=HAND_PRES_CONF,
        min_tracking_confidence=HAND_TRACK_CONF,
    )
    hand_crop_opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=HAND_DET_CONF,
        min_hand_presence_confidence=HAND_PRES_CONF,
    )
    last_ts = -1

    with vision.PoseLandmarker.create_from_options(pose_opts) as pose_model, \
         vision.HandLandmarker.create_from_options(hand_opts) as hand_model, \
         vision.HandLandmarker.create_from_options(hand_crop_opts) as hand_crop_model:

        while True:
            if frame_idx + 1e-6 < next_take:
                if not cap.grab():          # lewati frame tanpa decode penuh
                    break
                frame_idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            next_take += step

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            ts = int(frame_idx * 1000 / src_fps)
            ts = max(ts, last_ts + 1)          # timestamp wajib terus naik
            last_ts = ts

            try:
                pose_res = pose_model.detect_for_video(mp_image, ts)
                hand_res = hand_model.detect_for_video(mp_image, ts)
            except Exception as err:
                print(f"  error frame {frame_idx}: {err}")
                pose_res, hand_res = None, None

            pose_px = None
            if pose_res is not None and pose_res.pose_landmarks:
                lms = pose_res.pose_landmarks[0]
                n_visible = sum(
                    (lm.visibility if lm.visibility is not None else 1.0)
                    >= MIN_POSE_VISIBILITY
                    for lm in lms
                )
                if n_visible >= MIN_VALID_LANDMARKS:
                    pose_px = to_pixel(lms, w, h)
                else:
                    n_pose_visib += 1
            else:
                n_pose_kosong += 1

            hands_px = []
            if hand_res is not None and hand_res.hand_landmarks:
                hands_px = [to_pixel(hl, w, h) for hl in hand_res.hand_landmarks[:2]]
            if hands_px:
                n_frame_hand_raw += 1
                n_hand_raw += len(hands_px)

            left_full, right_full = assign_hands(hands_px, pose_px)
            left = right = None
            if USE_HAND_CROP and pose_px is not None:
                left = detect_hand_crop(hand_crop_model, rgb, pose_px, "L")
                right = detect_hand_crop(hand_crop_model, rgb, pose_px, "R")
                # Jika crop kiri & kanan menangkap tangan yang sama, simpan yang lebih dekat
                if left is not None and right is not None:
                    if np.linalg.norm(left[0] - right[0]) < 0.05 * body_scale(pose_px):
                        d_l = np.linalg.norm(left[0] - pose_px[L_WRIST])
                        d_r = np.linalg.norm(right[0] - pose_px[R_WRIST])
                        if d_l <= d_r:
                            right = None
                        else:
                            left = None
                n_crop_hit += (left is not None) + (right is not None)
            if left is None and left_full is not None:
                left = left_full
                n_full_hit += 1
            if right is None and right_full is not None:
                right = right_full
                n_full_hit += 1

            pose_list.append(pose_px)
            left_list.append(left)
            right_list.append(right)
            pose_valid.append(pose_px is not None)

            if pose_px is None and SAVE_FAILED_FRAMES:
                os.makedirs(failed_dir, exist_ok=True)
                path = os.path.join(failed_dir, f"frame_{frame_idx:06d}.jpg")
                if cv2.imwrite(path, frame):
                    n_failed_saved += 1

            frame_idx += 1

    cap.release()

    n_total = len(pose_valid)
    n_detected = int(sum(pose_valid))
    seq, valid_after, frame_scale = build_sequence(
        pose_list, left_list, right_list, pose_valid)

    return {
        "seq": seq,
        "valid": valid_after,
        "scale": frame_scale,
        "total": n_total,
        "detected": n_detected,
        "failed": n_total - n_detected,
        "interpolated": int(valid_after.sum()) - n_detected,
        "failed_saved": n_failed_saved,
        "hand_raw_ratio": n_frame_hand_raw / n_total if n_total else 0.0,
        "hand_raw_total": n_hand_raw,
        "pose_kosong": n_pose_kosong,
        "pose_visib": n_pose_visib,
        "crop_hit": n_crop_hit,
        "full_hit": n_full_hit,
        "left_ratio": float(seq[:, IDX_LEFT_FLAG].mean()) if n_total else 0.0,
        "right_ratio": float(seq[:, IDX_RIGHT_FLAG].mean()) if n_total else 0.0,
    }


# ============================================================
# EKSPOR CSV (opsional)
# ============================================================
def export_csv(X, y, subjects, views, videos, id2label, path):
    cols = ([f"pose{i}_{a}" for i in range(N_POSE) for a in "xy"] +
            [f"lhand{i}_{a}" for i in range(N_HAND) for a in "xy"] +
            [f"rhand{i}_{a}" for i in range(N_HAND) for a in "xy"] +
            ["lhand_ada", "rhand_ada"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["window_id", "frame", "video", "subjek", "sudut", "label"] + cols)
        for i in range(len(X)):
            for t in range(X.shape[1]):
                writer.writerow(
                    [i, t, videos[i], subjects[i], views[i], id2label[y[i]]] +
                    [f"{v:.6f}" for v in X[i, t]]
                )


# ============================================================
# MAIN
# ============================================================
def main():
    for p in (DATASET_DIR, POSE_MODEL, HAND_MODEL):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Tidak ditemukan: {p}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    seq_dir = os.path.join(OUTPUT_DIR, "sequences")
    failed_root = os.path.join(OUTPUT_DIR, "frame_gagal")

    classes = sorted(d for d in os.listdir(DATASET_DIR)
                     if os.path.isdir(os.path.join(DATASET_DIR, d)))
    label_map = {name: i for i, name in enumerate(classes)}
    id2label = {i: name for name, i in label_map.items()}
    with open(os.path.join(OUTPUT_DIR, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)

    # --- Cek nama file dulu (sebelum proses yang lama) ---
    semua, salah = [], []
    for label in classes:
        for fn in sorted(os.listdir(os.path.join(DATASET_DIR, label))):
            if fn.lower().endswith(VIDEO_EXT):
                info = (label, fn, parse_subject(fn), parse_view(fn), parse_sesi(fn))
                semua.append(info)
                if info[2] == -1 or info[3] == "unknown":
                    salah.append(info)
    from collections import Counter
    print(f"Total video: {len(semua)}")
    print("Per subjek & sesi:", dict(sorted(Counter((f"S{s}", f"v{v}") for _, _, s, _, v in semua).items())))
    print("Per kelas:", dict(Counter(l for l, *_ in semua)))
    kembar = [k for k, n in Counter((l, s, v, ss) for l, _, s, v, ss in semua).items() if n > 1]
    for l, s_, v, ss in kembar:
        salah += [x for x in semua if (x[0], x[2], x[3], x[4]) == (l, s_, v, ss)]
    if kembar:
        print("\nADA VIDEO KEMBAR (kelas, subjek, sudut, sesi sama). Video sesi baru harus diberi '_v2':")
        for x in salah:
            print(f"  {x[0]}/{x[1]}")
        return
    if salah:
        print("\nNAMA FILE TIDAK DIKENALI (subjek/sudut), perbaiki dulu:")
        for l, fn, *_ in salah:
            print(f"  {l}/{fn}")
        return

    X, y, subjects, views, videos, sesi_list = [], [], [], [], [], []
    win_start, seq_len = [], []
    log_rows = []
    tot_frame = tot_detect = tot_fail = tot_interp = 0
    total_video = gagal_buka = 0

    for label in classes:
        class_dir = os.path.join(DATASET_DIR, label)
        files = sorted(f for f in os.listdir(class_dir)
                       if f.lower().endswith(VIDEO_EXT))
        for file_name in files:
            total_video += 1
            video_path = os.path.join(class_dir, file_name)
            stem = os.path.splitext(file_name)[0]
            subject = parse_subject(file_name)
            view = parse_view(file_name)
            sesi = parse_sesi(file_name)
            print(f"[{label}] {file_name} (subjek {subject}, {view}, sesi {sesi})")

            res = process_video(video_path, os.path.join(failed_root, label, stem))
            if res is None:
                gagal_buka += 1
                print("  GAGAL dibuka")
                continue

            os.makedirs(os.path.join(seq_dir, label), exist_ok=True)
            np.save(os.path.join(seq_dir, label, stem + ".npy"),
                    apply_scale(res["seq"], res["valid"], res["scale"]))

            wins = make_windows(res["seq"], res["valid"], res["scale"])
            for wdw, start in wins:
                win_start.append(start)
                seq_len.append(res["total"])
                X.append(wdw)
                y.append(label_map[label])
                subjects.append(subject)
                views.append(view)
                videos.append(f"{label}/{file_name}")
                sesi_list.append(sesi)

            persen = res["detected"] / res["total"] * 100 if res["total"] else 0.0
            log_rows.append([
                file_name, label, subject, view, sesi, res["total"], res["detected"],
                res["failed"], res["interpolated"], f"{persen:.2f}",
                f"{res['hand_raw_ratio'] * 100:.2f}", res["hand_raw_total"],
                f"{res['left_ratio'] * 100:.2f}", f"{res['right_ratio'] * 100:.2f}",
                res["pose_kosong"], res["pose_visib"],
                res["crop_hit"], res["full_hit"],
                res["failed_saved"], len(wins),
            ])
            tot_frame += res["total"]
            tot_detect += res["detected"]
            tot_fail += res["failed"]
            tot_interp += res["interpolated"]
            print(f"  {res['total']} frame | {res['detected']} pose | "
                  f"{res['failed']} gagal | {res['interpolated']} interp | "
                  f"tangan mentah {res['hand_raw_ratio'] * 100:.1f}% | "
                  f"L {res['left_ratio'] * 100:.1f}% R {res['right_ratio'] * 100:.1f}% | "
                  f"{len(wins)} window")
            print(f"  pose kosong {res['pose_kosong']} | visibility rendah {res['pose_visib']} | "
                  f"tangan crop {res['crop_hit']} | tangan frame penuh {res['full_hit']}")

    X = np.array(X, dtype=np.float32).reshape(-1, WINDOW, FEATURES_PER_FRAME)
    y = np.array(y, dtype=np.int64)
    subjects = np.array(subjects, dtype=np.int64)

    np.savez_compressed(
        os.path.join(OUTPUT_DIR, "dataset_windows.npz"),
        X=X, y=y, subject=subjects, view=np.array(views), video=np.array(videos),
        win_start=np.array(win_start, dtype=np.int64),
        seq_len=np.array(seq_len, dtype=np.int64),
        sesi=np.array(sesi_list, dtype=np.int64),
    )

    with open(os.path.join(OUTPUT_DIR, "log_deteksi.csv"), "w",
              newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "file", "label", "subjek", "sudut", "sesi", "total_frame", "frame_terdeteksi",
            "frame_gagal", "frame_interpolasi", "persen_deteksi",
            "persen_frame_tangan_mentah", "jumlah_tangan_mentah",
            "persen_tangan_kiri", "persen_tangan_kanan",
            "pose_kosong", "pose_visibility_rendah",
            "tangan_dari_crop", "tangan_dari_frame_penuh",
            "gambar_gagal_tersimpan", "jumlah_window",
        ])
        writer.writerows(log_rows)

    if EXPORT_CSV:
        print("Menulis dataset_windows.csv ...")
        export_csv(X, y, subjects, views, videos, id2label,
                   os.path.join(OUTPUT_DIR, "dataset_windows.csv"))

    print("\n==========================================")
    print("RINGKASAN AKHIR")
    print("==========================================")
    print("Total video          :", total_video)
    print("Video gagal dibuka   :", gagal_buka)
    print("FPS target / window  :", TARGET_FPS, "/", WINDOW, "stride", STRIDE)
    print("Fitur per frame      :", FEATURES_PER_FRAME)
    print("Total frame          :", tot_frame)
    print("Total terdeteksi     :", tot_detect)
    print("Total gagal          :", tot_fail)
    print("Total interpolasi    :", tot_interp)
    if tot_frame:
        print(f"Deteksi keseluruhan  : {tot_detect / tot_frame * 100:.2f}%")
    print("Shape X              :", X.shape)
    print("Window per kelas     :",
          {k: int((y == v).sum()) for k, v in label_map.items()})
    print("Window per subjek    :",
          {int(s): int((subjects == s).sum()) for s in np.unique(subjects)})
    if (subjects == -1).any():
        print("PERINGATAN: ada video tanpa nomor subjek, cek SUBJECT_REGEX")
    print("==========================================")


if __name__ == "__main__":
    main()