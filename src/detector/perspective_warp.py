"""Modul preprocessing geometris v2 (Deformable Template Matching: Outside-In Shrinking).

Algoritma pelurusan sudut pada `deskew_plate`:
  1. Ubah citra crop lewat `Grayscale -> GaussianBlur -> Canny(50, 150)` (tanpa morph close).
  2. Tentukan ukuran matriks pengecekan tetap **5% lebar gambar** (minimal 1x1).
  3. Lakukan *outside-in shrinking* dari keempat sudut frame luar menuju pusat:
     - Matriks bergeser pada sumbu `x` sebesar ordo matriks (`matrix_size`) dan pada sumbu `y`
       sebesar setengah ordo matriks (`max(1, matrix_size // 2)`) agar tidak terlalu ke tengah,
       sebanyak 3 kali lompatan (`k = 0..3`, tanpa berhenti di tengah); kotak dengan jumlah
       piksel putih terbanyak dipilih sebagai edge sebelum digeser ke samping.
     - Gunakan kotak ukuran seragam `matrix_size x matrix_size` dari kotak lompat terpilih,
       lalu geser ke samping sebesar **1 ordo matriks** (`matrix_size`, agar piksel tidak
       diperiksa 2 kali). Di tiap langkah, cek 2 kali: pertama dengan sedikit pergeseran
       `y` (naik untuk titik atas `TL/TR`, turun untuk titik bawah `BL/BR`), dan jika tidak
       ada putihnya, kembali cek tanpa pergeseran `y`. Jika keduanya tetap ada putih
       (`wc > 0`), jadikan kotak baru sebagai acuan; jika keduanya kosong (`wc == 0`),
       kotak sebelumnya otomatis menjadi kotak edge.
     - Dari kotak matriks edge tersebut, cari piksel putih yang paling jauh dari pusat
       gambar sebagai koordinat sudut.
     - Pilih sudut dengan jumlah piksel putih terbanyak sebagai **Sudut 1** dan sudut diagonal
       berseberangannya sebagai **Sudut 2**.
  4. Buat kotak skew awal terbesar dari 2 titik temu (`x_left..x_right`, `y_top..y_bot`),
     cari **Sudut 3** dengan menggeser sumbu `x` maupun `y` (penambahan putih terbanyak),
     lalu cari **Sudut 4** seperti pergeseran ke samping dengan keistimewaan memilih 3 rute
     (`sedikit ke atas`, `lurus`, `sedikit ke bawah`, batas `y` setengah ordo matriks) ke arah
     putih terbanyak, kemudian koreksi perspektif + crop (`cv2.getPerspectiveTransform` + `cv2.warpPerspective`).

Interface Contract: input dan output berupa NumPy uint8 BGR berbentuk (H, W, 3).

Uji cepat dari terminal (dari root repo):
    python src/detector/perspective_warp.py gambar_uji.jpg hasil_warp.png
"""

from __future__ import annotations

import sys
from typing import Any

import cv2
import numpy as np


def _validate_bgr_image(image: np.ndarray, name: str = "image") -> None:
    """Validasi kontrak NumPy uint8 BGR berbentuk (H, W, 3)."""
    if not isinstance(image, np.ndarray):
        raise ValueError(f"{name} harus berupa NumPy ndarray.")
    if image.dtype != np.uint8:
        raise ValueError(f"{name} harus bertipe uint8, bukan {image.dtype}.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"{name} harus berbentuk (H, W, 3), bukan {image.shape}.")


def _to_grayscale(image_bgr: np.ndarray) -> np.ndarray:
    """Konversi citra BGR ke grayscale 1-channel."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def _compute_padded_bounds(
    img_w: int,
    img_h: int,
    bbox: list[int] | tuple[int, int, int, int],
    pad_ratio: float,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None:
    """Hitung batas crop mentah dan batas crop berpading dalam dimensi gambar."""
    if bbox is None or len(bbox) != 4:
        raise ValueError("bbox harus berisi 4 nilai [x1, y1, x2, y2].")
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    if x2 <= x1 or y2 <= y1 or x2 <= 0 or y2 <= 0 or x1 >= img_w or y1 >= img_h:
        return None
    rx1 = max(0, x1)
    ry1 = max(0, y1)
    rx2 = min(img_w, x2)
    ry2 = min(img_h, y2)
    bw = rx2 - rx1
    bh = ry2 - ry1
    if bw <= 0 or bh <= 0:
        return None

    pad_x = int(round(bw * max(0.0, float(pad_ratio))))
    pad_y = int(round(bh * max(0.0, float(pad_ratio))))
    px1 = max(0, rx1 - pad_x)
    py1 = max(0, ry1 - pad_y)
    px2 = min(img_w, rx2 + pad_x)
    py2 = min(img_h, ry2 + pad_y)
    return (rx1, ry1, rx2, ry2), (px1, py1, px2, py2)


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Urutkan 4 titik sudut menjadi [TL, TR, BR, BL] berbasis sudut di sekitar sentroid."""
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    cx = float(np.mean(arr[:, 0]))
    cy = float(np.mean(arr[:, 1]))
    cw = sorted(
        arr.tolist(),
        key=lambda p: float(np.arctan2(p[1] - cy, p[0] - cx)),
    )

    def _edge_len(i: int) -> float:
        p1, p2 = cw[i], cw[(i + 1) % 4]
        return float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))

    pair0 = _edge_len(0) + _edge_len(2)
    pair1 = _edge_len(1) + _edge_len(3)
    if abs(pair0 - pair1) > 1e-3:
        cand = (0, 2) if pair0 > pair1 else (1, 3)
        tl_idx = min(cand, key=lambda i: (cw[i][1] + cw[(i + 1) % 4][1], cw[i][0]))
    else:
        tl_idx = min(range(4), key=lambda i: (cw[i][1], cw[i][0]))
    ordered = cw[tl_idx:] + cw[:tl_idx]
    return np.array(ordered, dtype=np.float32)


def _compute_corner_angles(rect: np.ndarray) -> list[float]:
    """Hitung sudut interior (derajat) keempat titik sudut [TL, TR, BR, BL]."""
    angles: list[float] = []
    for i in range(4):
        p_prev = rect[(i - 1) % 4]
        p_curr = rect[i]
        p_next = rect[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 <= 1e-6 or n2 <= 1e-6:
            angles.append(0.0)
            continue
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        angles.append(float(np.degrees(np.arccos(cos_a))))
    return angles


def _validate_plate_geometry(
    rect: np.ndarray, crop_w: int, crop_h: int
) -> tuple[int, int] | None:
    """Validasi rasio & ukuran segiempat plat; kembalikan `(max_width, max_height)` atau `None`."""
    tl, tr, br, bl = rect
    w_top = float(np.linalg.norm(tr - tl))
    w_bot = float(np.linalg.norm(br - bl))
    h_left = float(np.linalg.norm(bl - tl))
    h_right = float(np.linalg.norm(br - tr))
    max_width = int(round(max(w_top, w_bot)))
    max_height = int(round(max(h_left, h_right)))
    if max_width < 10 or max_height < 8:
        return None
    if max_width / float(max_height) < 1.1:
        return None
    if max_width < 0.35 * crop_w or max_height < 0.25 * crop_h:
        return None
    return max_width, max_height

# Batas minimum ukuran crop agar melewati fitur skew & crop DTM.
# Gambar di bawah 70x30 px langsung dikembalikan apa adanya untuk menjaga keterbacaan ke tahap SR.
MIN_CROP_WIDTH = 70
MIN_CROP_HEIGHT = 30


def _to_bw_filter(
    crop_bgr: np.ndarray,
    contrast_threshold: int = 50,
    kernel_size: int = 7,
) -> np.ndarray:
    """Filter H&P (Hitam & Putih) berbasis kontras tetangga gelap (>= 50 -> putih)."""
    lum = (
        0.114 * crop_bgr[:, :, 0]
        + 0.587 * crop_bgr[:, :, 1]
        + 0.299 * crop_bgr[:, :, 2]
    ).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    local_dark = cv2.erode(lum, kernel)
    diff = lum.astype(np.int16) - local_dark.astype(np.int16)
    return np.where(diff >= contrast_threshold, 255, 0).astype(np.uint8)


def _to_canny_edge_filter(crop_bgr: np.ndarray) -> np.ndarray:
    """Pipeline tepi: Grayscale -> GaussianBlur -> Canny (tanpa morph close)."""
    h, w = crop_bgr.shape[:2]
    gray = _to_grayscale(crop_bgr)
    blur_k = (3, 3) if min(h, w) < 80 else (5, 5)
    blurred = cv2.GaussianBlur(gray, blur_k, 0)
    return cv2.Canny(blurred, 50, 150)


def _get_minority_and_matrix_size(bw: np.ndarray) -> tuple[int, int]:
    """Tentukan nilai warna minoritas global (0 atau 255) dan ukuran matriks 5% lebar (min 1x1)."""
    h, w = bw.shape[:2]
    white_count = int(np.count_nonzero(bw == 255))
    black_count = bw.size - white_count
    minority_val = 255 if white_count <= black_count else 0
    # Ukuran matriks awal 5% dari lebar gambar (minimal 1x1)
    matrix_size = max(1, min(h, w, int(round(0.05 * w))))
    return minority_val, matrix_size


def _is_corner_stop(
    bw: np.ndarray,
    x: int,
    y: int,
    half: int,
    minority_val: int,
    matrix_size: int | None = None,
    min_white_ratio: float = 0.50,
) -> bool:
    """Kondisi berhenti: ada piksel putih di (x, y) & piksel putih di dalam matriks >= 50%."""
    h, w = bw.shape[:2]
    if x < 0 or x >= w or y < 0 or y >= h:
        return False
    if bw[y, x] != 255:
        return False

    if matrix_size is not None:
        x0 = max(0, x - half)
        y0 = max(0, y - half)
        x1 = min(w, x0 + matrix_size)
        y1 = min(h, y0 + matrix_size)
    else:
        x0, x1 = max(0, x - half), min(w, x + half + 1)
        y0, y1 = max(0, y - half), min(h, y + half + 1)
    patch = bw[y0:y1, x0:x1]
    return int(np.count_nonzero(patch == 255)) >= min_white_ratio * patch.size


def _get_matrix_bounds(
    w: int, h: int, x: int, y: int, matrix_size: int
) -> tuple[int, int, int, int]:
    """Kembalikan batas inklusif `(x0, y0, x1, y1)` matriks pengecekan awal di sekitar `(x, y)`."""
    half = matrix_size // 2
    x0 = max(0, x - half)
    y0 = max(0, y - half)
    x1 = min(w, x0 + matrix_size)
    y1 = min(h, y0 + matrix_size)
    return x0, y0, max(x0, x1 - 1), max(y0, y1 - 1)


def _get_snap_matrix_bounds(
    w: int, h: int, idx: int, x: int, y: int, snap_size: int
) -> tuple[int, int, int, int]:
    """Kembalikan batas inklusif `(x0, y0, x1, y1)` berukuran seragam `snap_size x snap_size`."""
    sz = max(1, min(snap_size, w, h))
    half_y = sz // 2
    y0 = max(0, min(h - sz, y - half_y))
    y1 = min(h - 1, y0 + sz - 1)
    if idx in (1, 2):
        x0 = max(0, min(w - sz, x))
        x1 = min(w - 1, x0 + sz - 1)
    else:
        x1 = min(w - 1, max(sz - 1, x))
        x0 = max(0, x1 - sz + 1)
    return x0, y0, x1, y1


def _pick_edge_white_pixel(
    bw: np.ndarray, idx: int, bounds: tuple[int, int, int, int]
) -> tuple[int, int]:
    """Cari piksel putih yang paling jauh dari pusat gambar di dalam kotak."""
    bx0, by0, bx1, by1 = bounds
    patch = bw[by0 : by1 + 1, bx0 : bx1 + 1]
    ys, xs = np.where(patch == 255)
    if len(ys) == 0:
        ex = bx1 if idx in (1, 2) else bx0
        ey = by0 if idx in (0, 1) else by1
        return ex, ey

    h, w = bw.shape[:2]
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    pts = [(int(bx0 + dx), int(by0 + dy)) for dy, dx in zip(ys, xs)]
    return max(
        pts,
        key=lambda p: (
            (p[0] - cx) ** 2 + (p[1] - cy) ** 2,
            p[0] if idx in (1, 2) else -p[0],
            -p[1] if idx in (0, 1) else p[1],
        ),
    )


def _anchor_matrix_top_corner(
    w: int, h: int, idx: int, x: int, y: int, matrix_size: int
) -> tuple[int, int]:
    """Pindahkan sudut temuan ke ujung atas matriks awal: ujung kanan (kanan) / ujung kiri (kiri)."""
    half = matrix_size // 2
    x0 = max(0, x - half)
    y0 = max(0, y - half)
    x1 = min(w, x0 + matrix_size)
    nx = (x1 - 1) if idx in (1, 2) else x0
    ny = int(np.clip(y0, 0, h - 1))
    return nx, ny


def _snap_edge_sideways(
    bw: np.ndarray,
    idx: int,
    x: int,
    y: int,
    snap_size: int = 5,
    start_box: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, tuple[int, int, int, int]]:
    """Geser x sebesar 1 ordo: cek dengan geser y dulu, jika kosong coba tanpa geser y; jika keduanya kosong pakai kotak sebelumnya."""
    h, w = bw.shape[:2]
    if start_box is not None:
        stop_bounds = start_box
    else:
        stop_bounds = _get_snap_matrix_bounds(w, h, idx, x, y, snap_size)
    bx0, by0, bx1, by1 = stop_bounds
    init_wc = int(np.count_nonzero(bw[by0 : by1 + 1, bx0 : bx1 + 1] == 255))
    if init_wc == 0:
        return x, y, stop_bounds

    sz = max(1, snap_size)
    step_x = sz
    step_y = max(1, sz // 4)
    x_dir = 1 if idx in (1, 2) else -1
    y_dir = -1 if idx in (0, 1) else 1

    def _eval_box(cand_x0: int, cand_y0: int) -> tuple[tuple[int, int, int, int], int] | None:
        vx0 = max(0, cand_x0)
        vy0 = max(0, cand_y0)
        vx1 = min(w - 1, cand_x0 + sz - 1)
        vy1 = min(h - 1, cand_y0 + sz - 1)
        if vx0 > vx1 or vy0 > vy1:
            return None
        bounds = (vx0, vy0, vx1, vy1)
        if bounds == stop_bounds:
            return None
        wc = int(np.count_nonzero(bw[vy0 : vy1 + 1, vx0 : vx1 + 1] == 255))
        return bounds, wc

    cur_x0, cur_y0 = bx0, by0
    while True:
        nx0 = cur_x0 + x_dir * step_x
        chosen: tuple[int, tuple[int, int, int, int]] | None = None
        for ny0 in (cur_y0 + y_dir * step_y, cur_y0):
            cand = _eval_box(nx0, ny0)
            if cand is not None and cand[1] > 0:
                chosen = (ny0, cand[0])
                break
        if chosen is None:
            break
        cur_x0 = nx0
        cur_y0, stop_bounds = chosen

    ex, ey = _pick_edge_white_pixel(bw, idx, stop_bounds)
    return ex, ey, stop_bounds


def _snap_x_to_outer_white(
    bw: np.ndarray,
    idx: int,
    x: int,
    y: int,
    snap_size: int = 5,
    start_box: tuple[int, int, int, int] | None = None,
) -> tuple[int, int]:
    """Geser x sebesar 1 ordo (cek geser y lalu lurus tanpa geser y), berhenti saat keduanya kosong."""
    ex, ey, _ = _snap_edge_sideways(bw, idx, x, y, snap_size=snap_size, start_box=start_box)
    return ex, ey


def _is_opposite_side(idx1: int, idx2: int) -> bool:
    """Cek apakah idx2 tepat berseberangan diagonal dengan idx1 (TL<->BR, TR<->BL)."""
    return idx2 == (idx1 + 2) % 4


def _box_white_count(bw: np.ndarray, x: int, y: int, matrix_size: int) -> int:
    """Hitung jumlah piksel putih (255) di dalam matriks pengecekan di sekitar `(x, y)`."""
    h, w = bw.shape[:2]
    x0, y0, x1, y1 = _get_matrix_bounds(w, h, x, y, matrix_size)
    return int(np.count_nonzero(bw[y0 : y1 + 1, x0 : x1 + 1] == 255))


def _record_corner_max_white_increase(
    bw: np.ndarray,
    idx: int,
    start_pt: np.ndarray,
    center: np.ndarray,
    max_steps: int,
    matrix_size: int,
    max_jumps: int = 3,
) -> dict[str, Any] | None:
    """Geser matriks x senilai ordo dan y senilai setengah ordo hingga 3 kali lompatan (tanpa berhenti) dan pilih putih terbanyak."""
    h, w = bw.shape[:2]
    x_dir = 1 if idx in (0, 3) else -1
    y_dir = 1 if idx in (0, 1) else -1
    x0 = 0 if idx in (0, 3) else max(0, w - matrix_size)
    y0 = 0 if idx in (0, 1) else max(0, h - matrix_size)
    step_y = max(1, matrix_size // 2)

    prev_wc = 0
    best: tuple[int, int, int, tuple[int, int, float, tuple[int, int, int, int]]] | None = None
    jumps: list[dict[str, Any]] = []

    for k in range(max_jumps + 1):
        bx0 = x0 + x_dir * k * matrix_size
        by0 = y0 + y_dir * k * step_y
        if bx0 < 0 or by0 < 0 or bx0 >= w or by0 >= h:
            break
        bx1 = min(w, bx0 + matrix_size)
        by1 = min(h, by0 + matrix_size)
        wc = int(np.count_nonzero(bw[by0:by1, bx0:bx1] == 255))
        cx = (bx0 + bx1 - 1) // 2
        cy = (by0 + by1 - 1) // 2
        box = (bx0, by0, bx1 - 1, by1 - 1)
        t = (k * matrix_size) / float(max(1, min(h, w)))

        if k == 0:
            prev_wc = wc
            jumps.append(
                {
                    "k": k,
                    "box": box,
                    "center": (cx, cy),
                    "white_count": wc,
                    "white_increase": wc,
                    "selected": False,
                }
            )
            if wc > 0:
                best = (wc, wc, 0, (cx, cy, 0.0, box))
            continue

        inc = wc - prev_wc
        prev_wc = wc
        jumps.append(
            {
                "k": k,
                "box": box,
                "center": (cx, cy),
                "white_count": wc,
                "white_increase": inc,
                "selected": False,
            }
        )
        if wc <= 0:
            continue

        cand = (wc, inc, -k, (cx, cy, t, box))
        if best is None or cand > best:
            best = cand

    if best is None:
        return None
    best_wc, best_inc, neg_best_k, (raw_px, raw_py, best_t, best_box) = best
    best_k = -neg_best_k
    for item in jumps:
        if item["k"] == best_k:
            item["selected"] = True
    return {
        "idx": idx,
        "raw_pt": (raw_px, raw_py),
        "box": best_box,
        "t": best_t,
        "white_count": best_wc,
        "white_increase": best_inc,
        "jumps": jumps,
    }


def _validate_quad_candidate(
    corner_map: dict[int, np.ndarray],
    w: int,
    h: int,
    span_y: int,
) -> dict[str, Any] | None:
    """Validasi geometri 4 sudut plat (lebar dan tinggi sisi vertikal)."""
    raw_quad = np.array([corner_map[i] for i in range(4)], dtype=np.float32)
    rect = _order_points(raw_quad)
    dims = _validate_plate_geometry(rect, w, h)
    if dims is None:
        return None

    max_width, max_height = dims
    left_yh = abs(float(rect[3, 1] - rect[0, 1]))
    right_yh = abs(float(rect[2, 1] - rect[1, 1]))
    if max_width < int(0.65 * w) or min(left_yh, right_yh) < max(10, int(round(0.72 * span_y))):
        return None

    angles = _compute_corner_angles(rect)
    return {
        "method": "deformable_dtm",
        "rect": rect,
        "width": max_width,
        "height": max_height,
        "reconstructed_idx": None,
        "corner_angles": angles,
    }


def _search_remaining_corner_xy(
    bw: np.ndarray,
    init_rect: dict[int, np.ndarray],
    idx: int,
    fixed_map: dict[int, np.ndarray],
    anchor_map: dict[int, np.ndarray],
    x_left: int,
    x_right: int,
    span_y: int,
    matrix_size: int,
) -> dict[str, Any] | None:
    """Cari posisi sudut (`C3` atau `C4`) dengan geser x & y berpenambahan putih terbanyak."""
    h, w = bw.shape[:2]
    sx = int(init_rect[idx][0])
    sy = int(init_rect[idx][1])
    x_dir = 1 if idx in (0, 3) else -1
    y_in_dir = 1 if idx in (0, 1) else -1
    max_dx = max(2, min((x_right - x_left) // 2, int(round(0.22 * (x_right - x_left)))))
    max_dy = max(2, min(h // 4, int(round(0.25 * span_y))))
    min_dim = min(w, h)
    fixed_pts = list(fixed_map.values())
    best: tuple[tuple[int, int, int], dict[str, Any]] | None = None

    out_dir = -y_in_dir
    for dx in range(0, max_dx + 1):
        px = sx + x_dir * dx
        if px < 0 or px >= w:
            continue
        for sign_dir in (out_dir, y_in_dir):
            start_k = 0 if sign_dir == out_dir else 1
            prev_wc: int | None = None
            seen_border = False
            for k in range(start_k, max_dy + 1):
                dy = sign_dir * k
                py = sy + dy
                if py < 0 or py >= h:
                    break
                wc = _box_white_count(bw, px, py, matrix_size)
                if sign_dir == y_in_dir and seen_border and (wc <= 2 or (prev_wc is not None and wc < prev_wc)):
                    break
                if wc >= 4:
                    seen_border = True
                inc_y = 0 if prev_wc is None else (wc - prev_wc)
                prev_wc = wc
                inc_x = (wc - _box_white_count(bw, px - x_dir, py, matrix_size)) if dx > 0 else 0
                inc = max(inc_x, inc_y)
                if (dx > 0 or dy != 0) and inc <= 0:
                    continue

                pt = np.array([px, py], dtype=np.float32)
                if any(float(np.linalg.norm(pt - fp)) < 0.30 * min_dim for fp in fixed_pts):
                    continue

                geom = _validate_quad_candidate({**fixed_map, **anchor_map, idx: pt}, w, h, span_y)
                if geom is None:
                    continue

                score = (inc, wc, -(dx + abs(dy)))
                if best is None or score > best[0]:
                    best = (
                        score,
                        {
                            "score": score,
                            "idx": idx,
                            "pt": pt,
                            "dx": dx,
                            "dy": dy,
                            "sx": sx,
                            "sy": sy,
                            "px": px,
                            "py": py,
                            "white_count": wc,
                            "white_increase": inc,
                            "geom": geom,
                        },
                    )

    return best[1] if best is not None else None


def _search_fourth_corner_routes(
    bw: np.ndarray,
    init_rect: dict[int, np.ndarray],
    idx4: int,
    fixed_123: dict[int, np.ndarray],
    x_left: int,
    x_right: int,
    span_y: int,
    matrix_size: int,
) -> dict[str, Any] | None:
    """Cari titik ke-4 seperti geser ke samping (2 arah kiri/kanan), memilih 3 rute (atas/lurus/bawah) dalam batas setengah ordo."""
    h, w = bw.shape[:2]
    sx = int(round(init_rect[idx4][0]))
    sy = int(round(init_rect[idx4][1]))
    x_dir_in = 1 if idx4 in (0, 3) else -1
    max_dx = max(2, min((x_right - x_left) // 2, int(round(0.22 * (x_right - x_left)))))
    half = max(1, matrix_size // 2)
    min_dim = min(w, h)
    fixed_pts = list(fixed_123.values())

    def _trace_direction(x_dir: int) -> tuple[tuple[int, int, int, int], dict[str, Any]] | None:
        cur_y = sy
        prev_wc: int | None = None
        best_peak: tuple[tuple[int, int, int], dict[str, Any]] | None = None
        last_before_drop: dict[str, Any] | None = None
        dropped = False
        max_wc = 0
        route_pts: list[tuple[int, int]] = []

        for dx in range(0, max_dx + 1):
            px = sx + x_dir * dx
            if px < 0 or px >= w:
                break

            if dx == 0:
                wc = _box_white_count(bw, px, cur_y, matrix_size)
                prev_wc = wc
                inc = 0
            else:
                route_opts: list[tuple[int, int, int]] = []
                for r_dir in (-1, 0, 1):
                    ny = cur_y + r_dir
                    if 0 <= ny < h and abs(ny - sy) <= half:
                        wc_r = _box_white_count(bw, px, ny, matrix_size)
                        r_prio = 2 if r_dir == -1 else (1 if r_dir == 0 else 0)
                        route_opts.append((wc_r, r_prio, ny))
                route_opts.sort(reverse=True)
                wc, _, ny = route_opts[0]
                if prev_wc is not None and prev_wc > 0 and (prev_wc - wc) >= 0.40 * prev_wc:
                    dropped = True
                    break
                cur_y = ny
                inc = wc - (prev_wc if prev_wc is not None else 0)
                prev_wc = wc

            max_wc = max(max_wc, wc)
            route_pts.append((px, cur_y))
            pt4 = np.array([px, cur_y], dtype=np.float32)
            if any(float(np.linalg.norm(pt4 - fp)) < 0.30 * min_dim for fp in fixed_pts):
                continue
            geom = _validate_quad_candidate({**fixed_123, idx4: pt4}, w, h, span_y)
            if geom is None:
                continue

            dy = cur_y - sy
            score = (inc, wc, -(dx + abs(dy)))
            payload = {
                "score": score,
                "idx": idx4,
                "pt": pt4,
                "dx": dx,
                "dy": dy,
                "sx": sx,
                "sy": sy,
                "px": px,
                "py": cur_y,
                "route_pts": list(route_pts),
                "white_count": wc,
                "white_increase": inc,
                "geom": geom,
            }
            last_before_drop = payload
            if best_peak is None or score > best_peak[0]:
                best_peak = (score, payload)

        chosen = last_before_drop if (dropped and last_before_drop is not None) else (best_peak[1] if best_peak else None)
        if chosen is None:
            return None
        dir_rank = (1 if (dropped and chosen["dx"] > 0) else 0, max_wc, chosen["white_count"], chosen["dx"])
        return dir_rank, chosen

    dir_candidates = []
    for x_dir in (x_dir_in, -x_dir_in):
        traced = _trace_direction(x_dir)
        if traced is not None:
            dir_candidates.append(traced)

    if not dir_candidates:
        return None
    dir_candidates.sort(key=lambda item: item[0], reverse=True)
    return dir_candidates[0][1]


def _search_corner_sideways_outer(
    bw: np.ndarray,
    init_rect: dict[int, np.ndarray],
    idx: int,
    fixed_map: dict[int, np.ndarray],
    anchor_map: dict[int, np.ndarray],
    x_left: int,
    x_right: int,
    span_y: int,
    matrix_size: int,
) -> dict[str, Any] | None:
    """Geser sudut ke putih terluar memakai logika geser samping (`_snap_edge_sideways`)."""
    h, w = bw.shape[:2]
    sx = int(round(init_rect[idx][0]))
    sy = int(round(init_rect[idx][1]))
    b0 = _get_matrix_bounds(w, h, sx, sy, matrix_size)
    bx0, by0, bx1, by1 = b0
    wc0 = int(np.count_nonzero(bw[by0 : by1 + 1, bx0 : bx1 + 1] == 255))

    min_dim = min(w, h)
    fixed_pts = list(fixed_map.values())
    seed_x, seed_y, seed_box = sx, sy, b0

    # Jika kotak awal di sudut init_rect masih kosong gelap (plat miring/skew),
    # cari sentuhan putih pertama ke dalam secara bertahap sebelum geser ke putih terluar.
    if wc0 == 0:
        x_in = 1 if idx in (0, 3) else -1
        y_in = 1 if idx in (0, 1) else -1
        max_dx = max(2, min((x_right - x_left) // 2, int(round(0.25 * (x_right - x_left)))))
        max_dy = max(2, min(h // 3, int(round(0.35 * span_y))))
        found_seed = False
        for dist in range(1, max_dx + max_dy + 1):
            for dy in range(0, min(dist, max_dy) + 1):
                dx = dist - dy
                if dx > max_dx:
                    continue
                px = sx + x_in * dx
                py = sy + y_in * dy
                if px < 0 or px >= w or py < 0 or py >= h:
                    continue
                bb = _get_matrix_bounds(w, h, px, py, matrix_size)
                rx0, ry0, rx1, ry1 = bb
                if np.any(bw[ry0 : ry1 + 1, rx0 : rx1 + 1] == 255):
                    cand_pt = np.array([px, py], dtype=np.float32)
                    if any(float(np.linalg.norm(cand_pt - fp)) < 0.30 * min_dim for fp in fixed_pts):
                        continue
                    seed_x, seed_y, seed_box = px, py, bb
                    found_seed = True
                    break
            if found_seed:
                break
        if not found_seed:
            return None

    ex, ey, snap_bounds = _snap_edge_sideways(
        bw, idx, seed_x, seed_y, snap_size=matrix_size, start_box=seed_box
    )
    pt = np.array([ex, ey], dtype=np.float32)
    if any(float(np.linalg.norm(pt - fp)) < 0.30 * min_dim for fp in fixed_pts):
        return None
    geom = _validate_quad_candidate({**fixed_map, **anchor_map, idx: pt}, w, h, span_y)
    if geom is None:
        return None

    sbx0, sby0, sbx1, sby1 = snap_bounds
    wc_final = int(np.count_nonzero(bw[sby0 : sby1 + 1, sbx0 : sbx1 + 1] == 255))
    return {
        "score": (wc_final, -(abs(ex - sx) + abs(ey - sy))),
        "idx": idx,
        "pt": pt,
        "dx": abs(ex - sx),
        "dy": ey - sy,
        "sx": sx,
        "sy": sy,
        "px": ex,
        "py": ey,
        "stop_box": snap_bounds,
        "snap_box": snap_bounds,
        "white_count": wc_final,
        "white_increase": max(0, wc_final - wc0),
        "geom": geom,
    }


def _search_third_and_fourth_corners_xy(
    bw: np.ndarray,
    init_rect: dict[int, np.ndarray],
    idx1: int,
    idx2: int,
    pt1: np.ndarray,
    pt2: np.ndarray,
    matrix_size: int,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Cari sudut ke-3 lalu sudut ke-4 dengan logika geser samping ke putih terluar."""
    x_left = int(round(init_rect[0][0]))
    x_right = int(round(init_rect[1][0]))
    span_y = max(1, int(round(init_rect[3][1] - init_rect[0][1])))

    remaining = [i for i in range(4) if i not in (idx1, idx2)]
    remaining.sort(
        key=lambda i: min(
            float(np.linalg.norm(init_rect[i] - pt1)),
            float(np.linalg.norm(init_rect[i] - pt2)),
        ),
        reverse=True,
    )

    fixed_12 = {idx1: pt1, idx2: pt2}
    for i3 in remaining:
        i4 = [i for i in remaining if i != i3][0]
        p3 = _search_corner_sideways_outer(
            bw,
            init_rect,
            i3,
            fixed_12,
            {i4: init_rect[i4]},
            x_left,
            x_right,
            span_y,
            matrix_size,
        )
        if p3 is None:
            continue
        p4 = _search_corner_sideways_outer(
            bw,
            init_rect,
            i4,
            {idx1: pt1, idx2: pt2, i3: p3["pt"]},
            {},
            x_left,
            x_right,
            span_y,
            matrix_size,
        )
        if p4 is not None:
            return p3, p4

    return None


def _run_dtm_with_matrix_size(
    bw: np.ndarray,
    h: int,
    w: int,
    minority_val: int,
    matrix_size: int,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Jalankan outside-in shrinking dengan perekaman penambahan putih terbanyak per pergeseran."""
    starts = np.array(
        [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
        dtype=np.float32,
    )
    center = np.array([(w - 1) / 2.0, (h - 1) / 2.0], dtype=np.float32)
    max_steps = max(16, max(h, w))

    # Tahap 1: Rekam semua lompatan sudut dan ambil yang jumlah putihnya terbanyak
    recorded: dict[int, dict[str, Any]] = {}
    matrix_boxes: dict[str, dict[str, Any]] = {}
    snap_sz = matrix_size

    for idx in range(4):
        rec = _record_corner_max_white_increase(bw, idx, starts[idx], center, max_steps, matrix_size)
        if rec is None:
            continue
        raw_px, raw_py = rec["raw_pt"]
        bx0, by0, bx1, by1 = rec.get("box") or _get_matrix_bounds(w, h, raw_px, raw_py, matrix_size)
        px = bx1 if idx in (1, 2) else bx0
        py = by0
        px, py, snap_bounds = _snap_edge_sideways(
            bw, idx, px, py, snap_size=snap_sz, start_box=(bx0, by0, bx1, by1)
        )
        rec["pt"] = np.array([px, py], dtype=np.float32)
        rec["box_info"] = {
            "raw_pt": (raw_px, raw_py),
            "white_count": rec["white_count"],
            "white_increase": rec["white_increase"],
            "stop_box": (bx0, by0, bx1, by1),
            "snap_box": snap_bounds,
        }
        recorded[idx] = rec

    c1: tuple[int, np.ndarray, float] | None = None
    c2: tuple[int, np.ndarray, float] | None = None
    valid_pairs = [
        (recorded[i]["white_count"], recorded[i]["white_increase"], -i, i)
        for i in recorded
        if (i + 2) % 4 in recorded
    ]
    if valid_pairs:
        valid_pairs.sort(reverse=True)
        idx1 = valid_pairs[0][3]
        idx2 = (idx1 + 2) % 4
        rec1, rec2 = recorded[idx1], recorded[idx2]
        c1 = (idx1, rec1["pt"], rec1["t"])
        c2 = (idx2, rec2["pt"], rec2["t"])
        matrix_boxes["c1"] = rec1["box_info"]
        matrix_boxes["c2"] = rec2["box_info"]

    meta: dict[str, Any] = {
        "bw_filter": bw,
        "minority_val": minority_val,
        "matrix_size": matrix_size,
        "matrix_boxes": matrix_boxes,
        "corner_jumps": {idx: rec["jumps"] for idx, rec in recorded.items() if "jumps" in rec},
        "init_rect": None,
        "c1": c1,
        "c2": c2,
        "c3": None,
        "c4": None,
    }

    if c1 is None or c2 is None:
        return None, meta

    idx1, pt1, t1 = c1
    idx2, pt2, t2 = c2

    # Kotak awal pencarian sudut ke-3 dan ke-4 (sumbu x dan y dapat bergeser / tidak fixed)
    x_left = int(round(min(pt1[0], pt2[0])))
    x_right = int(round(max(pt1[0], pt2[0])))
    y_top = int(round(min(pt1[1], pt2[1])))
    y_bot = int(round(max(pt1[1], pt2[1])))
    init_rect: dict[int, np.ndarray] = {
        0: np.array([x_left, y_top], dtype=np.float32),
        1: np.array([x_right, y_top], dtype=np.float32),
        2: np.array([x_right, y_bot], dtype=np.float32),
        3: np.array([x_left, y_bot], dtype=np.float32),
    }
    meta["init_rect"] = init_rect
    meta["c3_shift"] = None
    meta["c4_shift"] = None

    # Tahap 2 & 3: Cari sudut ke-3 (geser x & y) lalu sudut ke-4 (geser samping dengan 3 rute atas/lurus/bawah).
    found_pair = _search_third_and_fourth_corners_xy(bw, init_rect, idx1, idx2, pt1, pt2, matrix_size)
    if found_pair is not None:
        p3, p4 = found_pair
        meta["c3"] = (p3["idx"], p3["pt"], p3["dx"])
        meta["c3_shift"] = (p3["dx"], p3["dy"])
        meta["c4"] = (p4["idx"], p4["pt"])
        meta["c4_shift"] = (p4["dx"], p4["dy"])
        for key, item in (("c3", p3), ("c4", p4)):
            sx, sy = item.get("sx", item["px"]), item.get("sy", item["py"])
            box_entry: dict[str, Any] = {
                "start_pt": (sx, sy),
                "raw_pt": (item["px"], item["py"]),
                "white_count": item["white_count"],
                "white_increase": item["white_increase"],
                "init_box": _get_matrix_bounds(w, h, sx, sy, matrix_size),
                "stop_box": item.get("stop_box") or _get_matrix_bounds(w, h, item["px"], item["py"], matrix_size),
            }
            if "snap_box" in item:
                box_entry["snap_box"] = item["snap_box"]
            if "route_pts" in item:
                box_entry["route_pts"] = item["route_pts"]
            meta["matrix_boxes"][key] = box_entry
        return p4["geom"], meta

    return None, meta


def _deformable_template_match(
    crop_bgr: np.ndarray,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Jalankan DTM dengan ukuran matriks tetap 5% lebar & pemilihan penambahan putih terbanyak."""
    h, w = crop_bgr.shape[:2]
    bw = _to_canny_edge_filter(crop_bgr)
    minority_val, matrix_size = _get_minority_and_matrix_size(bw)

    geom, meta = _run_dtm_with_matrix_size(bw, h, w, minority_val, matrix_size)
    for info in meta["matrix_boxes"].values():
        rx, ry = info["raw_pt"]
        info.setdefault("init_box", _get_matrix_bounds(w, h, rx, ry, matrix_size))

    meta["initial_matrix_size"] = matrix_size
    meta["tried_matrix_sizes"] = [matrix_size]
    meta["matrix_reduced"] = False
    return geom, meta


def _warp_and_crop_dtm(crop_bgr: np.ndarray, geom: dict[str, Any]) -> np.ndarray:
    """Lakukan warp perspektif (4 sudut temuan) atau affine bila 1 sudut direkonstruksi."""
    rect = geom["rect"]
    max_width = geom["width"]
    max_height = geom["height"]
    rec_idx = geom.get("reconstructed_idx")
    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )
    if rec_idx is None:
        matrix = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(
            crop_bgr,
            matrix,
            (max_width, max_height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
    else:
        keep_idx = [i for i in range(4) if i != rec_idx]
        matrix = cv2.getAffineTransform(rect[keep_idx], dst[keep_idx])
        warped = cv2.warpAffine(
            crop_bgr,
            matrix,
            (max_width, max_height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return np.ascontiguousarray(warped, dtype=np.uint8)


def _draw_dtm_progress(crop_bgr: np.ndarray, meta: dict[str, Any], geom: dict[str, Any] | None) -> np.ndarray:
    """Visualisasikan keempat sudut sesuai urutan ditemukan (1..4) dan poligon akhir."""
    vis = crop_bgr.copy()
    if geom is not None:
        pts_int = np.round(geom["rect"]).astype(np.int32)
        cv2.polylines(vis, [pts_int], isClosed=True, color=(255, 220, 0), thickness=2)

    h, w = vis.shape[:2]
    corner_names = {0: "TL", 1: "TR", 2: "BR", 3: "BL"}
    order_specs = [
        ("1", "c1", (0, 255, 255)),   # Kuning
        ("2", "c2", (255, 0, 255)),   # Magenta
        ("3", "c3", (0, 255, 0)),     # Hijau
        ("4", "c4", (0, 140, 255)),   # Oranye
    ]
    for order_num, key, col in order_specs:
        item = meta.get(key)
        if item is None:
            continue
        c_idx = int(item[0])
        pt = np.round(item[1]).astype(int)
        cx = int(np.clip(pt[0], 4, max(4, w - 5)))
        cy = int(np.clip(pt[1], 4, max(4, h - 5)))
        label = f"{order_num}:{corner_names.get(c_idx, '')}"
        cv2.circle(vis, (cx, cy), 4, col, -1)
        tx = int(np.clip(cx - 12, 2, max(2, w - 34)))
        ty = cy + 12 if cy < 16 else cy - 6
        ty = int(np.clip(ty, 11, max(11, h - 3)))
        cv2.putText(
            vis,
            label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            col,
            1,
        )
    return vis


def _is_too_small_for_crop(
    crop_bgr: np.ndarray,
    min_width: int = MIN_CROP_WIDTH,
    min_height: int = MIN_CROP_HEIGHT,
) -> bool:
    """Cek apakah ukuran crop terlalu kecil sehingga fitur skew+crop DTM harus dilewati."""
    h, w = crop_bgr.shape[:2]
    return w < min_width or h < min_height


def deskew_plate_v2(
    crop_bgr: np.ndarray,
    min_width: int = MIN_CROP_WIDTH,
    min_height: int = MIN_CROP_HEIGHT,
) -> np.ndarray:
    """Meluruskan citra plat menggunakan Deformable Template Matching (outside-in shrinking)."""
    if crop_bgr is None or crop_bgr.size == 0:
        return np.empty((0, 0, 3), dtype=np.uint8)
    _validate_bgr_image(crop_bgr, "crop_bgr")

    if _is_too_small_for_crop(crop_bgr, min_width=min_width, min_height=min_height):
        return np.ascontiguousarray(crop_bgr)

    geom, _ = _deformable_template_match(crop_bgr)
    if geom is None:
        return np.ascontiguousarray(crop_bgr)
    return _warp_and_crop_dtm(crop_bgr, geom)


def crop_and_warp_plate_v2(
    frame_bgr: np.ndarray,
    bbox: list[int] | tuple[int, int, int, int],
    pad_ratio: float = 0.05,
    enable_warp: bool = True,
    min_width: int = MIN_CROP_WIDTH,
    min_height: int = MIN_CROP_HEIGHT,
) -> np.ndarray:
    """Crop plat dengan padding lalu luruskan memakai Deformable Template Matching."""
    if frame_bgr is None or frame_bgr.size == 0:
        return np.empty((0, 0, 3), dtype=np.uint8)
    _validate_bgr_image(frame_bgr, "frame_bgr")

    img_h, img_w = frame_bgr.shape[:2]
    bounds = _compute_padded_bounds(img_w, img_h, bbox, pad_ratio)
    if bounds is None:
        return np.empty((0, 0, 3), dtype=np.uint8)

    _, (x1_pad, y1_pad, x2_pad, y2_pad) = bounds
    cropped = np.ascontiguousarray(frame_bgr[y1_pad:y2_pad, x1_pad:x2_pad])
    if enable_warp:
        return deskew_plate_v2(cropped, min_width=min_width, min_height=min_height)
    return cropped


def inspect_crop_and_warp_steps_v2(
    frame_bgr: np.ndarray,
    bbox: list[int] | tuple[int, int, int, int],
    pad_ratio: float = 0.05,
    enable_warp: bool = True,
    min_width: int = MIN_CROP_WIDTH,
    min_height: int = MIN_CROP_HEIGHT,
) -> dict[str, Any]:
    """Jalankan DTM crop+warp sekaligus mengembalikan tahap perantara untuk visualisasi."""
    empty = np.empty((0, 0, 3), dtype=np.uint8)
    if frame_bgr is None or frame_bgr.size == 0:
        return {"raw_crop": empty, "warped": empty, "method": "raw_fallback"}
    _validate_bgr_image(frame_bgr, "frame_bgr")

    img_h, img_w = frame_bgr.shape[:2]
    bounds = _compute_padded_bounds(img_w, img_h, bbox, pad_ratio)
    if bounds is None:
        return {"raw_crop": empty, "warped": empty, "method": "raw_fallback"}

    raw_box, pad_box = bounds
    x1_pad, y1_pad, x2_pad, y2_pad = pad_box
    cropped = np.ascontiguousarray(frame_bgr[y1_pad:y2_pad, x1_pad:x2_pad])

    too_small = _is_too_small_for_crop(cropped, min_width=min_width, min_height=min_height)
    if not enable_warp or too_small:
        return {
            "bbox": raw_box,
            "padded_bbox": pad_box,
            "raw_crop": cropped,
            "template_overlay": cropped.copy(),
            "method": "too_small_skip" if too_small else "raw_fallback",
            "skipped_small": too_small,
            "warped": cropped,
        }

    geom, meta = _deformable_template_match(cropped)
    warped = _warp_and_crop_dtm(cropped, geom) if geom is not None else cropped.copy()

    return {
        "bbox": raw_box,
        "padded_bbox": pad_box,
        "raw_crop": cropped,
        "bw_filter": meta["bw_filter"],
        "minority_val": meta["minority_val"],
        "matrix_size": meta["matrix_size"],
        "initial_matrix_size": meta["initial_matrix_size"],
        "tried_matrix_sizes": meta["tried_matrix_sizes"],
        "matrix_reduced": meta["matrix_reduced"],
        "matrix_boxes": meta["matrix_boxes"],
        "corner_jumps": meta.get("corner_jumps"),
        "init_rect": meta["init_rect"],
        "c1": meta["c1"],
        "c2": meta["c2"],
        "c3": meta["c3"],
        "c3_shift": meta.get("c3_shift"),
        "c4": meta["c4"],
        "c4_shift": meta.get("c4_shift"),
        "template_overlay": _draw_dtm_progress(cropped, meta, geom),
        "method": geom["method"] if geom is not None else "raw_fallback",
        "corner_angles": geom["corner_angles"] if geom is not None else None,
        "reconstructed_idx": geom["reconstructed_idx"] if geom is not None else None,
        "warped": warped,
    }


# Alias agar kompatibel drop-in dengan perspective_warp.py
deskew_plate = deskew_plate_v2
crop_and_warp_plate = crop_and_warp_plate_v2


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(
            "Pemakaian: python src/detector/perspective_warp.py <gambar> <output> [x1 y1 x2 y2]"
        )
    img = cv2.imread(sys.argv[1])
    if img is None:
        sys.exit(f"Gagal membaca gambar: {sys.argv[1]}")

    if len(sys.argv) == 7:
        box = [int(v) for v in sys.argv[3:7]]
        out = crop_and_warp_plate_v2(img, box)
    else:
        out = deskew_plate_v2(img)

    if out.size == 0:
        sys.exit("Hasil crop/warp kosong (periksa koordinat bbox).")
    cv2.imwrite(sys.argv[2], out)
    print(f"{img.shape} -> {out.shape}")
