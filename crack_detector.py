"""
=============================================================
  CRACK DETECTOR - Wall Crack Analysis Tool
  Pipeline: Enhancement → Edge Detection → Segmentation → Cleaning
=============================================================
Cara pakai:
    python crack_detector.py <path_gambar>
    python crack_detector.py tembok.jpg

Output:
    - Gambar teranotasi (crack_result_<nama>.jpg)
    - Statistik retak di terminal
"""

import cv2
import numpy as np
import sys
import os
from datetime import datetime
import time


# ─────────────────────────────────────────────
#  STEP 0: LOAD GAMBAR
# ─────────────────────────────────────────────
def load_image(path):
    img = cv2.imread(path)
    if img is None:
        print(f"[ERROR] Gambar tidak ditemukan: {path}")
        sys.exit(1)
    print(f"[INFO] Gambar dimuat: {img.shape[1]}x{img.shape[0]} px")
    return img


# ─────────────────────────────────────────────
#  STEP 1: ENHANCEMENT — Histogram Equalization
# ─────────────────────────────────────────────
# Tujuan: Meratakan distribusi intensitas piksel agar
# detail retak yang gelap/samar menjadi lebih kontras
# dan mudah dideteksi di langkah berikutnya.
#
# Cara kerja:
#   - Konversi BGR → Grayscale (1 channel)
#   - Hitung histogram piksel (0–255)
#   - Buat pemetaan ulang intensitas agar histogram
#     terdistribusi merata (CDF → remapping)
#   - Hasilnya: area gelap jadi lebih terang,
#     perbedaan antara retak dan permukaan jadi tajam
# ─────────────────────────────────────────────
# def enhance(img):
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     enhanced = cv2.equalizeHist(gray)
#     print("[STEP 1] Enhancement (Histogram Equalization): selesai")
#     return enhanced
# ─────────────────────────────────────────────
#  STEP 1: ENHANCEMENT — CLAHE
# ─────────────────────────────────────────────
def enhance(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Inisialisasi CLAHE
    # clipLimit: Batas maksimum kontras (mencegah noise berlebih)
    # tileGridSize: Ukuran blok (membagi gambar jadi kotak 8x8 px)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    print("[STEP 1] Enhancement (CLAHE): selesai")
    return enhanced

# ─────────────────────────────────────────────
#  STEP 2: EDGE DETECTION — Morphological Gradient
# ─────────────────────────────────────────────
# Tujuan: Menemukan tepi/batas area retak dengan
# mendeteksi perubahan intensitas yang tajam.
#
# Cara kerja:
#   - Buat kernel (structuring element) berbentuk persegi 3x3
#   - Morphological Gradient = Dilation - Erosion
#       * Dilation: tiap piksel diganti nilai MAKSIMUM
#         dari tetangganya → objek "membesar"
#       * Erosion:  tiap piksel diganti nilai MINIMUM
#         dari tetangganya → objek "mengecil"
#       * Selisihnya = tepi objek saja yang tersisa
#   - Hasilnya: garis-garis tepi retak terlihat jelas
#     sebagai piksel terang di atas latar gelap
# ─────────────────────────────────────────────
def detect_edges(enhanced):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(enhanced, kernel)
    eroded  = cv2.erode(enhanced, kernel)
    gradient = cv2.subtract(dilated, eroded)
    print("[STEP 2] Edge Detection (Morphological Gradient): selesai")
    return gradient


# ─────────────────────────────────────────────
#  STEP 3: SEGMENTATION — Adaptive Thresholding
# ─────────────────────────────────────────────
# Tujuan: Mengubah gambar gradient (grayscale) menjadi
# gambar biner (hitam-putih) — piksel retak = putih,
# bukan retak = hitam.
#
# Mengapa Adaptive, bukan threshold biasa?
#   - Global threshold pakai 1 nilai untuk seluruh gambar.
#     Masalah: pencahayaan tembok tidak merata (pojok gelap,
#     tengah terang) → hasilnya buruk.
#   - Adaptive threshold membagi gambar menjadi blok-blok
#     kecil, lalu hitung threshold LOKAL tiap blok.
#
# Parameter penting:
#   blockSize=11 → ukuran blok lokal (11x11 piksel)
#   C=2          → konstanta pengurang dari rata-rata lokal
#                  (makin besar = makin sedikit yang terdeteksi)
# ─────────────────────────────────────────────
# def segment(gradient):
#     binary = cv2.adaptiveThreshold(
#         gradient,
#         maxValue=255,
#         adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
#         thresholdType=cv2.THRESH_BINARY,
#         blockSize=11,
#         C=2
#     )
#     print("[STEP 3] Segmentation (Adaptive Thresholding): selesai")
#     return binary
# ─────────────────────────────────────────────
#  STEP 3: SEGMENTATION — Otsu Thresholding
# ─────────────────────────────────────────────
def segment(gradient):
    # Menggunakan Otsu's Thresholding karena background dari gradient sudah hitam
    # Otsu akan otomatis mencari nilai threshold optimal (mengabaikan nilai 0 parameter kedua)
    _, binary = cv2.threshold(
        gradient, 
        0, 
        255, 
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    print("[STEP 3] Segmentation (Otsu Thresholding): selesai")
    return binary


# ─────────────────────────────────────────────
#  STEP 4: CLEANING — Morphological Closing
# ─────────────────────────────────────────────
# Tujuan: Membersihkan hasil segmentasi dari:
#   - Noise kecil (titik-titik putih acak)
#   - Celah/gap di sepanjang garis retak
#     agar retak tampak sebagai garis utuh/kontinu
#
# Cara kerja Closing = Dilation → lalu → Erosion:
#   1. Dilation: menutup gap kecil di garis retak,
#      menyambung bagian yang terputus
#   2. Erosion:  mengembalikan ukuran asli objek,
#      tapi gap yang sudah tertutup tetap tertutup
#
# Kernel 5x5 lebih besar dari step 2 (3x3) karena
# kita ingin menutup celah yang lebih lebar.
# ─────────────────────────────────────────────

# def clean(binary):
#     kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
#     closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
#     print("[STEP 4] Cleaning (Morphological Closing): selesai")
#     return closed
def clean(binary):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    # --- PERBAIKAN: HAPUS ARTIFAK BORDER ---
    # Hitamkan pinggiran gambar (misal 10 piksel dari tiap sisi)
    # Sesuaikan nilai border_size jika dirasa kurang/lebih
    border_size = 10
    
    # Atas
    closed[0:border_size, :] = 0
    # Bawah
    closed[-border_size:, :] = 0
    # Kiri
    closed[:, 0:border_size] = 0
    # Kanan
    closed[:, -border_size:] = 0
    
    print("[STEP 4] Cleaning (Morphological Closing & Border Removal): selesai")
    return closed


# ─────────────────────────────────────────────
#  ANALISIS & STATISTIK
# ─────────────────────────────────────────────
def analyze(cleaned, original):
    contours, _ = cv2.findContours(
        cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Filter noise: hanya kontur dengan area > 50 px
    MIN_AREA = 50
    cracks = [c for c in contours if cv2.contourArea(c) > MIN_AREA]

    result = original.copy()
    stats = []

    for i, c in enumerate(cracks):
        area    = cv2.contourArea(c)
        peri    = cv2.arcLength(c, False)
        x, y, w, h = cv2.boundingRect(c)

        # Estimasi panjang & lebar dari bounding box
        length  = max(w, h)
        width   = min(w, h)

        # Orientasi retak
        if w > h * 2:
            orientation = "Horizontal"
        elif h > w * 2:
            orientation = "Vertikal"
        else:
            orientation = "Diagonal"

        stats.append({
            "id": i + 1,
            "area_px": int(area),
            "length_px": length,
            "width_px": width,
            "orientation": orientation,
            "bbox": (x, y, w, h)
        })

        # Gambar kontur + bounding box + label
        cv2.drawContours(result, [c], -1, (0, 0, 255), 2)
        cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 255), 1)
        cv2.putText(result, f"#{i+1}", (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Severity
    total_area   = sum(s["area_px"] for s in stats)
    img_area     = original.shape[0] * original.shape[1]
    crack_ratio  = (total_area / img_area) * 100

    if crack_ratio < 0.5:
        severity = "LOW"
        sev_color = "\033[92m"   # hijau
    elif crack_ratio < 2.0:
        severity = "MEDIUM"
        sev_color = "\033[93m"   # kuning
    else:
        severity = "HIGH"
        sev_color = "\033[91m"   # merah

    return result, stats, crack_ratio, severity, sev_color


# ─────────────────────────────────────────────
#  PRINT HASIL
# ─────────────────────────────────────────────
def print_report(stats, crack_ratio, severity, sev_color, input_path, output_path):
    RESET = "\033[0m"
    BOLD  = "\033[1m"
    CYAN  = "\033[96m"

    print()
    print(f"{BOLD}{'='*52}{RESET}")
    print(f"{BOLD}       HASIL ANALISIS RETAK TEMBOK{RESET}")
    print(f"{'='*52}")
    print(f"  File input  : {os.path.basename(input_path)}")
    print(f"  Waktu       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'─'*52}")
    print(f"  Jumlah retak terdeteksi : {BOLD}{len(stats)}{RESET}")
    print(f"  Total area retak        : {crack_ratio:.2f}% dari gambar")
    print(f"  Tingkat keparahan       : {sev_color}{BOLD}{severity}{RESET}")
    print(f"{'─'*52}")

    if stats:
        print(f"  {CYAN}Detail per retak:{RESET}")
        print(f"  {'ID':<4} {'Panjang':>9} {'Lebar':>7} {'Area':>8}  {'Orientasi'}")
        print(f"  {'─'*4} {'─'*9} {'─'*7} {'─'*8}  {'─'*10}")
        for s in stats:
            print(
                f"  #{s['id']:<3} {s['length_px']:>7} px  {s['width_px']:>5} px"
                f"  {s['area_px']:>6} px²  {s['orientation']}"
            )

    print(f"{'─'*52}")
    print(f"  Output disimpan : {output_path}")
    print(f"{'='*52}")
    print()
    print("  CATATAN: Nilai dalam piksel (px).")
    print("  Konversi ke mm membutuhkan kalibrasi skala")
    print("  (contoh: foto dari jarak 1 m → 1 px ≈ 0.5 mm)")
    print()


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    if len(sys.argv) < 2:
        print("Cara pakai: python crack_detector.py <path_gambar>")
        print("Contoh    : python crack_detector.py tembok.jpg")
        sys.exit(1)

    input_path = sys.argv[1]

    # Pipeline
    original  = load_image(input_path)
    enhanced  = enhance(original)          # Step 1
    edges     = detect_edges(enhanced)     # Step 2
    binary    = segment(edges)             # Step 3
    cleaned   = clean(binary)             # Step 4

    # Analisis
    result_img, stats, crack_ratio, severity, sev_color = analyze(cleaned, original)

    # Simpan output
    base = os.path.splitext(os.path.basename(input_path))[0]
    output_path = f"img/result/crack_result_{base}_{time.time()}.jpg"
    cv2.imwrite(output_path, result_img)

    # Laporan
    print_report(stats, crack_ratio, severity, sev_color, input_path, output_path)


if __name__ == "__main__":
    main()
