## 🚀 Panduan Instalasi & Penggunaan

Ikuti langkah-langkah berikut untuk menjalankan program di komputer lokal kamu:

**1. Clone Repositori**
Buka terminal dan *clone* repositori ini, lalu masuk ke foldernya:
```bash
git clone https://github.com/Sanrizk/wall-crack-detection.git
cd wall-crack-detection
```

**2. Siapkan Virtual Environment (Direkomendasikan)**
Sangat disarankan menggunakan virtual environment agar library tidak bentrok dengan proyek Python lain:
```bash
python -m venv venv

# Cara aktivasi di Windows:
venv\Scripts\activate
# Cara aktivasi di Linux/Mac:
source venv/bin/activate
```

**3. Install Dependencies**
Program ini membutuhkan `opencv-python` dan `numpy`. Jalankan perintah berikut untuk menginstalnya:
```bash
pip install opencv-python numpy
```

**4. Siapkan Folder Direktori**
Secara default, program akan menyimpan gambar hasil analisis ke dalam folder `img/result/`. Pastikan foldernya sudah ada, atau buat secara manual melalui terminal:
```bash
mkdir -p img/result
```

**5. Jalankan Program**
Jalankan script dengan menyertakan path (lokasi) gambar tembok yang ingin dianalisis sebagai argumen:
```bash
# Format dasar
python crack_detector.py <path_gambar>

# Contoh penggunaan
python crack_detector.py img/retak.jpg
```
**6. Hasil**

| Before | After |
|---------|-------|
| ![](img/retak.jpg) | ![](hasil.jpg) |