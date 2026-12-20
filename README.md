# Cek Kelayakan Ban Motor (Web)

Aplikasi web untuk klasifikasi kelayakan pakai ban luar sepeda motor (layak / ganti)
dengan model hasil notebook Colab (MobileNetV4 dan FastViT) beserta Grad-CAM.

## Struktur
```
ban-web/
├── app.py              # backend FastAPI (model, prediksi, Grad-CAM, validasi)
├── static/index.html   # antarmuka web
├── models/             # taruh berkas .pth di sini
├── requirements.txt
└── Dockerfile
```

## 1. Siapkan model
Dari Google Drive (`skripsi_ban/hasil/models/`) ambil checkpoint **terbaik** tiap arsitektur
(satu per arsitektur) dan beri nama yang mudah dibaca, misalnya:

```
models/MobileNetV4.pth
models/FastViT.pth
```
Nama berkas (tanpa .pth) menjadi nama model di aplikasi. Jangan taruh semua seed sekaligus,
karena opsi "Bandingkan semua model" akan menjalankan semuanya.

## 2. Pasang dependensi
```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# CPU saja (ringan):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
Samakan versi `timm` dengan Colab (`import timm; print(timm.__version__)`),
misalnya `pip install timm==<versi_colab>`, supaya nama layer dan bobot cocok.

## 3. Jalankan
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```
Buka http://localhost:8000. Dokumentasi API otomatis ada di /docs.
Dengan Docker: `docker build -t ban-web .` lalu
`docker run -p 8000:8000 -v $(pwd)/models:/app/models ban-web`.

## Fitur
- Unggah dengan seret-lepas, pilih berkas, atau kamera ponsel
- Validasi format (JPG/PNG/WebP), ukuran, resolusi, dan berkas rusak (sisi klien dan server)
- Pilih satu model atau bandingkan semua model sekaligus
- Label, tingkat keyakinan, probabilitas tiap kelas, dan penanda "keyakinan rendah"
- Grad-CAM pada kelas prediksi, dengan tombol pindah Foto/Grad-CAM dan unduh gambar
- Waktu inferensi dan waktu Grad-CAM per permintaan, jumlah parameter model
- Riwayat sesi (tersimpan di peramban) dan ekspor CSV
- Foto tidak disimpan di server

## Konfigurasi (variabel lingkungan)
| Variabel | Bawaan | Fungsi |
|---|---|---|
| MODEL_DIR | ./models | folder berkas .pth |
| MAX_UPLOAD_MB | 8 | batas ukuran unggahan |
| LOW_CONF | 0.70 | ambang "keyakinan rendah" |
| EXIF_TRANSPOSE | 0 | 1 = putar foto sesuai EXIF |

`EXIF_TRANSPOSE` dibiarkan 0 agar praproses sama persis dengan notebook. Ubah ke 1 hanya jika
saat membuat dataset kamu juga memutar foto sesuai EXIF.

## Menghubungkan dengan rencana pengujian Bab 3
- U-01 sampai U-07: kasus uji black-box (format, ukuran, berkas kosong/rusak, unggah berulang).
- U-08 (konsistensi): unggah beberapa foto dari data uji, lalu bandingkan label dan probabilitas
  dengan berkas `preds/*_test_pred.csv` dari notebook. Selisih kecil (< 0,001) wajar karena pembulatan.
- Waktu respons: catat `inference_ms` dari layar hasil, atau ukur total permintaan di tab Network peramban.
- Pengukuran waktu di sini bergantung pada perangkat server, jadi laporkan sebagai perbandingan relatif.

## Catatan
- Grad-CAM memakai lapisan terakhir (`blocks[-1]` untuk MobileNetV4, `stages[-1]` untuk FastViT),
  sama dengan sel Grad-CAM di notebook.
- Untuk dipakai publik, letakkan di balik HTTPS (reverse proxy) dan batasi ukuran unggahan di proxy.
