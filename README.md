# StokPintar — Prediksi Penjualan & Rekomendasi Stok (AI / Machine Learning)

## 🌐 Buka website: https://devinawiyani-cahyadi.github.io/prediksi-stok/
Versi online (folder `docs/`) berjalan penuh di browser: model ML ditulis ulang dalam JavaScript (`docs/ml.js`),
data tersimpan di browser masing-masing pengunjung. Versi Python/Flask ada di `app.py` + `model.py`.

## 🧠 Model terlatih dengan data penjualan asli
Model dilatih dengan dataset **Online Retail II** (UCI Machine Learning Repository, CC BY 4.0 —
https://archive.ics.uci.edu/dataset/502/online+retail+ii): ±1 juta transaksi asli toko online di Inggris, Des 2009 – Des 2011 (2 tahun).
- Strategi v2: permintaan **eceran** diprediksi model terbaik yang dipilih otomatis (LR+RF, AutoETS, Chronos-Bolt Amazon, dan ensemble-nya); **grosir** mendadak dihitung sebagai cadangan stok.
- Skrip training: `train.py` → model disimpan di `docs/model/trained_model.json` (dipakai website) dan `models/trained_model.pkl`.
- Laporan lengkap + grafik: [`laporan/training_report.md`](laporan/training_report.md).
- Website otomatis memakai model terlatih ini untuk data asli; untuk data yang diinput sendiri, model dilatih ulang langsung di browser.

## 📊 Perbandingan dengan jurnal regresi linear (dataset sama)
Pembanding: Mutho'illah & Nuryana (2026), MURAKOM 2(3) — regresi linear untuk prediksi stok, dataset
[Retail Store Inventory Forecasting (Kaggle)](https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset),
produk P0009 @ toko S001. Model StokPintar: **model fisik stok** (`model_stok.py`).

| Split jurnal (147 data uji sama) | MAPE ↓ | MAD ↓ | MSE ↓ | R² ↑ |
|---|---|---|---|---|
| Jurnal (Regresi Linear) | 34,67% | 74,77 | 8.608,83 | 0,382 |
| **StokPintar** | **34,16%** | **73,61** | **8.368,73** | **0,399** |

Juga lebih baik di split waktu, rata-rata 30 split acak, dan 99 kombinasi produk×toko lain.
Tidak overfitting: model & bobotnya dipilih hanya dari 99 kombinasi lain; selisih R² latih–uji rata-rata 0,015.
Detail: [`laporan/perbandingan_jurnal.md`](laporan/perbandingan_jurnal.md). Jalankan ulang: simpan CSV Kaggle
sebagai `data/retail_store_inventory.csv`, lalu `python benchmark_jurnal.py`.

Aplikasi web untuk:
1. **Input data penjualan sebelumnya** — manual atau upload CSV (+ data contoh 1 tahun).
2. **Prediksi tanggal tertentu → rekomendasi stok** — pilih produk & tanggal, model ML memprediksi penjualan lalu menghitung berapa unit yang harus distok/dipesan.
3. **Riwayat tren penjualan** — grafik harian/mingguan/bulanan, rata-rata bergerak, pola per hari, pertumbuhan, ranking produk.
4. **Alert otomatis (notifikasi)** — sistem mengecek otomatis tiap 60 menit & setiap ada data baru, lalu muncul di halaman, sebagai toast, dan notifikasi browser.

## Deploy online (Render, gratis)
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/devinawiyani-cahyadi/prediksi-stok)

Konfigurasi ada di `render.yaml`. Di server online, data contoh otomatis dimuat saat database kosong.

## Cara menjalankan
Klik dua kali **`jalankan.bat`**, atau lewat terminal:
```
cd C:\Users\ASUS\prediksi-stok
venv\Scripts\activate
python app.py
```
Buka **http://127.0.0.1:5000**. Untuk mencoba cepat: menu *Input Data* → **Muat Data Contoh**.

Kalau pindah ke komputer lain: `python -m venv venv` lalu `venv\Scripts\pip install -r requirements.txt`.

## Machine Learning yang dipakai (`model.py`)
Model **hybrid**:
| Komponen | Algoritma | Fungsi |
|---|---|---|
| Tren | Linear Regression | menangkap penjualan yang naik/turun dari waktu ke waktu |
| Pola musiman | Random Forest Regressor | mempelajari sisa (residual) dari tren berdasarkan fitur: hari dalam minggu, akhir pekan, tanggal, efek gajian (tgl 25–3), bulan, musim tahunan (sin/cos) |

Prediksi = tren + pola musiman (minimal 0).

**Evaluasi:** 20% data paling akhir dijadikan data uji (time-series split, tidak diacak). Ditampilkan MAE, RMSE, R², dan Akurasi = 1 − MAE/rata-rata aktual. Setelah itu model dilatih ulang dengan seluruh data.

## Rumus rekomendasi stok
- **Permintaan** = total prediksi penjualan selama *N hari* mulai tanggal target
- **Safety stock** = z × σ(error model) × √N  (z = 1,28 / 1,65 / 2,33 untuk layanan 90/95/99%)
- **Level stok disarankan** = permintaan + safety stock
- **Jumlah pesan** = level stok − perkiraan sisa stok pada tanggal target
- **Tanggal stok habis** = hari pertama total prediksi penjualan > stok saat ini

## Jenis alert
| Alert | Kondisi |
|---|---|
| Stok diprediksi habis (Kritis/Peringatan) | prediksi ML: stok habis dalam *lead time + 7 hari* |
| Stok menipis | stok ≤ stok minimum |
| Lonjakan / penurunan penjualan | penjualan hari terakhir di luar rata-rata ± 2 standar deviasi (30 hari) |

Interval cek otomatis bisa diubah: `set ALERT_INTERVAL_MINUTES=30` sebelum `python app.py`.

## Cek hasil import CSV
Di halaman **Input Data**, setiap file yang di-import tercatat di kotak **Riwayat Import CSV**:
jumlah baris masuk/gagal, produk, rentang tanggal, tombol *Lihat datanya* dan *Batalkan import ini*.
Tabel **Data Penjualan** bisa difilter per sumber (CSV / manual / contoh) dan per produk.

## Format CSV
```
tanggal,produk,jumlah,harga
2026-01-01,Beras 5kg,42,68000
```
Pemisah `,` atau `;`. Tanggal `YYYY-MM-DD` atau `DD/MM/YYYY`. Kolom `produk` & `harga` opsional.

## Struktur
```
app.py            # web Flask: route, database SQLite, sistem alert
model.py          # machine learning: training, evaluasi, prediksi, rekomendasi
templates/        # halaman HTML (Bootstrap + Chart.js)
static/           # CSS & contoh CSV
data/penjualan.db # database (dibuat otomatis)
```
