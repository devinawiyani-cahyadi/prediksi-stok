# Laporan Training Model — StokPintar

Dilatih: **2026-11-29 00:19**  
Dataset: **Online Retail — UCI Machine Learning Repository (CC BY 4.0)** — https://archive.ics.uci.edu/dataset/352/online+retail  
Data asli 541.909 transaksi toko online (Inggris), 01-12-2010 s/d 09-12-2011.  
Algoritma: **Linear Regression (tren) + Random Forest Regressor 100 pohon (pola musiman)**

## Ringkasan hasil (data uji = 20% data terakhir)

| Produk | Akurasi harian | MAE | RMSE | R² | MAE baseline* | Lebih baik dari baseline | Akurasi total 7 hari (model / baseline) |
|---|---|---|---|---|---|---|---|
| Tempat Lilin Hati Putih | 28.9% | 69.85 | 114.81 | 0.127 | 78.31 | 10.8% | 54.7% / 55.3% |
| Tas Jumbo Merah Retrospot | 15.6% | 143.73 | 204.45 | 0.140 | 149.17 | 3.6% | 55.9% / 45.0% |
| Hiasan Burung Warna-warni | 40.1% | 73.44 | 108.41 | 0.158 | 77.61 | 5.4% | 68.8% / 67.4% |
| Rak Kue 3 Tingkat | 37.4% | 22.96 | 37.22 | 0.096 | 23.82 | 3.6% | 76.1% / 69.2% |

\* Baseline = rata-rata penjualan pada hari yang sama di 4 minggu sebelumnya (seasonal naive).
Akurasi = 1 − MAE / rata-rata penjualan aktual.

## Tahapan

1. **Pembersihan data**: buang transaksi batal (InvoiceNo diawali 'C'), jumlah ≤ 0, dan harga ≤ 0.
2. **Pemilihan produk**: 4 produk yang paling konsisten terjual (terjual di ≥ 300 dari 305 hari buka).
3. **Agregasi harian**: total unit terjual per hari; hari tanpa penjualan (termasuk Sabtu — toko tutup) = 0.
4. **Penanganan outlier**: penjualan harian di atas persentil 99 (pesanan grosir besar) dipotong ke nilai persentil tersebut.
5. **Fitur**: hari dalam minggu, akhir pekan, tanggal, periode awal/akhir bulan, bulan, musim tahunan (sin/cos), dan indeks waktu (tren).
6. **Pembagian data**: 80% awal = data latih, 20% akhir = data uji (time-series split, tidak diacak).
7. **Tuning hyperparameter**: `min_samples_leaf` ∈ [1, 2, 3, 5, 8] dipilih dengan validasi pada 20% terakhir data latih (MAE terkecil).
8. **Evaluasi** pada data uji, dibandingkan dengan baseline.
9. **Model final** dilatih ulang dengan 100% data lalu disimpan ke `docs/model/trained_model.json` (website) dan `models/trained_model.pkl` (Python).

## Detail per produk

### Tempat Lilin Hati Putih

- Nama asli: `WHITE HANGING HEART T-LIGHT HOLDER` (StockCode 85123A)
- Jumlah hari: 374 (latih 300. uji 74); harga median ≈ Rp 59.000
- Outlier dipotong: 4 hari (batas 790 unit/hari)
- Tuning `min_samples_leaf` (MAE validasi): 1→163.83, 2→158.05, 3→131.26, 5→111.84, 8→96.19 → **dipilih 8**
- Akurasi 28.9%, MAE 69.85, RMSE 114.81, R² 0.127
- Baseline MAE 78.31 → model **10.8% lebih baik**
- Akurasi total per 7 hari (10 minggu uji): model **54.7%**, baseline 55.3%

![Tempat Lilin Hati Putih](85123A.png)

### Tas Jumbo Merah Retrospot

- Nama asli: `JUMBO BAG RED RETROSPOT` (StockCode 85099B)
- Jumlah hari: 374 (latih 300. uji 74); harga median ≈ Rp 41.600
- Outlier dipotong: 3 hari (batas 1068 unit/hari)
- Tuning `min_samples_leaf` (MAE validasi): 1→166.24, 2→105.15, 3→102.44, 5→104.19, 8→105.53 → **dipilih 3**
- Akurasi 15.6%, MAE 143.73, RMSE 204.45, R² 0.140
- Baseline MAE 149.17 → model **3.6% lebih baik**
- Akurasi total per 7 hari (10 minggu uji): model **55.9%**, baseline 45.0%

![Tas Jumbo Merah Retrospot](85099B.png)

### Hiasan Burung Warna-warni

- Nama asli: `ASSORTED COLOUR BIRD ORNAMENT` (StockCode 84879)
- Jumlah hari: 374 (latih 300. uji 74); harga median ≈ Rp 33.800
- Outlier dipotong: 3 hari (batas 509 unit/hari)
- Tuning `min_samples_leaf` (MAE validasi): 1→146.02, 2→119.93, 3→88.90, 5→77.20, 8→72.76 → **dipilih 8**
- Akurasi 40.1%, MAE 73.44, RMSE 108.41, R² 0.158
- Baseline MAE 77.61 → model **5.4% lebih baik**
- Akurasi total per 7 hari (10 minggu uji): model **68.8%**, baseline 67.4%

![Hiasan Burung Warna-warni](84879.png)

### Rak Kue 3 Tingkat

- Nama asli: `REGENCY CAKESTAND 3 TIER` (StockCode 22423)
- Jumlah hari: 374 (latih 300. uji 74); harga median ≈ Rp 255.000
- Outlier dipotong: 3 hari (batas 231 unit/hari)
- Tuning `min_samples_leaf` (MAE validasi): 1→86.99, 2→96.74, 3→84.61, 5→63.70, 8→51.60 → **dipilih 8**
- Akurasi 37.4%, MAE 22.96, RMSE 37.22, R² 0.096
- Baseline MAE 23.82 → model **3.6% lebih baik**
- Akurasi total per 7 hari (10 minggu uji): model **76.1%**, baseline 69.2%

![Rak Kue 3 Tingkat](22423.png)
