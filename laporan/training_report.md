# Laporan Training Model — StokPintar (versi 2, maksimal)

Dilatih: **2026-11-29 23:11**  
Dataset: **Online Retail — UCI Machine Learning Repository (CC BY 4.0)** — https://archive.ics.uci.edu/dataset/352/online+retail  
Data asli toko online (Inggris), 01-12-2010 s/d 09-12-2011.

## Strategi

1. **Pisahkan eceran & grosir.** Baris pesanan ≤ 48 unit = eceran (pola bisa dipelajari) → diprediksi model ML. Pesanan > 48 unit = grosir (mendadak) → cadangan stok; cara perkiraannya dipilih per produk di periode validasi.
2. **Kandidat model**: LR + RF (scikit-learn, 2 setelan), AutoETS (Nixtla statsforecast), Chronos-Bolt-Small (Amazon, AI pre-trained), dan semua ensemble-nya.
3. **Seleksi model per produk** dengan backtest bergulir di periode validasi (20 titik asal, prediksi 14 hari).
4. **Evaluasi jujur** model terpilih di periode uji terpisah (9 titik asal) — periode ini tidak dipakai saat memilih model.
5. **Model final** dilatih dengan seluruh data; prediksi 60 hari ke depan disimpan untuk website.

## Hasil di periode uji

| Produk | Model terpilih | Eceran: akurasi harian | Eceran: akurasi 7 hari | Baseline eceran 7 hari | Total (eceran + cadangan grosir): akurasi 7 hari | Baseline total 7 hari |
|---|---|---|---|---|---|---|
| Tempat Lilin Hati Putih | Ensemble: LR+RF (leaf 20) + AutoETS + Chronos-Bolt | 45.0% | 74.4% | 70.6% | 49.6% | 54.4% |
| Tas Jumbo Merah Retrospot | Ensemble: LR+RF (leaf 8) + Rata-rata 4 minggu | 51.0% | 85.3% | 83.6% | 55.7% | 52.3% |
| Hiasan Burung Warna-warni | Ensemble: AutoETS + Chronos-Bolt + Rata-rata 4 minggu | 57.4% | 83.4% | 84.2% | 71.6% | 60.3% |
| Rak Kue 3 Tingkat | Ensemble: LR+RF (leaf 20) + Chronos-Bolt + Rata-rata 4 minggu | 56.8% | 81.5% | 81.7% | 68.1% | 75.4% |

Akurasi = 1 − total error absolut / total penjualan aktual. Baseline = rata-rata hari yang sama 4 minggu terakhir.

## Cek overfitting

Pemilihan model memberi hukuman pada kandidat LR+RF yang akurasi latihnya > 5 poin di atas akurasi validasi.

| Produk | Model terpilih: validasi → uji | Komponen LR+RF (leaf) | LR+RF: akurasi latih → uji | Selisih | Status |
|---|---|---|---|---|---|
| Tempat Lilin Hati Putih | 37.9% → 45.0% | 20 | 44.0% → 40.1% | +3.9 poin | ✅ tidak overfitting |
| Tas Jumbo Merah Retrospot | 51.4% → 51.0% | 8 | 54.1% → 49.3% | +4.9 poin | ✅ tidak overfitting |
| Hiasan Burung Warna-warni | 44.1% → 57.4% | 40 | 36.5% → 48.8% | -12.3 poin | ✅ tidak overfitting |
| Rak Kue 3 Tingkat | 42.6% → 56.8% | 20 | 42.3% → 55.5% | -13.2 poin | ✅ tidak overfitting |

## Perkiraan grosir

Cara perkiraan cadangan grosir dipilih per produk di periode validasi, lalu diuji di periode uji.

| Produk | Cara terpilih | Total 7 hari (cara baru) | Total 7 hari (cara lama: rata-rata 12 minggu) |
|---|---|---|---|
| Tempat Lilin Hati Putih | Median mingguan 12 minggu | 49.6% | 55.2% |
| Tas Jumbo Merah Retrospot | Rata-rata terpangkas 12 minggu | 55.7% | 51.9% |
| Hiasan Burung Warna-warni | Median mingguan 12 minggu | 71.6% | 61.1% |
| Rak Kue 3 Tingkat | Median mingguan 12 minggu | 68.1% | 75.9% |

## Detail per produk

### Tempat Lilin Hati Putih

- Nama asli: `WHITE HANGING HEART T-LIGHT HOLDER` · porsi eceran 51.9% dari volume
- **Model terpilih: Ensemble: LR+RF (leaf 20) + AutoETS + Chronos-Bolt**

| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |
|---|---|---|---|---|
| Ensemble: LR+RF (leaf 8) + AutoETS + Chronos-Bolt | 38.3% | 69.1% | 45.6% | 74.0% |
| Ensemble: LR+RF (leaf 20) + AutoETS + Chronos-Bolt | 37.9% | 69.4% | 45.0% | 74.4% |
| Ensemble: LR+RF (leaf 40) + AutoETS + Chronos-Bolt | 37.4% | 69.4% | 43.8% | 74.1% |
| Ensemble: AutoETS + Chronos-Bolt + Rata-rata 4 minggu | 38.4% | 68.2% | 46.0% | 75.7% |
| Ensemble: LR+RF (leaf 8) + AutoETS + Rata-rata 4 minggu | 37.8% | 68.5% | 46.5% | 74.1% |

- Eceran (uji): MAE 27.61, RMSE 36.85, R² 0.179
- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari 49.6% vs baseline 54.4%

![Tempat Lilin Hati Putih](85123A.png)

### Tas Jumbo Merah Retrospot

- Nama asli: `JUMBO BAG RED RETROSPOT` · porsi eceran 33.3% dari volume
- **Model terpilih: Ensemble: LR+RF (leaf 8) + Rata-rata 4 minggu**

| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |
|---|---|---|---|---|
| Ensemble: LR+RF (leaf 8) + Rata-rata 4 minggu | 51.4% | 78.5% | 51.0% | 85.3% |
| Ensemble: LR+RF (leaf 8) + AutoETS + Rata-rata 4 minggu | 51.6% | 78.1% | 52.1% | 85.5% |
| Ensemble: LR+RF (leaf 8) + Chronos-Bolt + Rata-rata 4 minggu | 51.5% | 78.2% | 52.1% | 84.8% |
| Ensemble: LR+RF (leaf 20) + Rata-rata 4 minggu | 50.7% | 78.8% | 51.1% | 85.4% |
| Ensemble: LR+RF (leaf 20) + AutoETS + Rata-rata 4 minggu | 51.0% | 78.2% | 52.1% | 85.5% |

- Eceran (uji): MAE 28.51, RMSE 35.70, R² 0.312
- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari 55.7% vs baseline 52.3%

![Tas Jumbo Merah Retrospot](85099B.png)

### Hiasan Burung Warna-warni

- Nama asli: `ASSORTED COLOUR BIRD ORNAMENT` · porsi eceran 57.0% dari volume
- **Model terpilih: Ensemble: AutoETS + Chronos-Bolt + Rata-rata 4 minggu**

| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |
|---|---|---|---|---|
| Ensemble: LR+RF (leaf 8) + AutoETS + Chronos-Bolt | 42.4% | 72.0% | 56.2% | 83.9% |
| Ensemble: AutoETS + Chronos-Bolt + Rata-rata 4 minggu | 44.1% | 69.8% | 57.4% | 83.4% |
| Ensemble: LR+RF (leaf 8) + AutoETS + Rata-rata 4 minggu | 42.5% | 71.4% | 58.3% | 85.2% |
| Ensemble: AutoETS + Rata-rata 4 minggu | 43.7% | 70.0% | 58.7% | 85.3% |
| Ensemble: AutoETS + Chronos-Bolt | 43.6% | 70.1% | 55.5% | 82.2% |

- Eceran (uji): MAE 34.41, RMSE 45.57, R² 0.346
- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari 71.6% vs baseline 60.3%

![Hiasan Burung Warna-warni](84879.png)

### Rak Kue 3 Tingkat

- Nama asli: `REGENCY CAKESTAND 3 TIER` · porsi eceran 79.2% dari volume
- **Model terpilih: Ensemble: LR+RF (leaf 20) + Chronos-Bolt + Rata-rata 4 minggu**

| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |
|---|---|---|---|---|
| Ensemble: LR+RF (leaf 8) + Chronos-Bolt + Rata-rata 4 minggu | 42.8% | 78.6% | 57.3% | 80.8% |
| Ensemble: LR+RF (leaf 8) + Chronos-Bolt | 40.5% | 79.5% | 57.1% | 79.7% |
| Ensemble: LR+RF (leaf 20) + Chronos-Bolt + Rata-rata 4 minggu | 42.6% | 76.6% | 56.8% | 81.5% |
| Ensemble: Chronos-Bolt + Rata-rata 4 minggu | 43.1% | 75.7% | 55.7% | 80.7% |
| Ensemble: AutoETS + Chronos-Bolt + Rata-rata 4 minggu | 43.3% | 75.4% | 57.5% | 81.3% |

- Eceran (uji): MAE 11.96, RMSE 14.98, R² 0.449
- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari 68.1% vs baseline 75.4%

![Rak Kue 3 Tingkat](22423.png)
