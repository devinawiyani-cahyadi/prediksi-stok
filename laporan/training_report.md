# Laporan Training Model — StokPintar (versi 2, maksimal)

Dilatih: **2026-11-29 00:55**  
Dataset: **Online Retail — UCI Machine Learning Repository (CC BY 4.0)** — https://archive.ics.uci.edu/dataset/352/online+retail  
Data asli toko online (Inggris), 01-12-2010 s/d 09-12-2011.

## Strategi

1. **Pisahkan eceran & grosir.** Baris pesanan ≤ 48 unit = eceran (pola bisa dipelajari) → diprediksi model ML. Pesanan > 48 unit = grosir (mendadak) → cadangan stok dari rata-rata & variasi 12 minggu terakhir.
2. **Kandidat model**: LR + RF (scikit-learn, 2 setelan), AutoETS (Nixtla statsforecast), Chronos-Bolt-Small (Amazon, AI pre-trained), dan semua ensemble-nya.
3. **Seleksi model per produk** dengan backtest bergulir di periode validasi (9 titik asal, prediksi 14 hari).
4. **Evaluasi jujur** model terpilih di periode uji terpisah (9 titik asal) — periode ini tidak dipakai saat memilih model.
5. **Model final** dilatih dengan seluruh data; prediksi 60 hari ke depan disimpan untuk website.

## Hasil di periode uji

| Produk | Model terpilih | Eceran: akurasi harian | Eceran: akurasi 7 hari | Baseline eceran 7 hari | Total (eceran + cadangan grosir): akurasi 7 hari | Baseline total 7 hari |
|---|---|---|---|---|---|---|
| Tempat Lilin Hati Putih | Ensemble: LR+RF (leaf 8) + Chronos-Bolt | 43.6% | 67.7% | 71.7% | 52.3% | 54.7% |
| Tas Jumbo Merah Retrospot | Ensemble: LR+RF (leaf 8) + AutoETS | 51.9% | 85.3% | 82.2% | 51.9% | 52.0% |
| Hiasan Burung Warna-warni | Ensemble: LR+RF (leaf 8) + AutoETS | 57.9% | 84.9% | 84.6% | 61.4% | 60.5% |
| Rak Kue 3 Tingkat | Ensemble: AutoETS + Chronos-Bolt | 57.2% | 80.8% | 80.6% | 75.2% | 74.8% |

Akurasi = 1 − total error absolut / total penjualan aktual. Baseline = rata-rata hari yang sama 4 minggu terakhir.

## Detail per produk

### Tempat Lilin Hati Putih

- Nama asli: `WHITE HANGING HEART T-LIGHT HOLDER` · porsi eceran 51.9% dari volume
- **Model terpilih: Ensemble: LR+RF (leaf 8) + Chronos-Bolt**

| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |
|---|---|---|---|---|
| Ensemble: LR+RF (leaf 8) + Chronos-Bolt | 39.2% | 78.4% | 43.6% | 67.7% |
| Ensemble: LR+RF (leaf 8) + AutoETS + Chronos-Bolt | 40.3% | 77.0% | 45.3% | 73.3% |
| Chronos-Bolt | 39.5% | 77.5% | 42.7% | 70.7% |
| Ensemble: LR+RF (leaf 3) + AutoETS + Chronos-Bolt | 40.1% | 76.3% | 46.4% | 74.0% |
| Ensemble: LR+RF (leaf 3) + Chronos-Bolt | 38.8% | 77.5% | 45.0% | 69.1% |

- Eceran (uji): MAE 28.29, RMSE 38.36, R² 0.110
- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari 52.3% vs baseline 54.7%

![Tempat Lilin Hati Putih](85123A.png)

### Tas Jumbo Merah Retrospot

- Nama asli: `JUMBO BAG RED RETROSPOT` · porsi eceran 33.3% dari volume
- **Model terpilih: Ensemble: LR+RF (leaf 8) + AutoETS**

| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |
|---|---|---|---|---|
| Ensemble: LR+RF (leaf 8) + AutoETS | 57.7% | 82.9% | 51.9% | 85.3% |
| Ensemble: LR+RF (leaf 3) + AutoETS + Chronos-Bolt | 58.4% | 81.9% | 53.2% | 85.7% |
| Ensemble: LR+RF (leaf 3) + AutoETS | 58.1% | 82.1% | 52.1% | 85.2% |
| Ensemble: LR+RF (leaf 8) + AutoETS + Chronos-Bolt | 57.9% | 82.2% | 53.2% | 85.2% |
| Ensemble: LR+RF (leaf 8) + Chronos-Bolt | 57.4% | 82.2% | 53.0% | 85.2% |

- Eceran (uji): MAE 27.97, RMSE 34.31, R² 0.365
- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari 51.9% vs baseline 52.0%

![Tas Jumbo Merah Retrospot](85099B.png)

### Hiasan Burung Warna-warni

- Nama asli: `ASSORTED COLOUR BIRD ORNAMENT` · porsi eceran 57.0% dari volume
- **Model terpilih: Ensemble: LR+RF (leaf 8) + AutoETS**

| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |
|---|---|---|---|---|
| Ensemble: LR+RF (leaf 8) + AutoETS | 47.6% | 75.6% | 57.9% | 84.9% |
| Ensemble: LR+RF (leaf 3) + AutoETS | 47.2% | 74.4% | 58.1% | 85.3% |
| Ensemble: LR+RF (leaf 8) + AutoETS + Chronos-Bolt | 47.0% | 74.2% | 56.6% | 83.7% |
| Ensemble: LR+RF (leaf 8) + Chronos-Bolt | 46.2% | 74.7% | 55.8% | 81.7% |
| Ensemble: LR+RF (leaf 3) + AutoETS + Chronos-Bolt | 46.9% | 73.3% | 56.8% | 84.1% |

- Eceran (uji): MAE 33.99, RMSE 44.42, R² 0.378
- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari 61.4% vs baseline 60.5%

![Hiasan Burung Warna-warni](84879.png)

### Rak Kue 3 Tingkat

- Nama asli: `REGENCY CAKESTAND 3 TIER` · porsi eceran 79.2% dari volume
- **Model terpilih: Ensemble: AutoETS + Chronos-Bolt**

| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |
|---|---|---|---|---|
| Ensemble: AutoETS + Chronos-Bolt | 45.6% | 78.1% | 57.2% | 80.8% |
| Chronos-Bolt | 46.2% | 75.6% | 53.6% | 79.0% |
| AutoETS | 43.9% | 77.0% | 59.9% | 82.1% |
| Ensemble: LR+RF (leaf 8) + AutoETS + Chronos-Bolt | 40.4% | 79.2% | 58.4% | 81.0% |
| Ensemble: LR+RF (leaf 8) + Chronos-Bolt | 38.3% | 79.0% | 57.1% | 79.8% |

- Eceran (uji): MAE 11.85, RMSE 14.74, R² 0.466
- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari 75.2% vs baseline 74.8%

![Rak Kue 3 Tingkat](22423.png)
