# Laporan Training Model — StokPintar (versi 2, maksimal)

Dilatih: **2026-11-29 01:08**  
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
| Tempat Lilin Hati Putih | LR+RF (leaf 40) | 38.0% | 64.8% | 70.6% | 51.5% | 54.4% |
| Tas Jumbo Merah Retrospot | Ensemble: LR+RF (leaf 8) + AutoETS + Rata-rata 4 minggu | 52.1% | 85.5% | 83.6% | 52.0% | 52.3% |
| Hiasan Burung Warna-warni | Ensemble: LR+RF (leaf 8) + AutoETS | 57.3% | 85.5% | 84.2% | 61.6% | 60.3% |
| Rak Kue 3 Tingkat | Ensemble: AutoETS + Chronos-Bolt + Rata-rata 4 minggu | 57.5% | 81.3% | 81.7% | 75.2% | 75.4% |

Akurasi = 1 − total error absolut / total penjualan aktual. Baseline = rata-rata hari yang sama 4 minggu terakhir.

## Cek overfitting

Pemilihan model memberi hukuman pada kandidat LR+RF yang akurasi latihnya > 5 poin di atas akurasi validasi.

| Produk | Model terpilih: validasi → uji | Komponen LR+RF (leaf) | LR+RF: akurasi latih → uji | Selisih | Status |
|---|---|---|---|---|---|
| Tempat Lilin Hati Putih | 38.9% → 38.0% | 40 | 37.2% → 37.4% | -0.2 poin | ✅ tidak overfitting |
| Tas Jumbo Merah Retrospot | 58.7% → 52.1% | 8 | 54.1% → 49.3% | +4.9 poin | ✅ tidak overfitting |
| Hiasan Burung Warna-warni | 46.7% → 57.3% | 8 | 50.6% → 55.3% | -4.7 poin | ✅ tidak overfitting |
| Rak Kue 3 Tingkat | 47.0% → 57.5% | 40 | 35.1% → 51.6% | -16.5 poin | ✅ tidak overfitting |

## Detail per produk

### Tempat Lilin Hati Putih

- Nama asli: `WHITE HANGING HEART T-LIGHT HOLDER` · porsi eceran 51.9% dari volume
- **Model terpilih: LR+RF (leaf 40)**

| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |
|---|---|---|---|---|
| LR+RF (leaf 40) | 38.9% | 84.5% | 38.0% | 64.8% |
| Ensemble: LR+RF (leaf 40) + Chronos-Bolt | 40.4% | 81.2% | 41.3% | 68.8% |
| Ensemble: LR+RF (leaf 8) + Chronos-Bolt + Rata-rata 4 minggu | 41.2% | 80.0% | 45.0% | 70.1% |
| Ensemble: LR+RF (leaf 40) + Rata-rata 4 minggu | 40.5% | 79.7% | 42.7% | 69.2% |
| Ensemble: LR+RF (leaf 20) + AutoETS + Chronos-Bolt | 40.6% | 79.6% | 45.0% | 74.4% |

- Eceran (uji): MAE 31.14, RMSE 41.23, R² -0.028
- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari 51.5% vs baseline 54.4%

![Tempat Lilin Hati Putih](85123A.png)

### Tas Jumbo Merah Retrospot

- Nama asli: `JUMBO BAG RED RETROSPOT` · porsi eceran 33.3% dari volume
- **Model terpilih: Ensemble: LR+RF (leaf 8) + AutoETS + Rata-rata 4 minggu**

| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |
|---|---|---|---|---|
| Ensemble: LR+RF (leaf 8) + AutoETS + Rata-rata 4 minggu | 58.7% | 83.0% | 52.1% | 85.5% |
| Rata-rata 4 minggu | 59.5% | 82.1% | 47.3% | 83.6% |
| Ensemble: LR+RF (leaf 8) + Rata-rata 4 minggu | 58.5% | 83.1% | 51.0% | 85.3% |
| Ensemble: AutoETS + Rata-rata 4 minggu | 59.1% | 82.3% | 52.0% | 84.5% |
| Ensemble: LR+RF (leaf 20) + Rata-rata 4 minggu | 57.7% | 83.2% | 51.1% | 85.4% |

- Eceran (uji): MAE 27.87, RMSE 34.74, R² 0.349
- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari 52.0% vs baseline 52.3%

![Tas Jumbo Merah Retrospot](85099B.png)

### Hiasan Burung Warna-warni

- Nama asli: `ASSORTED COLOUR BIRD ORNAMENT` · porsi eceran 57.0% dari volume
- **Model terpilih: Ensemble: LR+RF (leaf 8) + AutoETS**

| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |
|---|---|---|---|---|
| Ensemble: LR+RF (leaf 8) + AutoETS | 46.7% | 75.1% | 57.3% | 85.5% |
| Ensemble: LR+RF (leaf 8) + AutoETS + Rata-rata 4 minggu | 47.5% | 73.6% | 58.3% | 85.2% |
| Ensemble: LR+RF (leaf 8) + Rata-rata 4 minggu | 46.4% | 73.9% | 58.1% | 84.5% |
| AutoETS | 48.1% | 71.9% | 57.7% | 86.1% |
| Ensemble: LR+RF (leaf 40) + AutoETS + Rata-rata 4 minggu | 46.0% | 73.9% | 56.7% | 84.6% |

- Eceran (uji): MAE 34.49, RMSE 44.77, R² 0.369
- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari 61.6% vs baseline 60.3%

![Hiasan Burung Warna-warni](84879.png)

### Rak Kue 3 Tingkat

- Nama asli: `REGENCY CAKESTAND 3 TIER` · porsi eceran 79.2% dari volume
- **Model terpilih: Ensemble: AutoETS + Chronos-Bolt + Rata-rata 4 minggu**

| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |
|---|---|---|---|---|
| Ensemble: LR+RF (leaf 8) + Chronos-Bolt + Rata-rata 4 minggu | 44.1% | 81.2% | 57.3% | 80.8% |
| Ensemble: AutoETS + Chronos-Bolt + Rata-rata 4 minggu | 47.0% | 78.2% | 57.5% | 81.3% |
| Ensemble: AutoETS + Rata-rata 4 minggu | 46.7% | 78.3% | 58.3% | 81.9% |
| Ensemble: LR+RF (leaf 20) + Chronos-Bolt + Rata-rata 4 minggu | 45.7% | 79.1% | 56.8% | 81.5% |
| Ensemble: LR+RF (leaf 20) + AutoETS + Rata-rata 4 minggu | 45.2% | 79.4% | 58.8% | 82.8% |

- Eceran (uji): MAE 11.78, RMSE 14.74, R² 0.467
- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari 75.2% vs baseline 75.4%

![Rak Kue 3 Tingkat](22423.png)
