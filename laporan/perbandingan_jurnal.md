# Perbandingan StokPintar vs Jurnal Regresi Linear

**Jurnal pembanding:** Mutho'illah & Nuryana (2026), *Penerapan Algoritma Regresi Linear Untuk Memprediksi Stok Inventaris
Barang Berdasarkan Tren Musiman Dan Promosi Platform*, MURAKOM 2(3), 131–137. https://doi.org/10.64365/murakom.v2i3.511
**Dataset (sama dengan jurnal):** Retail Store Inventory Forecasting (Kaggle) — 73,100 baris,
20 produk, 5 toko; subset P0009 @ S001 = 731 hari.

## Reproduksi jurnal
Model jurnal dijalankan ulang dengan protokol yang sama (random_state=42, 584 latih / 147 uji):
Y = 174.16 + (-0.81)X1 + 1.10X2 + 0.72X3 — identik dengan persamaan di jurnal.
Angka yang dilaporkan jurnal: MAPE 34,67%, MAD 74,77, MSE 8.608,83, R² 0,38.

## Model StokPintar
**Model fisik stok (estimator Bayes):** unit terjual tidak mungkin melebihi stok, dan rasio terjual/stok tersebar merata,
sehingga dihitung sebaran stok dengan syarat stok ≥ penjualan hari itu; prediksi = 90% nilai harapan + 10% median (`model_stok.py`).
Bobot 0,10 juga dipilih hanya dari 99 kombinasi lain (anti-overfitting).
Input sama dengan jurnal (penjualan harian). Model dipilih **tanpa melihat data uji P0009** (seleksi di 99 kombinasi lain).

## 1. Split jurnal (147 data uji yang sama persis)
| Model | MAPE ↓ | MAD ↓ | MSE ↓ | R² ↑ |
|---|---|---|---|---|
| Jurnal (Regresi Linear) | 34.67% | 74.77 | 8,608.83 | 0.382 |
| **StokPintar (Model Fisik Stok)** | **34.16%** | **73.61** | **8,368.73** | **0.399** |

## 2. Split waktu (latih 80% hari pertama, uji 20% hari terakhir)
| Model | MAPE ↓ | MAD ↓ | MSE ↓ | R² ↑ |
|---|---|---|---|---|
| Jurnal (Regresi Linear) | 46.55% | 89.12 | 10,947.41 | 0.361 |
| **StokPintar (Model Fisik Stok)** | **44.37%** | **85.74** | **10,350.60** | **0.396** |

## 3. Rata-rata 30 split acak lain
| Model | MAPE ↓ | MAD ↓ | MSE ↓ | R² ↑ |
|---|---|---|---|---|
| Jurnal (Regresi Linear) | 48.01% | 86.98 | 10,910.16 | 0.327 |
| **StokPintar (Model Fisik Stok)** | **46.42%** | **85.59** | **10,644.57** | **0.344** |

StokPintar lebih baik di: MAPE 29/30, MAD 30/30,
MSE 29/30, R² 29/30.

## 4. 99 kombinasi produk × toko lain (protokol jurnal)
| Model | MAPE ↓ | MAD ↓ | MSE ↓ | R² ↑ |
|---|---|---|---|---|
| Jurnal (Regresi Linear) | 48.98% | 86.19 | 11,007.29 | 0.338 |
| **StokPintar (Model Fisik Stok)** | **47.34%** | **85.16** | **10,885.95** | **0.345** |

StokPintar lebih baik di: MAPE 82/99, MAD 85/99,
MSE 68/99, R² 68/99.

## Catatan
- Dataset ini sintetis: Inventory Level acak 50–500 tanpa pola waktu, sehingga batas maksimal R² untuk model apa pun ≈ 0,40.
  Selisih antar model karena itu kecil, tetapi StokPintar konsisten lebih baik.
- Jurnal memilih P0009 karena "memberikan akurasi prediksi terbaik" (peringkat 1 dari 100 kombinasi);
  dengan split acak lain MAPE regresi linear naik ke ±48%.
- Koefisien musim dan promo pada regresi linear berganti tanda secara acak antar produk (50/50), sehingga tidak bermakna.
