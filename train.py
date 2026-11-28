"""
Training model StokPintar dengan DATA PENJUALAN ASLI.

Dataset : Online Retail — UCI Machine Learning Repository (Chen, 2015), lisensi CC BY 4.0
          https://archive.ics.uci.edu/dataset/352/online+retail
          541.909 transaksi asli toko online di Inggris, 01-12-2010 s/d 09-12-2011.

Jalankan:
    python train.py "path/ke/online_retail.csv"      (CSV hasil konversi dari Online Retail.xlsx)

Output:
    docs/data/penjualan_online_retail.csv   data harian 4 produk (format website: tanggal,produk,jumlah,harga)
    docs/model/trained_model.json           model terlatih (dipakai website, dibaca oleh docs/ml.js)
    models/trained_model.pkl                model terlatih scikit-learn (joblib)
    laporan/training_report.md              laporan training + metrik
    laporan/*.png                           grafik aktual vs prediksi per produk
"""
import json
import math
import os
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from model import SalesForecaster, daily_series  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
GBP_TO_IDR = 20000          # asumsi kurs untuk menampilkan harga dalam Rupiah
CLIP_PERCENTILE = 99        # outlier pembelian grosir besar dipotong di persentil 99
LEAF_GRID = [1, 2, 3, 5, 8]  # kandidat hyperparameter min_samples_leaf Random Forest

PRODUCTS = {  # StockCode: nama tampilan (Indonesia)
    "85123A": "Tempat Lilin Hati Putih",
    "85099B": "Tas Jumbo Merah Retrospot",
    "84879": "Hiasan Burung Warna-warni",
    "22423": "Rak Kue 3 Tingkat",
}


def metrics(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    err = actual - pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(math.sqrt(np.mean(err ** 2)))
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    r2 = float(1 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else None
    mean = float(actual.mean())
    acc = max(0.0, 1 - mae / mean) * 100 if mean > 0 else None
    return {"mae": mae, "rmse": rmse, "r2": r2, "accuracy": acc,
            "sigma": float(np.std(err, ddof=1)) if len(err) > 1 else rmse}


def weekly_metrics(actual, pred):
    """Akurasi total per blok 7 hari — relevan untuk rekomendasi stok (stok untuk 7 hari)."""
    k = len(actual) // 7 * 7
    a = np.asarray(actual[-k:], float).reshape(-1, 7).sum(axis=1)
    p = np.asarray(pred[-k:], float).reshape(-1, 7).sum(axis=1)
    mae = float(np.mean(np.abs(a - p)))
    return {"mae": mae, "accuracy": max(0.0, 1 - mae / a.mean()) * 100 if a.mean() > 0 else None, "weeks": len(a)}


def seasonal_naive(series, test_index, weeks=4):
    """Baseline: rata-rata penjualan hari yang sama pada 4 minggu sebelumnya."""
    out = []
    for d in test_index:
        vals = [series.get(d - pd.Timedelta(days=7 * k), np.nan) for k in range(1, weeks + 1)]
        vals = [v for v in vals if not np.isnan(v)]
        out.append(np.mean(vals) if vals else 0.0)
    return np.array(out)


def fit(series, leaf):
    m = SalesForecaster()
    m.rf.set_params(min_samples_leaf=leaf, n_estimators=100, random_state=42)
    return m.fit(series)


def export_tree(est):
    t = est.tree_
    feat = t.feature.tolist()
    thr = t.threshold.tolist()
    val = t.value[:, 0, 0].tolist()
    left, right = t.children_left.tolist(), t.children_right.tolist()
    # format ringkas: f = fitur (-1 = daun), t = threshold (atau nilai prediksi untuk daun)
    return {
        "f": feat,
        "t": [round(val[i], 4) if feat[i] < 0 else round(thr[i], 6) for i in range(len(feat))],
        "l": left,
        "r": right,
    }


def main(csv_path):
    raw = pd.read_csv(csv_path, dtype={"InvoiceNo": str, "StockCode": str})
    df = raw[~raw["InvoiceNo"].str.startswith("C") & (raw["Quantity"] > 0) & (raw["UnitPrice"] > 0)].copy()
    df = df[df["StockCode"].isin(PRODUCTS)]
    df["date"] = pd.to_datetime(df["InvoiceDate"]).dt.normalize()

    for d in ("docs/data", "docs/model", "models", "laporan"):
        os.makedirs(os.path.join(BASE, d), exist_ok=True)

    rows, exported, sk_models, report = [], {}, {}, []
    for code, name in PRODUCTS.items():
        p = df[df["StockCode"] == code]
        price_idr = round(float(p["UnitPrice"].median()) * GBP_TO_IDR, -2)
        daily = daily_series(p.rename(columns={"Quantity": "quantity"})[["date", "quantity"]])
        cap = float(np.percentile(daily[daily > 0], CLIP_PERCENTILE))
        n_clipped = int((daily > cap).sum())
        series = daily.clip(upper=round(cap)).round().astype(float)

        # ---- pembagian data: 80% latih, 20% uji (berurutan waktu, tidak diacak)
        n = len(series)
        test_n = max(7, int(n * 0.2))
        train, test = series.iloc[:-test_n], series.iloc[-test_n:]

        # ---- tuning min_samples_leaf: validasi = 20% terakhir dari data latih
        val_n = max(7, int(len(train) * 0.2))
        tr2, val = train.iloc[:-val_n], train.iloc[-val_n:]
        grid = {}
        for leaf in LEAF_GRID:
            grid[leaf] = metrics(val.values, fit(tr2, leaf).predict(val.index))["mae"]
        best_leaf = min(grid, key=grid.get)

        # ---- evaluasi akhir pada data uji
        m_eval = fit(train, best_leaf)
        pred = m_eval.predict(test.index)
        met = metrics(test.values, pred)
        base_pred = seasonal_naive(series, test.index)
        base = metrics(test.values, base_pred)
        wk, wk_base = weekly_metrics(test.values, pred), weekly_metrics(test.values, base_pred)
        improvement = (1 - met["mae"] / base["mae"]) * 100 if base["mae"] > 0 else None

        # ---- model final: dilatih dengan seluruh data
        final = fit(series, best_leaf)
        sk_models[name] = final

        exported[name] = {
            "stock_code": code,
            "original_name": p["Description"].mode().iloc[0].strip(),
            "t0": series.index[0].strftime("%Y-%m-%d"),
            "intercept": float(final.trend.intercept_),
            "coef": float(final.trend.coef_[0]),
            "min_samples_leaf": best_leaf,
            "trees": [export_tree(e) for e in final.rf.estimators_],
            "series": {"start": series.index[0].strftime("%Y-%m-%d"), "length": n, "sum": float(series.sum())},
            "metrics": {
                **met,
                "trainDays": len(train), "testDays": test_n, "slope": float(final.trend.coef_[0]),
                "testDates": [d.strftime("%Y-%m-%d") for d in test.index],
                "testActual": [float(v) for v in test.values],
                "testPred": [round(float(v), 2) for v in pred],
                "baseline": base, "improvement": improvement, "grid": grid,
                "weekly": wk, "weeklyBaseline": wk_base,
            },
        }
        rows += [(d.strftime("%Y-%m-%d"), name, int(v), price_idr) for d, v in series.items() if v > 0]

        # ---- grafik aktual vs prediksi
        fig, ax = plt.subplots(figsize=(10, 3.6))
        ax.plot(test.index, test.values, color="#64748b", lw=1.6, label="Aktual (data uji)")
        ax.plot(test.index, pred, color="#2563eb", lw=1.8, label="Prediksi model")
        ax.set_title(f"{name} — data uji {test.index[0]:%d-%m-%Y} s/d {test.index[-1]:%d-%m-%Y}")
        ax.set_ylabel("Unit terjual / hari")
        ax.legend(loc="upper left")
        ax.grid(alpha=.3)
        fig.tight_layout()
        img = f"laporan/{code}.png"
        fig.savefig(os.path.join(BASE, img), dpi=110)
        plt.close(fig)

        report.append((name, exported[name]["original_name"], code, n, len(train), test_n, best_leaf, grid, wk, wk_base,
                       met, base, improvement, n_clipped, cap, price_idr, img))
        print(f"{name:28s} leaf={best_leaf} akurasi={met['accuracy']:.1f}% MAE={met['mae']:.2f} "
              f"R2={met['r2']:.3f} | baseline MAE={base['mae']:.2f} | lebih baik {improvement:.1f}% | akurasi 7-hari={wk['accuracy']:.1f}% (baseline {wk_base['accuracy']:.1f}%)")

    # ---- simpan output
    pd.DataFrame(rows, columns=["tanggal", "produk", "jumlah", "harga"]).sort_values(["tanggal", "produk"]).to_csv(
        os.path.join(BASE, "docs/data/penjualan_online_retail.csv"), index=False)
    trained_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    meta = {"dataset": "Online Retail — UCI Machine Learning Repository (CC BY 4.0)",
            "url": "https://archive.ics.uci.edu/dataset/352/online+retail",
            "trained_at": trained_at, "algorithm": "Linear Regression (tren) + Random Forest Regressor 100 pohon (pola musiman)",
            "gbp_to_idr": GBP_TO_IDR, "clip_percentile": CLIP_PERCENTILE}
    with open(os.path.join(BASE, "docs/model/trained_model.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "products": exported}, f, separators=(",", ":"))
    joblib.dump({"meta": meta, "models": sk_models}, os.path.join(BASE, "models/trained_model.pkl"), compress=3)

    # ---- laporan markdown
    pct = lambda v: "-" if v is None else f"{v:.1f}%"  # noqa: E731
    num = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
    L = [
        "# Laporan Training Model — StokPintar", "",
        f"Dilatih: **{trained_at}**  ",
        f"Dataset: **{meta['dataset']}** — {meta['url']}  ",
        "Data asli 541.909 transaksi toko online (Inggris), 01-12-2010 s/d 09-12-2011.  ",
        f"Algoritma: **{meta['algorithm']}**", "",
        "## Ringkasan hasil (data uji = 20% data terakhir)", "",
        "| Produk | Akurasi harian | MAE | RMSE | R² | MAE baseline* | Lebih baik dari baseline | Akurasi total 7 hari (model / baseline) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (name, orig, code, n, ntr, nte, leaf, grid, wk, wkb, met, base, imp, nclip, cap, price, img) in report:
        L.append(f"| {name} | {pct(met['accuracy'])} | {num(met['mae'])} | {num(met['rmse'])} | {num(met['r2'], 3)} | "
                 f"{num(base['mae'])} | {pct(imp)} | {pct(wk['accuracy'])} / {pct(wkb['accuracy'])} |")
    L += ["", "\\* Baseline = rata-rata penjualan pada hari yang sama di 4 minggu sebelumnya (seasonal naive).",
          "Akurasi = 1 − MAE / rata-rata penjualan aktual.", "",
          "## Tahapan", "",
          "1. **Pembersihan data**: buang transaksi batal (InvoiceNo diawali 'C'), jumlah ≤ 0, dan harga ≤ 0.",
          "2. **Pemilihan produk**: 4 produk yang paling konsisten terjual (terjual di ≥ 300 dari 305 hari buka).",
          "3. **Agregasi harian**: total unit terjual per hari; hari tanpa penjualan (termasuk Sabtu — toko tutup) = 0.",
          f"4. **Penanganan outlier**: penjualan harian di atas persentil {CLIP_PERCENTILE} (pesanan grosir besar) dipotong ke nilai persentil tersebut.",
          "5. **Fitur**: hari dalam minggu, akhir pekan, tanggal, periode awal/akhir bulan, bulan, musim tahunan (sin/cos), dan indeks waktu (tren).",
          "6. **Pembagian data**: 80% awal = data latih, 20% akhir = data uji (time-series split, tidak diacak).",
          f"7. **Tuning hyperparameter**: `min_samples_leaf` ∈ {LEAF_GRID} dipilih dengan validasi pada 20% terakhir data latih (MAE terkecil).",
          "8. **Evaluasi** pada data uji, dibandingkan dengan baseline.",
          "9. **Model final** dilatih ulang dengan 100% data lalu disimpan ke `docs/model/trained_model.json` (website) dan `models/trained_model.pkl` (Python).",
          "", "## Detail per produk", ""]
    for (name, orig, code, n, ntr, nte, leaf, grid, wk, wkb, met, base, imp, nclip, cap, price, img) in report:
        L += [f"### {name}", "",
              f"- Nama asli: `{orig}` (StockCode {code})",
              f"- Jumlah hari: {n} (latih {ntr}, uji {nte}); harga median ≈ Rp {price:,.0f}".replace(",", "."),
              f"- Outlier dipotong: {nclip} hari (batas {cap:.0f} unit/hari)",
              f"- Tuning `min_samples_leaf` (MAE validasi): " + ", ".join(f"{k}→{v:.2f}" for k, v in grid.items()) + f" → **dipilih {leaf}**",
              f"- Akurasi {pct(met['accuracy'])}, MAE {num(met['mae'])}, RMSE {num(met['rmse'])}, R² {num(met['r2'], 3)}",
              f"- Baseline MAE {num(base['mae'])} → model **{pct(imp)} lebih baik**",
              f"- Akurasi total per 7 hari ({wk['weeks']} minggu uji): model **{pct(wk['accuracy'])}**, baseline {pct(wkb['accuracy'])}", "",
              f"![{name}]({img.split('/', 1)[1]})", ""]
    with open(os.path.join(BASE, "laporan/training_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    size = os.path.getsize(os.path.join(BASE, "docs/model/trained_model.json")) / 1e6
    print(f"\nSelesai. trained_model.json = {size:.2f} MB, {len(rows)} baris data harian.")


if __name__ == "__main__":
    main(sys.argv[1])
