"""
Modul Machine Learning untuk prediksi penjualan & rekomendasi stok.

Metode (model hybrid):
  1. Linear Regression  -> menangkap TREN jangka panjang (naik/turun).
  2. Random Forest      -> menangkap POLA MUSIMAN dari sisa (residual) tren:
                           hari dalam minggu, akhir pekan, tanggal gajian,
                           bulan, dan musim tahunan.
  Prediksi akhir = tren + pola musiman (tidak boleh negatif).

Evaluasi: 20% data terakhir dipakai sebagai data uji (time-series split),
lalu model dilatih ulang dengan seluruh data untuk prediksi.
"""
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MIN_DAYS = 14  # minimal jumlah hari data agar model bisa dilatih
HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]


def daily_series(df):
    """Ubah data transaksi menjadi deret harian (hari tanpa penjualan = 0)."""
    s = df.groupby("date")["quantity"].sum().sort_index()
    idx = pd.date_range(s.index.min(), s.index.max(), freq="D")
    return s.reindex(idx, fill_value=0.0).astype(float)


class SalesForecaster:
    def __init__(self):
        self.trend = LinearRegression()
        self.rf = RandomForestRegressor(
            n_estimators=150, min_samples_leaf=2, random_state=42, n_jobs=-1
        )
        self.t0 = None

    @staticmethod
    def _features(dates):
        d = pd.DatetimeIndex(dates)
        dow = np.asarray(d.dayofweek)
        day = np.asarray(d.day)
        doy = np.asarray(d.dayofyear)
        return pd.DataFrame(
            {
                "hari_minggu": dow,
                "akhir_pekan": (dow >= 5).astype(int),
                "tanggal": day,
                "gajian": ((day >= 25) | (day <= 3)).astype(int),
                "bulan": np.asarray(d.month),
                "musim_sin": np.sin(2 * np.pi * doy / 365.25),
                "musim_cos": np.cos(2 * np.pi * doy / 365.25),
            }
        )

    def _t(self, dates):
        days = np.asarray((pd.DatetimeIndex(dates) - self.t0).days, dtype=float)
        return days.reshape(-1, 1)

    def fit(self, series):
        self.t0 = series.index[0]
        y = series.values.astype(float)
        t = self._t(series.index)
        self.trend.fit(t, y)
        residual = y - self.trend.predict(t)
        self.rf.fit(self._features(series.index), residual)
        return self

    def predict(self, dates):
        dates = pd.DatetimeIndex(dates)
        pred = self.trend.predict(self._t(dates)) + self.rf.predict(self._features(dates))
        return np.clip(pred, 0, None)


def train_and_evaluate(series):
    """Latih model, hitung akurasi pada data uji, lalu latih ulang dengan semua data."""
    n = len(series)
    test_n = max(7, int(n * 0.2))
    train, test = series.iloc[:-test_n], series.iloc[-test_n:]

    m = SalesForecaster().fit(train)
    pred = m.predict(test.index)
    err = test.values - pred

    mae = float(mean_absolute_error(test.values, pred))
    rmse = float(math.sqrt(mean_squared_error(test.values, pred)))
    r2 = float(r2_score(test.values, pred)) if test.var() > 0 else None
    mean_actual = float(test.mean())
    accuracy = max(0.0, 1 - mae / mean_actual) * 100 if mean_actual > 0 else None
    sigma = float(np.std(err, ddof=1)) if len(err) > 1 else rmse

    final = SalesForecaster().fit(series)
    metrics = {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "accuracy": accuracy,
        "sigma": sigma,
        "train_days": len(train),
        "test_days": test_n,
        "slope": float(final.trend.coef_[0]),  # perubahan unit/hari
        "test_dates": [d.strftime("%Y-%m-%d") for d in test.index],
        "test_actual": [float(v) for v in test.values],
        "test_pred": [round(float(v), 2) for v in pred],
    }
    return final, metrics


def stockout_date(future_forecast, current_stock):
    """Tanggal pertama ketika total prediksi penjualan melebihi stok."""
    cum = future_forecast.cumsum()
    hit = cum[cum > current_stock]
    return hit.index[0] if len(hit) else None


def recommend(series, model, metrics, target, coverage=7, current_stock=None, z=1.65):
    """
    Rekomendasi stok untuk tanggal target.
      - demand       : total prediksi penjualan selama `coverage` hari mulai tanggal target
      - safety stock : z * sigma_error * sqrt(coverage)  (z=1.65 -> service level 95%)
      - level stok   : demand + safety stock
      - order        : level stok - perkiraan sisa stok pada tanggal target
    """
    last = series.index[-1]
    target = pd.Timestamp(target).normalize()
    end = target + pd.Timedelta(days=coverage - 1)
    start = min(last + pd.Timedelta(days=1), target)
    dates = pd.date_range(start, end, freq="D")
    fc = pd.Series(model.predict(dates), index=dates)

    window = fc[fc.index >= target]
    demand = float(window.sum())
    safety = float(z * metrics["sigma"] * math.sqrt(coverage))
    level = int(math.ceil(demand + safety))
    pre_demand = float(fc[(fc.index > last) & (fc.index < target)].sum())

    res = {
        "last_date": last,
        "target_date": target,
        "window_end": end,
        "coverage": coverage,
        "pred_on_target": float(fc.loc[target]),
        "demand": demand,
        "safety": safety,
        "recommended_level": level,
        "pre_demand": pre_demand,
        "forecast": fc,
        "window": window,
        "projected": None,
        "order_qty": level,
        "stockout_date": None,
    }
    if current_stock is not None:
        projected = current_stock - pre_demand
        res["projected"] = projected
        res["order_qty"] = max(0, int(math.ceil(level - max(projected, 0))))
        res["stockout_date"] = stockout_date(fc[fc.index > last], current_stock)
    return res


def generate_sample(days=365, end=None, seed=42):
    """Data contoh 1 tahun: tren, pola mingguan, efek gajian, musim + noise."""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(end) if end else pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    dates = pd.date_range(end=end, periods=days, freq="D")
    dow = np.asarray(dates.dayofweek)
    day = np.asarray(dates.day)
    doy = np.asarray(dates.dayofyear)
    weekly = np.array([0.9, 0.85, 0.9, 0.95, 1.1, 1.3, 1.25])
    t = np.arange(days)

    # nama, rata-rata harian awal, tren/hari, harga, stok saat ini
    specs = [
        ("Beras 5kg", 40, 0.03, 68000, 300),
        ("Minyak Goreng 1L", 60, 0.05, 18000, 200),
        ("Gula Pasir 1kg", 30, -0.01, 16000, 250),
    ]
    rows, stocks = [], []
    for name, base, slope, price, stock in specs:
        lam = (base + slope * t) * weekly[dow] * (1 + 0.15 * np.sin(2 * np.pi * doy / 365.25))
        lam = lam * np.where((day >= 25) | (day <= 3), 1.15, 1.0)
        qty = rng.poisson(np.clip(lam, 0.1, None))
        rows += [(d.strftime("%Y-%m-%d"), name, float(q), float(price)) for d, q in zip(dates, qty)]
        stocks.append((name, float(stock), float(base * 3), 3))
    return rows, stocks
