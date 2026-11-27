"""
StokPintar - Aplikasi web prediksi penjualan & rekomendasi stok berbasis Machine Learning.
Jalankan:  python app.py   lalu buka http://127.0.0.1:5000
"""
import math
import os
import sqlite3
import threading
import time
from datetime import datetime

import pandas as pd
from flask import Flask, flash, jsonify, redirect, render_template, request, url_for

import model as ml

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "penjualan.db")
ALERT_INTERVAL_MINUTES = int(os.environ.get("ALERT_INTERVAL_MINUTES", "60"))

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-ganti-ini")


# ----------------------------------------------------------------- database
def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def query(sql, args=(), one=False):
    conn = get_db()
    try:
        rows = conn.execute(sql, args).fetchall()
    finally:
        conn.close()
    if one:
        return rows[0] if rows else None
    return rows


def execute(sql, args=(), many=False):
    conn = get_db()
    try:
        cur = conn.executemany(sql, args) if many else conn.execute(sql, args)
        conn.commit()
        return cur.rowcount if many else cur.lastrowid
    finally:
        conn.close()


def init_db():
    conn = get_db()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS sales(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            product TEXT NOT NULL,
            quantity REAL NOT NULL,
            price REAL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_sales ON sales(product, date);
        CREATE TABLE IF NOT EXISTS stock(
            product TEXT PRIMARY KEY,
            current_stock REAL NOT NULL DEFAULT 0,
            min_stock REAL NOT NULL DEFAULT 0,
            lead_time INTEGER NOT NULL DEFAULT 3,
            updated_at TEXT
        );
        CREATE TABLE IF NOT EXISTS alerts(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            product TEXT,
            level TEXT,
            title TEXT,
            message TEXT,
            key TEXT UNIQUE,
            is_read INTEGER DEFAULT 0
        );
        """
    )
    conn.commit()
    conn.close()


def sales_df(product=None):
    conn = get_db()
    try:
        sql = "SELECT id, date, product, quantity, price FROM sales"
        params = ()
        if product:
            sql += " WHERE product = ?"
            params = (product,)
        df = pd.read_sql_query(sql + " ORDER BY date", conn, params=params)
    finally:
        conn.close()
    df["date"] = pd.to_datetime(df["date"])
    return df


def all_products():
    rows = query("SELECT product FROM sales UNION SELECT product FROM stock ORDER BY product")
    return [r["product"] for r in rows]


def stock_map():
    return {r["product"]: dict(r) for r in query("SELECT * FROM stock")}


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


# ------------------------------------------------------------------- alerts
def add_alert(product, level, title, message, key):
    try:
        execute(
            "INSERT INTO alerts(created_at, product, level, title, message, key) VALUES (?,?,?,?,?,?)",
            (now_str(), product, level, title, message, key),
        )
        return True
    except sqlite3.IntegrityError:  # alert yang sama sudah pernah dibuat
        return False


def check_alerts():
    """Cek otomatis: stok di bawah minimum, prediksi stok habis, dan anomali penjualan."""
    created = 0
    stocks = stock_map()
    for product in all_products():
        df = sales_df(product)
        if df.empty:
            continue
        series = ml.daily_series(df)
        last = series.index[-1]
        last_s = last.strftime("%Y-%m-%d")

        # 1) Anomali penjualan hari terakhir dibanding 30 hari sebelumnya
        if len(series) >= 15:
            hist = series.iloc[-31:-1]
            mu, sd, v = hist.mean(), hist.std(), series.iloc[-1]
            if sd > 0 and v > mu + 2 * sd:
                created += add_alert(product, "info", f"Lonjakan penjualan: {product}",
                                     f"Penjualan {last_s} = {v:.0f} unit, jauh di atas rata-rata ({mu:.1f}/hari).",
                                     f"spike|{product}|{last_s}")
            elif sd > 0 and v < mu - 2 * sd:
                created += add_alert(product, "warning", f"Penjualan turun drastis: {product}",
                                     f"Penjualan {last_s} = {v:.0f} unit, jauh di bawah rata-rata ({mu:.1f}/hari).",
                                     f"drop|{product}|{last_s}")

        st = stocks.get(product)
        if not st:
            continue
        cur = float(st["current_stock"])

        # 2) Stok di bawah batas minimum
        if cur <= st["min_stock"]:
            created += add_alert(product, "warning", f"Stok menipis: {product}",
                                 f"Stok saat ini {cur:.0f} unit, di bawah batas minimum {st['min_stock']:.0f}.",
                                 f"min|{product}|{last_s}|{cur:.0f}")

        # 3) Prediksi ML: stok habis dalam (lead time + 7) hari
        if len(series) >= ml.MIN_DAYS:
            horizon = int(st["lead_time"]) + 7
            mdl, metrics = ml.train_and_evaluate(series)
            target = last + pd.Timedelta(days=1)
            rec = ml.recommend(series, mdl, metrics, target, horizon, cur)
            so = rec["stockout_date"]
            if so is not None:
                days_left = (so - last).days
                level = "danger" if days_left <= int(st["lead_time"]) + 1 else "warning"
                created += add_alert(
                    product, level, f"Stok diprediksi habis: {product}",
                    f"Stok {cur:.0f} unit diperkirakan habis {so.strftime('%d-%m-%Y')} "
                    f"({days_left} hari lagi). Disarankan pesan ±{rec['order_qty']} unit "
                    f"(lead time {st['lead_time']} hari).",
                    f"stockout|{product}|{last_s}|{cur:.0f}")
    return created


def safe_check_alerts():
    try:
        return check_alerts()
    except Exception:
        app.logger.exception("Gagal mengecek alert")
        return 0


def check_alerts_async():
    threading.Thread(target=safe_check_alerts, daemon=True).start()


def alert_worker():
    while True:
        n = safe_check_alerts()
        app.logger.info("Pengecekan alert otomatis selesai: %s alert baru", n)
        time.sleep(ALERT_INTERVAL_MINUTES * 60)


# ------------------------------------------------------------------ filters
@app.template_filter("num")
def fmt_num(v, d=0):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    s = f"{v:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


@app.template_filter("rp_short")
def fmt_rp_short(v):
    """Rupiah ringkas: 148.056.000 -> 'Rp 148,1 jt'."""
    if v is None:
        return "-"
    for limit, suffix in ((1e12, "T"), (1e9, "M"), (1e6, "jt"), (1e3, "rb")):
        if abs(v) >= limit:
            return f"Rp {fmt_num(v / limit, 1)} {suffix}"
    return f"Rp {fmt_num(v)}"


@app.template_filter("tgl")
def fmt_date(v):
    if v is None:
        return "-"
    return f"{ml.HARI[v.weekday()]}, {v.strftime('%d-%m-%Y')}"


@app.context_processor
def inject_globals():
    row = query("SELECT COUNT(*) AS n FROM alerts WHERE is_read = 0", one=True)
    return {"unread_alerts": row["n"] if row else 0}


# ---------------------------------------------------------------- dashboard
@app.route("/")
def dashboard():
    df = sales_df()
    stocks = stock_map()
    summary = {"products": len(all_products()), "records": len(df), "qty30": 0, "rev30": 0, "last_date": None}
    chart = {"labels": [], "values": []}
    stock_rows = []
    if not df.empty:
        last = df["date"].max()
        last30 = df[df["date"] > last - pd.Timedelta(days=30)]
        summary.update(qty30=float(last30["quantity"].sum()),
                       rev30=float((last30["quantity"] * last30["price"]).sum()),
                       last_date=last)
        s = ml.daily_series(df).iloc[-90:]
        chart = {"labels": [d.strftime("%Y-%m-%d") for d in s.index], "values": [float(v) for v in s.values]}

        for p in all_products():
            pdf = df[df["product"] == p]
            avg = float(ml.daily_series(pdf).iloc[-14:].mean()) if not pdf.empty else 0
            st = stocks.get(p)
            cover = st["current_stock"] / avg if st and avg > 0 else None
            if not st:
                status = ("secondary", "Stok belum diatur")
            elif st["current_stock"] <= st["min_stock"] or (cover is not None and cover < st["lead_time"] + 2):
                status = ("danger", "Kritis")
            elif cover is not None and cover < 14:
                status = ("warning", "Waspada")
            else:
                status = ("success", "Aman")
            stock_rows.append({"product": p, "stock": st["current_stock"] if st else None,
                               "avg": avg, "cover": cover, "status": status})
    alerts = query("SELECT * FROM alerts ORDER BY id DESC LIMIT 5")
    return render_template("dashboard.html", summary=summary, chart=chart,
                           stock_rows=stock_rows, alerts=alerts)


# --------------------------------------------------------------- input data
@app.route("/input", methods=["GET", "POST"])
def input_data():
    if request.method == "POST":
        try:
            d = datetime.strptime(request.form["date"], "%Y-%m-%d").strftime("%Y-%m-%d")
            product = request.form["product"].strip()
            qty = float(request.form["quantity"])
            price = float(request.form.get("price") or 0)
            if not product or qty < 0 or price < 0:
                raise ValueError
        except (KeyError, ValueError):
            flash("Data tidak valid. Periksa tanggal, nama produk, dan jumlah.", "danger")
            return redirect(url_for("input_data"))
        execute("INSERT INTO sales(date, product, quantity, price) VALUES (?,?,?,?)", (d, product, qty, price))
        if request.form.get("reduce_stock"):
            execute("UPDATE stock SET current_stock = MAX(current_stock - ?, 0), updated_at = ? WHERE product = ?",
                    (qty, now_str(), product))
        flash(f"Penjualan {product} ({qty:g} unit, {d}) berhasil disimpan.", "success")
        check_alerts_async()
        return redirect(url_for("input_data"))

    records = query("SELECT * FROM sales ORDER BY date DESC, id DESC LIMIT 100")
    total = query("SELECT COUNT(*) AS n FROM sales", one=True)["n"]
    return render_template("input.html", records=records, total=total, products=all_products(),
                           stocks=list(stock_map().values()), today=datetime.now().strftime("%Y-%m-%d"))


@app.route("/input/upload", methods=["POST"])
def upload_csv():
    f = request.files.get("file")
    if not f or not f.filename:
        flash("Pilih file CSV terlebih dahulu.", "warning")
        return redirect(url_for("input_data"))
    try:
        raw = pd.read_csv(f, sep=None, engine="python")
    except Exception as e:
        flash(f"Gagal membaca CSV: {e}", "danger")
        return redirect(url_for("input_data"))

    raw.columns = [str(c).strip().lower() for c in raw.columns]
    aliases = {
        "date": ["tanggal", "date", "tgl"],
        "product": ["produk", "product", "nama_produk", "barang", "item"],
        "quantity": ["jumlah", "quantity", "qty", "terjual", "penjualan"],
        "price": ["harga", "price", "harga_satuan"],
    }
    col = {k: next((n for n in names if n in raw.columns), None) for k, names in aliases.items()}
    if not col["date"] or not col["quantity"]:
        flash("CSV wajib punya kolom 'tanggal' dan 'jumlah' (opsional: 'produk', 'harga').", "danger")
        return redirect(url_for("input_data"))

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(raw[col["date"]], errors="coerce", dayfirst=True)
    if col["product"]:
        out["product"] = raw[col["product"]].astype(str).str.strip()
    else:
        out["product"] = (request.form.get("default_product") or "Produk Utama").strip()
    out["quantity"] = pd.to_numeric(raw[col["quantity"]], errors="coerce")
    out["price"] = pd.to_numeric(raw[col["price"]], errors="coerce").fillna(0) if col["price"] else 0.0
    before = len(out)
    out = out.dropna(subset=["date", "quantity"])
    out = out[(out["quantity"] >= 0) & (out["product"] != "")]

    rows = [(r.date.strftime("%Y-%m-%d"), r.product, float(r.quantity), float(r.price))
            for r in out.itertuples(index=False)]
    if rows:
        execute("INSERT INTO sales(date, product, quantity, price) VALUES (?,?,?,?)", rows, many=True)
    skipped = before - len(rows)
    flash(f"{len(rows)} baris berhasil diimpor" + (f", {skipped} baris dilewati (tidak valid)." if skipped else "."),
          "success" if rows else "warning")
    check_alerts_async()
    return redirect(url_for("input_data"))


def seed_sample():
    rows, stocks = ml.generate_sample()
    execute("DELETE FROM sales")
    execute("DELETE FROM stock")
    execute("DELETE FROM alerts")
    execute("INSERT INTO sales(date, product, quantity, price) VALUES (?,?,?,?)", rows, many=True)
    execute("INSERT INTO stock(product, current_stock, min_stock, lead_time, updated_at) VALUES (?,?,?,?,?)",
            [s + (now_str(),) for s in stocks], many=True)
    return len(rows), len(stocks)


@app.route("/input/sample", methods=["POST"])
def load_sample():
    n_rows, n_products = seed_sample()
    flash(f"Data contoh dimuat: {n_rows} transaksi untuk {n_products} produk (1 tahun).", "success")
    check_alerts_async()
    return redirect(url_for("input_data"))


@app.route("/input/delete/<int:sale_id>", methods=["POST"])
def delete_sale(sale_id):
    execute("DELETE FROM sales WHERE id = ?", (sale_id,))
    flash("Data penjualan dihapus.", "info")
    return redirect(url_for("input_data"))


@app.route("/input/clear", methods=["POST"])
def clear_sales():
    execute("DELETE FROM sales")
    flash("Semua data penjualan dihapus.", "info")
    return redirect(url_for("input_data"))


@app.route("/stok", methods=["POST"])
def update_stock():
    try:
        product = request.form["product"].strip()
        cur = float(request.form["current_stock"])
        mn = float(request.form.get("min_stock") or 0)
        lt = int(request.form.get("lead_time") or 3)
        if not product or cur < 0 or mn < 0 or lt < 0:
            raise ValueError
    except (KeyError, ValueError):
        flash("Data stok tidak valid.", "danger")
        return redirect(url_for("input_data"))
    execute(
        """INSERT INTO stock(product, current_stock, min_stock, lead_time, updated_at) VALUES (?,?,?,?,?)
           ON CONFLICT(product) DO UPDATE SET current_stock = excluded.current_stock,
           min_stock = excluded.min_stock, lead_time = excluded.lead_time, updated_at = excluded.updated_at""",
        (product, cur, mn, lt, now_str()),
    )
    flash(f"Stok {product} diperbarui menjadi {cur:g} unit.", "success")
    check_alerts_async()
    return redirect(url_for("input_data") + "#stok")


# ---------------------------------------------------------------- prediksi
@app.route("/prediksi", methods=["GET", "POST"])
def predict():
    products = all_products()
    stocks = stock_map()
    df_all = sales_df()
    default_date = (df_all["date"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d") if not df_all.empty \
        else datetime.now().strftime("%Y-%m-%d")
    form = {"product": products[0] if products else "", "target_date": default_date,
            "coverage": "7", "service": "1.65", "current_stock": ""}
    result = None

    if request.method == "POST":
        form.update(request.form.to_dict())
        product = form["product"]
        try:
            target = pd.Timestamp(datetime.strptime(form["target_date"], "%Y-%m-%d"))
            coverage = min(max(int(form.get("coverage") or 7), 1), 90)
            z = float(form.get("service") or 1.65)
            cur = float(form["current_stock"]) if form.get("current_stock", "") != "" else None
        except ValueError:
            flash("Input prediksi tidak valid.", "danger")
            return render_template("prediksi.html", products=products, stocks=stocks, form=form, result=None)

        series = ml.daily_series(sales_df(product)) if product else pd.Series(dtype=float)
        if len(series) < ml.MIN_DAYS:
            flash(f"Data {product or 'produk'} kurang. Minimal {ml.MIN_DAYS} hari data penjualan.", "warning")
        elif target > series.index[-1] + pd.Timedelta(days=365):
            flash("Tanggal prediksi maksimal 1 tahun setelah data terakhir.", "warning")
        else:
            model, metrics = ml.train_and_evaluate(series)
            rec = ml.recommend(series, model, metrics, target, coverage, cur, z)
            last = series.index[-1]

            # data grafik: 60 hari histori + prediksi
            start_hist = min(last - pd.Timedelta(days=59), target - pd.Timedelta(days=14))
            hist = series[series.index >= start_hist]
            fc = rec["forecast"]
            idx = hist.index.union(fc.index)
            chart = {
                "labels": [d.strftime("%Y-%m-%d") for d in idx],
                "actual": [float(hist[d]) if d in hist.index else None for d in idx],
                "pred": [round(float(fc[d]), 2) if d in fc.index and d > last else None for d in idx],
                "window": [round(float(fc[d]), 2) if d in fc.index and target <= d <= rec["window_end"] else None
                           for d in idx],
            }
            table = [{"date": d, "pred": float(v)} for d, v in rec["window"].items()]
            result = {"product": product, "rec": rec, "metrics": metrics, "chart": chart,
                      "table": table, "cur": cur, "z": z,
                      "service": {1.28: "90%", 1.65: "95%", 2.33: "99%"}.get(z, f"z={z}")}

            so = rec["stockout_date"]
            if so is not None and so <= rec["window_end"]:
                add_alert(product, "danger", f"Stok diprediksi habis: {product}",
                          f"Berdasarkan prediksi, stok {cur:.0f} unit akan habis {so.strftime('%d-%m-%Y')}. "
                          f"Rekomendasi pesan {rec['order_qty']} unit sebelum {target.strftime('%d-%m-%Y')}.",
                          f"pred|{product}|{target.date()}|{cur:.0f}")

    return render_template("prediksi.html", products=products, stocks=stocks, form=form, result=result)


# -------------------------------------------------------------------- tren
@app.route("/tren")
def trend():
    product = request.args.get("product", "")
    period = request.args.get("period", "harian")
    start = request.args.get("start", "")
    end = request.args.get("end", "")
    products = all_products()
    df = sales_df(product or None)
    if start:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end:
        df = df[df["date"] <= pd.Timestamp(end)]
    ctx = {"products": products, "product": product, "period": period, "start": start, "end": end, "data": None}
    if df.empty:
        return render_template("tren.html", **ctx)

    series = ml.daily_series(df)
    rule = {"harian": "D", "mingguan": "W", "bulanan": "MS"}.get(period, "D")
    agg = series.resample(rule).sum()
    ma_win = {"harian": 7, "mingguan": 4, "bulanan": 3}.get(period, 7)
    ma = agg.rolling(ma_win, min_periods=1).mean()
    fmt = "%Y-%m" if period == "bulanan" else "%Y-%m-%d"

    dow = series.groupby(series.index.dayofweek).mean().reindex(range(7), fill_value=0)
    last30, prev30 = series.iloc[-30:].sum(), series.iloc[-60:-30].sum()
    growth = (last30 - prev30) / prev30 * 100 if len(series) >= 60 and prev30 > 0 else None

    df = df.assign(revenue=df["quantity"] * df["price"])
    ranking = (df.groupby("product").agg(qty=("quantity", "sum"), revenue=("revenue", "sum"))
               .sort_values("qty", ascending=False).reset_index())

    rows = [{"label": d.strftime(fmt), "qty": float(v), "ma": float(m)}
            for d, v, m in zip(agg.index, agg.values, ma.values)][::-1]
    ctx["data"] = {
        "labels": [d.strftime(fmt) for d in agg.index],
        "qty_values": [float(v) for v in agg.values],
        "ma":[round(float(v), 2) for v in ma.values],
        "ma_win": ma_win,
        "dow_labels": ml.HARI,
        "dow_values": [round(float(v), 2) for v in dow.values],
        "best_dow": ml.HARI[int(dow.values.argmax())],
        "total": float(series.sum()),
        "avg": float(series.mean()),
        "peak_date": series.idxmax(),
        "peak_val": float(series.max()),
        "growth": growth,
        "revenue": float(df["revenue"].sum()),
        "ranking": ranking.to_dict("records"),
        "rows": rows,
        "first": series.index[0],
        "last": series.index[-1],
    }
    return render_template("tren.html", **ctx)


# ------------------------------------------------------------------ alerts
@app.route("/alerts")
def alerts_page():
    alerts = query("SELECT * FROM alerts ORDER BY id DESC LIMIT 200")
    return render_template("alerts.html", alerts=alerts, interval=ALERT_INTERVAL_MINUTES)


@app.route("/alerts/check", methods=["POST"])
def alerts_check():
    n = safe_check_alerts()
    flash(f"Pengecekan selesai: {n} alert baru." if n else "Pengecekan selesai: tidak ada alert baru.",
          "success" if n else "info")
    return redirect(url_for("alerts_page"))


@app.route("/alerts/read-all", methods=["POST"])
def alerts_read_all():
    execute("UPDATE alerts SET is_read = 1")
    return redirect(url_for("alerts_page"))


@app.route("/alerts/clear", methods=["POST"])
def alerts_clear():
    execute("DELETE FROM alerts")
    return redirect(url_for("alerts_page"))


@app.route("/api/alerts/unread")
def api_unread():
    rows = query("SELECT id, created_at, product, level, title, message FROM alerts "
                 "WHERE is_read = 0 ORDER BY id DESC LIMIT 20")
    return jsonify({"count": len(rows), "alerts": [dict(r) for r in rows]})


@app.route("/api/alerts/<int:alert_id>/read", methods=["POST"])
def api_read(alert_id):
    execute("UPDATE alerts SET is_read = 1 WHERE id = ?", (alert_id,))
    return jsonify({"ok": True})


_worker_started = False


def start_alert_worker():
    global _worker_started
    if not _worker_started:
        _worker_started = True
        threading.Thread(target=alert_worker, daemon=True).start()


init_db()

# Di server online (Render): isi data contoh otomatis kalau database masih kosong,
# lalu jalankan pengecekan alert otomatis.
if os.environ.get("AUTO_SAMPLE") == "1" and query("SELECT COUNT(*) AS n FROM sales", one=True)["n"] == 0:
    seed_sample()
if os.environ.get("RUN_ALERT_WORKER") == "1":
    start_alert_worker()

if __name__ == "__main__":
    start_alert_worker()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
