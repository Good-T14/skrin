"""
Technical screener for the IDX universe (no Streamlit code in here, so it is easy to test).

Flow:  download_universe()  ->  stock_prices table (about 2 years of daily bars per stock)
       build_snapshot()     ->  one row of indicators per stock, stored in table `snapshot`
       apply_filters()      ->  filter the snapshot instantly (presets or custom filters)
"""
import logging
import time

import numpy as np
import pandas as pd

import data

logging.getLogger("yfinance").setLevel(logging.CRITICAL)   # bulk scans would otherwise flood the logs

PERIODS = {"Q": "Quarterly", "Y": "Yearly", "M": "Monthly", "W": "Weekly"}
SNAP_VERSION = 7   # bump when snapshot columns change (old snapshots are rebuilt from stored prices)
BUILD = "2026-12-28.1"
MIN_BARS = 30
OHLC = ["Open", "High", "Low", "Close", "AdjClose", "Volume"]


# ===================================================================== download
def _normalize(raw):
    df = raw.rename(columns={"Adj Close": "AdjClose"}).copy()
    if "Close" not in df:
        return pd.DataFrame()
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    df = df.dropna(subset=["Close"])
    for c in ("Open", "High", "Low"):
        df[c] = df[c].fillna(df["Close"]) if c in df else df["Close"]
    df["AdjClose"] = df["AdjClose"].fillna(df["Close"]) if "AdjClose" in df else df["Close"]
    df["Volume"] = df["Volume"].fillna(0) if "Volume" in df else 0
    return df[OHLC]


def _split(raw, batch):
    """yf.download result -> {symbol: normalized frame}, whatever the column layout."""
    out = {}
    if raw is None or raw.empty:
        return out
    if isinstance(raw.columns, pd.MultiIndex):
        lv0 = set(raw.columns.get_level_values(0))
        if "Close" in lv0 and not (lv0 & set(batch)):
            raw = raw.swaplevel(axis=1)
        for t in batch:
            if t in set(raw.columns.get_level_values(0)):
                df = _normalize(raw[t])
                if not df.empty:
                    out[t] = df
    else:
        df = _normalize(raw)
        if not df.empty:
            out[batch[0]] = df
    return out


def _has_deep(conn, s):
    """True once `years` of history (or the full history, via the chart) is stored for the stock."""
    return conn.execute("SELECT 1 FROM meta WHERE key IN (?, ?) LIMIT 1", (f"deep:{s}", f"full:{s}")).fetchone() is not None


def _yf_chunk(conn, chunk, years, deep):
    import yfinance as yf
    lasts = {s: data._last_date(conn, s) for s in chunk}
    have = [s for s in chunk if lasts[s] and s not in deep]
    new = [s for s in chunk if s in deep or not lasts[s]]
    frames = {}
    kw = dict(interval="1d", auto_adjust=False, group_by="ticker", progress=False, threads=True)
    if new:
        frames.update(_split(yf.download(new, period=f"{years}y", **kw), new))
    if have:
        start = (pd.Timestamp(min(lasts[s] for s in have)) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        frames.update(_split(yf.download(have, start=start, **kw), have))
    return frames


def download_universe(db, symbols, demo=False, progress=None, batch=40, fresh_hours=6, years=3):
    """Download ~3 years of daily bars for many stocks, `batch` at a time (3 years are needed for the
    yearly VWAP of two years ago). Stocks that only have a shorter history get a one-time deeper fetch.
    Resumable: stocks fetched within `fresh_hours` are skipped, and every batch is saved as it
    arrives, so an interrupted scan keeps its progress. Stocks that fail are retried once in
    small batches (Yahoo often rate-limits big requests). Returns a stats dict."""
    conn = data.connect(db)
    now = time.time()
    todo = []
    try:
        for s in symbols:
            r = conn.execute("SELECT value FROM meta WHERE key=?", (f"fetched:{s}",)).fetchone()
            if r and now - float(r[0]) < fresh_hours * 3600 and data._last_date(conn, s) and _has_deep(conn, s):
                continue
            todo.append(s)
        stats = {"requested": len(symbols), "skipped_fresh": len(symbols) - len(todo), "ok": 0, "failed": []}
        total = max(1, len(todo))

        def process(chunk):
            deep = {s for s in chunk if not _has_deep(conn, s)}
            try:
                if demo:
                    since = (pd.Timestamp.today() - pd.Timedelta(days=365 * years)).strftime("%Y-%m-%d")
                    frames = {s: data._fake(s, since) for s in chunk}
                else:
                    frames = _yf_chunk(conn, chunk, years, deep)
            except Exception:  # noqa: BLE001  (rate limit / network)
                frames = {}
            for s, df in frames.items():
                data._upsert(conn, s, df)
                conn.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (f"fetched:{s}", str(time.time())))
                if s in deep:
                    conn.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (f"deep:{s}", "1"))
                stats["ok"] += 1
            conn.commit()
            return [s for s in chunk if s not in frames]

        failed = []
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            failed += process(chunk)
            if progress:
                done = min(len(todo), i + len(chunk))
                progress(done / total * (0.9 if not demo else 1.0), f"Downloading prices... {done} of {len(todo)} stocks")
            if not demo:
                time.sleep(0.4)
        if failed and not demo:
            retry, failed = failed, []
            for i in range(0, len(retry), 10):
                time.sleep(1.5)
                failed += process(retry[i:i + 10])
                if progress:
                    progress(0.9 + 0.1 * min(1.0, (i + 10) / len(retry)), f"Retrying {len(retry)} stocks that failed...")
        stats["failed"] = failed
        return stats
    finally:
        conn.close()


# =================================================================== indicators
def _period_key(idx, per):
    if per == "Y":
        return np.asarray(idx.year)
    if per == "Q":
        return np.asarray(idx.year) * 4 + (np.asarray(idx.month) - 1) // 3
    if per == "M":
        return np.asarray(idx.year) * 12 + np.asarray(idx.month) - 1
    return (np.asarray((idx - pd.Timestamp("1970-01-01")).days) + 3) // 7  # weeks starting Monday


PERIOD_TOL = {"Y": 10, "Q": 10, "M": 6, "W": 3}     # a period counts as complete if data starts within N days of its start


def _period_start(ts, per):
    if per == "Y":
        return pd.Timestamp(ts.year, 1, 1)
    if per == "Q":
        return pd.Timestamp(ts.year, 3 * ((ts.month - 1) // 3) + 1, 1)
    if per == "M":
        return pd.Timestamp(ts.year, ts.month, 1)
    return (ts - pd.Timedelta(days=ts.weekday())).normalize()


def vwap_bands(d, per):
    """Anchored VWAP that restarts every `per` period, and its volume-weighted std-dev.
    Same maths as the chart: source = (H+L+C)/3."""
    tp = (d["high"] + d["low"] + d["close"]) / 3
    w = d["volume"].astype(float)
    if w.sum() <= 0:                      # feed without volume: weight bars equally
        w = pd.Series(1.0, index=d.index)
    key = pd.Series(_period_key(d.index, per), index=d.index)
    cv = w.groupby(key).cumsum()
    cpv = (w * tp).groupby(key).cumsum()
    cpv2 = (w * tp * tp).groupby(key).cumsum()
    cv = cv.where(cv > 0)
    vwap = cpv / cv
    sd = np.sqrt((cpv2 / cv - vwap ** 2).clip(lower=0))
    return vwap, sd


def _bars_since(cond, limit):
    a = np.asarray(cond, dtype=bool)[-limit:]
    idx = np.flatnonzero(a)
    return float(len(a) - 1 - idx[-1]) if len(idx) else np.nan


def compute_row(d):
    """All indicators for one stock (d: DataFrame with open/high/low/close/volume)."""
    c, h, l, v = d["close"], d["high"], d["low"], d["volume"].astype(float)
    n, last = len(d), float(d["close"].iloc[-1])
    r = {"last_date": d.index[-1], "bars": n, "close": last, "volume": float(v.iloc[-1])}

    def chg(k):
        prev = float(c.iloc[-1 - k]) if n > k else np.nan
        return (last / prev - 1) * 100 if prev and prev > 0 else np.nan
    r.update(chg_1d=chg(1), chg_5d=chg(5), chg_1m=chg(21), chg_3m=chg(63), chg_6m=chg(126))

    av = v.rolling(20).mean()
    r["avg_vol20"] = float(av.iloc[-1]) if pd.notna(av.iloc[-1]) else np.nan
    r["rvol"] = float(v.iloc[-1] / av.iloc[-1]) if av.iloc[-1] and av.iloc[-1] > 0 else np.nan
    r["value20_bn"] = float((c * v).rolling(20).mean().iloc[-1] / 1e9)

    sma = {k: c.rolling(k).mean() for k in (20, 50, 200)}
    for k, s in sma.items():
        r[f"sma{k}"] = float(s.iloc[-1]) if pd.notna(s.iloc[-1]) else np.nan
        r[f"vs_sma{k}"] = (last / s.iloc[-1] - 1) * 100 if pd.notna(s.iloc[-1]) else np.nan
    diff = sma[50] - sma[200]
    r["ma_up"] = np.nan if pd.isna(diff.iloc[-1]) else float(diff.iloc[-1] > 0)
    r["gc_days"] = _bars_since((diff > 0) & (diff.shift(1) <= 0), 60)
    r["dc_days"] = _bars_since((diff < 0) & (diff.shift(1) >= 0), 60)

    dlt = c.diff()
    au = dlt.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    ad = (-dlt.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100 - 100 / (1 + au / ad)
    r["rsi"] = float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else np.nan

    # --- absorption features for the last 5 bars (b0 = latest) and RSI for the last 21 bars
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    body = ((c - d["open"]).abs() / atr).replace([np.inf, -np.inf], np.nan)
    arv = (v / v.shift(1).rolling(20).mean()).replace([np.inf, -np.inf], np.nan)
    aup, adn = (c >= d["open"]).astype(float), (c <= d["open"]).astype(float)
    apc = (c.shift(1) / c.shift(11) - 1) * 100            # price move into the bar (previous 10 bars)

    def at(series, i):
        return float(series.iloc[-1 - i]) if n > i and pd.notna(series.iloc[-1 - i]) else np.nan
    for i in range(5):
        r[f"arv_b{i}"], r[f"abd_b{i}"] = at(arv, i), at(body, i)
        r[f"aup_b{i}"], r[f"adn_b{i}"], r[f"apc_b{i}"] = at(aup, i), at(adn, i), at(apc, i)
    for j in range(21):
        r[f"rsi_b{j}"] = at(rsi, j)

    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    r["macd_hist"] = float(hist.iloc[-1])
    r["mu_days"] = _bars_since((hist > 0) & (hist.shift(1) <= 0), 20)
    r["md_days"] = _bars_since((hist < 0) & (hist.shift(1) >= 0), 20)

    sd20 = c.rolling(20).std(ddof=0)
    width = (4 * sd20) / sma[20]
    wv = width.dropna().iloc[-120:]
    r["bb_rank"] = float((wv <= wv.iloc[-1]).mean() * 100) if len(wv) >= 30 else np.nan

    if n >= 120:
        hi, lo = float(h.iloc[-252:].max()), float(l.iloc[-252:].min())
        r["from_hi"] = (last / hi - 1) * 100
        r["from_lo"] = (last / lo - 1) * 100
        prior = h.shift(1).rolling(252, min_periods=120).max()
        r["hi_days"] = _bars_since(c >= prior, 20)
    else:
        r.update(from_hi=np.nan, from_lo=np.nan, hi_days=np.nan)

    for per in PERIODS:
        vw, sd = vwap_bands(d, per)
        lv, ls = vw.iloc[-1], sd.iloc[-1]
        ok = pd.notna(lv) and lv > 0
        r[f"vwap_{per}"] = float(lv) if ok else np.nan
        r[f"vd_{per}"] = (last / lv - 1) * 100 if ok else np.nan
        r[f"z_{per}"] = (last - lv) / ls if ok and pd.notna(ls) and ls > 0 else np.nan
        key = _period_key(d.index, per)
        r[f"nb_{per}"] = int((key == key[-1]).sum())          # trading days since the VWAP last restarted
        # final VWAP of the previous period and of the one before it ("historical VWAP"), and whether price crossed
        # through that fixed level since the current period began
        kser = pd.Series(key, index=d.index)
        last_vw = vw.groupby(kser).last()
        first_dt = pd.Series(d.index, index=d.index).groupby(kser).first()
        in_cur, prev_c = (key == key[-1]), c.shift(1)
        for k in (1, 2):
            lvl, fd = last_vw.get(key[-1] - k, np.nan), first_dt.get(key[-1] - k, pd.NaT)
            good = pd.notna(lvl) and lvl > 0 and pd.notna(fd) and (fd - _period_start(fd, per)).days <= PERIOD_TOL[per]
            r[f"hv{k}_{per}"] = float(lvl) if good else np.nan
            r[f"hvd{k}_{per}"] = (last / lvl - 1) * 100 if good else np.nan
            r[f"hxu{k}_{per}"] = _bars_since((c > lvl) & (prev_c <= lvl) & in_cur, 20) if good else np.nan
            r[f"hxd{k}_{per}"] = _bars_since((c < lvl) & (prev_c >= lvl) & in_cur, 20) if good else np.nan
        pv = vw.shift(1)
        prev_above, prev_below = (c.shift(1) > pv), (c.shift(1) < pv)
        r[f"xu_{per}"] = _bars_since((c > vw) & ~prev_above & pv.notna(), 20)
        r[f"xd_{per}"] = _bars_since((c < vw) & ~prev_below & pv.notna(), 20)
        valid = sd > 0
        for k in (1, 2, 3):                                     # +-k sigma bands: price level now, and recent touches
            has = ok and pd.notna(ls)
            r[f"bl{k}_{per}"] = float(lv - k * ls) if has else np.nan
            r[f"bu{k}_{per}"] = float(lv + k * ls) if has else np.nan
            r[f"tl{k}_{per}"] = _bars_since(valid & (l <= vw - k * sd), 20)   # low pierced the -k sigma band
            r[f"tu{k}_{per}"] = _bars_since(valid & (h >= vw + k * sd), 20)   # high pierced the +k sigma band
            both = valid & valid.shift(1, fill_value=False) & (kser == kser.shift(1))
            for tag, band in (("l", vw - k * sd), ("u", vw + k * sd)):
                pb = band.shift(1)
                r[f"cxu_{tag}{k}_{per}"] = _bars_since((c > band) & (prev_c <= pb) & both, 20)
                r[f"cxd_{tag}{k}_{per}"] = _bars_since((c < band) & (prev_c >= pb) & both, 20)
    r.update(_pivot_columns(d))
    for i in range(52):
        r[f"cl_b{i}"] = at(c, i)
    supports = {"d20": l.shift(1).rolling(20).min(), "d60": l.shift(1).rolling(60).min()}
    for tag, P in (("pw", "W"), ("pm", "M")):              # previous week / month low
        ks = pd.Series(_period_key(d.index, P), index=d.index)
        supports[tag] = ks.map(l.groupby(ks).min().shift(1))
    wick = (np.minimum(d["open"], c) - l) / (h - l).replace(0, np.nan)
    for i in range(5):
        r[f"wick_b{i}"], r[f"lo_b{i}"] = at(wick, i), at(l, i)
    for tag, level in supports.items():                    # swept = traded below support, closed back above
        hit = level.where((l < level) & (c > level))
        for i in range(5):
            r[f"sw_{tag}_b{i}"] = at(hit, i)
    for P in ("Q", "M"):                                   # volume profile: current and previous period
        key = _period_key(d.index, P)
        for pre, k in (("vp", key[-1]), ("pvp", key[-1] - 1)):
            r.update(zip((f"{pre}{P}_poc", f"{pre}{P}_vah", f"{pre}{P}_val"), _profile(d[key == k])))
    return r


# ================================================================== snapshot
def _load_prices(db, days=1200):
    conn = data.connect(db)
    try:
        mx = conn.execute("SELECT MAX(date) FROM stock_prices").fetchone()[0]
        if not mx:
            return pd.DataFrame()
        since = (pd.Timestamp(mx) - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
        return pd.read_sql(
            "SELECT symbol, date, open, high, low, close, volume FROM stock_prices "
            "WHERE date >= ? ORDER BY symbol, date", conn, params=(since,), parse_dates=["date"])
    finally:
        conn.close()


def build_snapshot(db, progress=None):
    px = _load_prices(db)
    if px.empty:
        return pd.DataFrame()
    names = dict(data.universe(db))
    rows, groups = [], px.groupby("symbol")
    total = max(1, groups.ngroups)
    for i, (sym, g) in enumerate(groups):
        d = g.set_index("date")[["open", "high", "low", "close", "volume"]].dropna(subset=["close", "high", "low"])
        d["open"] = d["open"].fillna(d["close"])
        if len(d) < MIN_BARS:
            continue
        r = compute_row(d)
        r.update(symbol=sym, name=names.get(sym, ""))
        rows.append(r)
        if progress and i % 20 == 0:
            progress(i / total, f"Calculating indicators... {i} of {total}")
    snap = pd.DataFrame(rows)
    if snap.empty:
        return snap
    snap["stale_days"] = (snap["last_date"].max() - snap["last_date"]).dt.days
    save_snapshot(db, snap)
    return snap


def save_snapshot(db, snap):
    conn = data.connect(db)
    try:
        out = snap.assign(last_date=snap["last_date"].dt.strftime("%Y-%m-%d"))
        out.to_sql("snapshot", conn, if_exists="replace", index=False)
        conn.execute("INSERT OR REPLACE INTO meta VALUES ('snapshot_at', ?)", (str(time.time()),))
        conn.execute("INSERT OR REPLACE INTO meta VALUES ('snapshot_ver', ?)", (str(SNAP_VERSION),))
        conn.commit()
    finally:
        conn.close()


def snapshot_info(db):
    conn = data.connect(db)
    try:
        row = conn.execute("SELECT value FROM meta WHERE key='snapshot_at'").fetchone()
        vr = conn.execute("SELECT value FROM meta WHERE key='snapshot_ver'").fetchone()
        try:
            n, last = conn.execute("SELECT COUNT(*), MAX(last_date) FROM snapshot").fetchone()
        except Exception:  # noqa: BLE001
            n, last = 0, None
    finally:
        conn.close()
    return {"at": float(row[0]) if row else None, "n": n, "last": last, "ver": int(vr[0]) if vr else 1}


def load_snapshot(db):
    conn = data.connect(db)
    try:
        df = pd.read_sql("SELECT * FROM snapshot", conn, parse_dates=["last_date"])
    except Exception:  # noqa: BLE001
        return pd.DataFrame()
    finally:
        conn.close()
    for c in df.columns:                      # a column that is NaN for every stock comes back from SQLite as None
        if c not in ("symbol", "name", "last_date"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# ===================================================================== filters
FILTER_DEFAULTS = dict(
    min_value_bn=1.0, min_price=50, active_days=7,
    sma20="any", sma50="any", sma200="any",
    ma_state="any", ma_cross="any", ma_cross_days=10,
    rsi=(0, 100), macd="any", macd_days=5, chg_1m=(-50, 100),
    rvol_min=0.0, hi_within=100, hi_days=0, squeeze=False,
    vwap_period="Q", vwap_pos="any", vwap_days=5,
)

VWAP_POS = {
    "any": "Any position",
    "above": "Above VWAP",
    "below": "Below VWAP",
    "above_u1": "Above the +1σ band",
    "above_u2": "Above the +2σ band",
    "below_l1": "Below the −1σ band",
    "below_l2": "Below the −2σ band",
    "inside": "Inside the ±1σ bands",
    "cross_up": "Just crossed above VWAP",
    "cross_dn": "Just crossed below VWAP",
}
MACD_OPTS = {"any": "Any", "hist_pos": "Histogram above zero", "hist_neg": "Histogram below zero",
             "bull_cross": "Bullish cross (recent)", "bear_cross": "Bearish cross (recent)"}
SMA_OPTS = {"any": "Any", "above": "Price above", "below": "Price below"}
MA_STATE = {"any": "Any", "up": "SMA 50 above SMA 200", "down": "SMA 50 below SMA 200"}
MA_CROSS = {"any": "Any", "golden": "Golden cross (50 up through 200)", "death": "Death cross (50 down through 200)"}

PRESETS = {
    "Momentum above VWAP": ("Price is above the +1σ band of the quarterly VWAP and above its 50-day average: buyers have been in control since the start of the quarter.",
                            dict(vwap_period="Q", vwap_pos="above_u1", sma50="above", rvol_min=1.0)),
    "VWAP reclaim": ("Price just crossed back above the quarterly VWAP on above-average volume.",
                     dict(vwap_period="Q", vwap_pos="cross_up", vwap_days=5, rvol_min=1.2)),
    "Stretched below VWAP": ("Price is 2σ or more below the yearly VWAP and RSI is weak: possible oversold bounce candidates (or falling knives, so check the chart).",
                             dict(vwap_period="Y", vwap_pos="below_l2", rsi=(0, 40))),
    "Stretched above VWAP": ("Price is 2σ or more above the yearly VWAP: extended, watch for pullbacks.",
                             dict(vwap_period="Y", vwap_pos="above_u2")),
    "Uptrend pullback": ("Long-term uptrend (above SMA 200, SMA 50 above SMA 200) that has dipped below its 20-day average with a cooled-off RSI.",
                         dict(sma200="above", ma_state="up", sma20="below", rsi=(35, 55))),
    "Golden cross": ("The 50-day average crossed up through the 200-day average in the last 10 days.",
                     dict(ma_cross="golden", ma_cross_days=10)),
    "52-week high breakout": ("Closed at a new 52-week high within the last 5 days on above-average volume.",
                              dict(hi_days=5, rvol_min=1.5)),
    "Volume spike": ("Today's volume is at least 2.5 times the 20-day average.",
                     dict(rvol_min=2.5)),
    "Oversold + MACD turn": ("RSI is low and the MACD histogram just turned positive: momentum may be turning up.",
                             dict(rsi=(0, 35), macd="bull_cross", macd_days=5)),
    "Bollinger squeeze": ("Volatility is unusually low versus the last 6 months (Bollinger bands very narrow) in a stock above its SMA 200: a bigger move may be coming.",
                          dict(squeeze=True, sma200="above")),
}


def apply_filters(df, f):
    """Returns (mask, parts) where parts = [(label, mask_of_that_filter_alone), ...]."""
    f = {**FILTER_DEFAULTS, **f}
    parts = []

    def add(cond, label):
        parts.append((label, cond.fillna(False).astype(bool)))

    if f["active_days"] is not None:
        add(df["stale_days"] <= f["active_days"], f"Traded in the last {f['active_days']} days")
    if f["min_value_bn"]:
        add(df["value20_bn"] >= f["min_value_bn"], f"Avg traded value ≥ Rp {f['min_value_bn']:g} bn/day")
    if f["min_price"]:
        add(df["close"] >= f["min_price"], f"Price ≥ Rp {f['min_price']:g}")
    for k in (20, 50, 200):
        if f[f"sma{k}"] != "any":
            up = f[f"sma{k}"] == "above"
            add(df[f"vs_sma{k}"] > 0 if up else df[f"vs_sma{k}"] < 0, f"Price {'above' if up else 'below'} SMA {k}")
    if f["ma_state"] != "any":
        up = f["ma_state"] == "up"
        add(df["ma_up"] == (1.0 if up else 0.0), "SMA 50 above SMA 200" if up else "SMA 50 below SMA 200")
    if f["ma_cross"] != "any":
        col = "gc_days" if f["ma_cross"] == "golden" else "dc_days"
        add(df[col] <= f["ma_cross_days"], f"{'Golden' if f['ma_cross'] == 'golden' else 'Death'} cross in last {f['ma_cross_days']} days")
    lo, hi = f["rsi"]
    if lo > 0 or hi < 100:
        add((df["rsi"] >= lo) & (df["rsi"] <= hi), f"RSI between {lo} and {hi}")
    if f["macd"] != "any":
        m = f["macd"]
        cond = {"hist_pos": df["macd_hist"] > 0, "hist_neg": df["macd_hist"] < 0,
                "bull_cross": df["mu_days"] <= f["macd_days"], "bear_cross": df["md_days"] <= f["macd_days"]}[m]
        extra = f" (last {f['macd_days']} days)" if "cross" in m else ""
        add(cond, f"MACD: {MACD_OPTS[m].lower()}{extra}")
    lo, hi = f["chg_1m"]
    if lo > -50 or hi < 100:
        c = pd.Series(True, index=df.index)
        if lo > -50:
            c &= df["chg_1m"] >= lo
        if hi < 100:
            c &= df["chg_1m"] <= hi
        add(c, f"1-month change {lo if lo > -50 else '…'}% to {hi if hi < 100 else '…'}%")
    if f["rvol_min"]:
        add(df["rvol"] >= f["rvol_min"], f"Relative volume ≥ {f['rvol_min']:g}×")
    if f["hi_within"] < 100:
        add(df["from_hi"] >= -f["hi_within"], f"Within {f['hi_within']}% of 52-week high")
    if f["hi_days"]:
        add(df["hi_days"] <= f["hi_days"], f"New 52-week high in last {f['hi_days']} days")
    if f["squeeze"]:
        add(df["bb_rank"] <= 20, "Bollinger squeeze")
    P = f["vwap_period"]
    pos = f["vwap_pos"]
    if pos != "any":
        z, vd = df[f"z_{P}"], df[f"vd_{P}"]
        cond = {"above": vd > 0, "below": vd < 0, "above_u1": z >= 1, "above_u2": z >= 2,
                "below_l1": z <= -1, "below_l2": z <= -2, "inside": (z > -1) & (z < 1),
                "cross_up": df[f"xu_{P}"] <= f["vwap_days"], "cross_dn": df[f"xd_{P}"] <= f["vwap_days"]}[pos]
        extra = f" (last {f['vwap_days']} days)" if pos.startswith("cross") else ""
        add(cond, f"{PERIODS[P]} VWAP: {VWAP_POS[pos].lower()}{extra}")
    mask = pd.Series(True, index=df.index)
    for _, m in parts:
        mask &= m
    return mask, parts


# =========================================================== VWAP deviation screen
ZONE_LABELS = ["Below −3σ", "−3σ to −2σ", "−2σ to −1σ", "−1σ to VWAP", "VWAP to +1σ", "+1σ to +2σ", "+2σ to +3σ", "Above +3σ"]


def zone_label(z):
    """Series of z-scores -> text zone (which VWAP band the close sits in)."""
    return pd.cut(z, [-np.inf, -3, -2, -1, 0, 1, 2, 3, np.inf], labels=ZONE_LABELS, right=True).astype(object).fillna("n/a")


VD_DEFAULTS = dict(vd_from="any", vd_trend=10, vd_side="below", vd_q=1, vd_y=0, vd_rule="beyond", vd_days=5, vd_combine="all", vd_minbars=10)
VD_RULES = {
    "beyond": "Closes at or beyond the band",
    "zone": "Closes inside that band zone only",
    "touch": "Touched the band recently (intraday)",
    "bounce": "Touched the band recently, closed back inside",
    "cross_up": "Closed up through the band",
    "cross_down": "Closed down through the band",
}


def _profile(seg, bins=40):
    """(POC, VAH, VAL) of daily bars, volume spread over each bar's range; 70% value area."""
    if len(seg) < 3 or seg["volume"].sum() <= 0:
        return np.nan, np.nan, np.nan
    lo, hi = seg["low"].min(), seg["high"].max()
    step = (hi - lo) / bins or 1.0
    edges = lo + step * np.arange(bins + 1)
    l, h, v = seg["low"].values[:, None], seg["high"].values[:, None], seg["volume"].values.astype(float)
    over = np.clip(np.minimum(h, edges[1:]) - np.maximum(l, edges[:-1]), 0, None)
    flat = (h - l)[:, 0] <= 0
    over[flat, np.clip(((l[flat, 0] - lo) / step).astype(int), 0, bins - 1)] = 1
    tot = (over / over.sum(axis=1, keepdims=True).clip(1e-12) * v[:, None]).sum(axis=0)
    a = z = int(tot.argmax())
    poc, acc = lo + (a + 0.5) * step, tot[a]
    while acc < 0.7 * tot.sum() and (a > 0 or z < bins - 1):
        down, up = (tot[a - 1] if a > 0 else -1), (tot[z + 1] if z < bins - 1 else -1)
        if up >= down:
            z += 1; acc += tot[z]
        else:
            a -= 1; acc += tot[a]
    return poc, lo + (z + 1) * step, lo + a * step


VP_CONDS = {"above_vah": "Above value area", "below_val": "Below value area", "inside": "Inside value area",
            "near_poc": "Near POC", "up_vah": "Crossed up VAH", "up_poc": "Crossed up POC",
            "up_val": "Crossed back up into value (VAL)", "dn_val": "Crossed down VAL"}


def apply_vp(df, P, ref, cond, days=5, tol=2.0):
    pre = ("vp" if ref == "current" else "pvp") + P
    poc, vah, val = df[f"{pre}_poc"], df[f"{pre}_vah"], df[f"{pre}_val"]
    c = df["close"]
    if cond == "above_vah":
        return c > vah
    if cond == "below_val":
        return c < val
    if cond == "inside":
        return (c >= val) & (c <= vah)
    if cond == "near_poc":
        return (c / poc - 1).abs() * 100 <= tol
    level = {"up_vah": vah, "up_poc": poc, "up_val": val, "dn_val": val}[cond]
    sign = -1 if cond == "dn_val" else 1
    hit = pd.Series(False, index=df.index)
    for i in range(days):
        hit |= ((df[f"cl_b{i}"] - level) * sign > 0) & ((df[f"cl_b{i + 1}"] - level) * sign <= 0)
    return hit & ((c - level) * sign > 0)


SUPPORTS = {"d20": "20-day low", "d60": "60-day low", "pw": "Previous week low", "pm": "Previous month low"}


def apply_sweep(df, supports, days=3, wick_min=0.4, rvol_min=1.0):
    """Long (bullish) sweep: a recent bar pierced support, closed back above it with a long lower wick,
    and price is still above that level. The most recent qualifying bar wins."""
    rows = []
    for _, r in df.iterrows():
        found = None
        for i in range(days):
            if not (r[f"wick_b{i}"] >= wick_min and r[f"arv_b{i}"] >= rvol_min):
                continue
            hits = [(s, r[f"sw_{s}_b{i}"]) for s in supports if r["close"] > r[f"sw_{s}_b{i}"]]
            if hits:
                level = min(v for _, v in hits)
                found = dict(ago=i, names=", ".join(SUPPORTS[s] for s, _ in hits), level=level, n=len(hits),
                             depth=(level - r[f"lo_b{i}"]) / level * 100, wick=r[f"wick_b{i}"] * 100, rvol=r[f"arv_b{i}"])
                break
        rows.append(found or {})
    info = pd.DataFrame(rows, index=df.index, columns=["ago", "names", "level", "n", "depth", "wick", "rvol"])
    return info["ago"].notna(), info


def apply_vwap_dev(df, c):
    """VWAP deviation screen on the quarterly / yearly VWAP. c: dict with the vd_* settings.
    Returns (mask, labels)."""
    c = {**VD_DEFAULTS, **c}
    below = c["vd_side"] != "above"
    sgn, sym = (-1.0, "−") if below else (1.0, "+")
    conds, labels = [], []
    for P, k in (("Q", c["vd_q"] or 0), ("Y", c["vd_y"] or 0)):
        if not k:
            continue
        zs = df[f"z_{P}"] * sgn                      # positive = stretched in the chosen direction
        touch = df[f"{'tl' if below else 'tu'}{k}_{P}"] <= c["vd_days"]
        rule = c["vd_rule"]
        if rule == "beyond":
            cond, txt = zs >= k, f"closes at or beyond {sym}{k}σ"
        elif rule == "zone":
            cond = (zs >= k) & (zs < k + 1) if k < 3 else zs >= 3
            txt = f"closes between {sym}{k}σ and {sym}{k + 1}σ" if k < 3 else "closes beyond −3σ" if below else "closes beyond +3σ"
        elif rule in ("cross_up", "cross_down"):
            up = rule == "cross_up"
            b = df[f"cx{'u' if up else 'd'}_{'l' if below else 'u'}{k}_{P}"]
            z = df[f"z_{P}"]
            cond = (b <= c["vd_days"]) & ((z > sgn * k) if up else (z < sgn * k))
            txt = f"closed {'up' if up else 'down'} through {sym}{k}σ in the last {c['vd_days']} days and is still there"
        elif rule == "touch":
            cond, txt = touch, f"{'low' if below else 'high'} touched {sym}{k}σ in the last {c['vd_days']} days"
        else:
            cond, txt = touch & (zs < k), f"touched {sym}{k}σ in the last {c['vd_days']} days and closed back inside"
        if rule in ("touch", "bounce") and c["vd_from"] != "any":
            closes = df[[f"cl_b{i}" for i in range(52)]].to_numpy(float)
            row = np.arange(len(df))
            at_i = np.nan_to_num(df[f"{'tl' if below else 'tu'}{k}_{P}"].to_numpy(float)).astype(int) + 1
            move = closes[row, at_i] - closes[row, np.minimum(at_i + int(c["vd_trend"]), 51)]
            cond = cond & pd.Series(move < 0 if c["vd_from"] == "down" else move > 0, index=df.index)
            txt += f", approached from a {c['vd_from']}trend ({c['vd_trend']}-bar move)"
        cond = cond & (df[f"nb_{P}"] >= c["vd_minbars"])
        conds.append(cond.fillna(False).astype(bool))
        labels.append(f"{PERIODS[P]} VWAP: {txt}")
    if not conds:
        return pd.Series(True, index=df.index), []
    mask = conds[0]
    for m in conds[1:]:
        mask = (mask & m) if c["vd_combine"] != "any" else (mask | m)
    if len(conds) > 1:
        labels.insert(1, "AND" if c["vd_combine"] != "any" else "OR")
    return mask, labels


# ================================================= historical VWAP cross screen
VH_DEFAULTS = dict(vh_q="off", vh_y="off", vh_event="cross_up", vh_days=5, vh_combine="all")
VH_LEVELS = {"off": "Off", "prev": "Previous", "prev2": "2 back", "either": "Either"}
VH_EVENTS = {"cross_up": "Crossed up through", "cross_down": "Crossed down through",
             "above": "Is above", "below": "Is below"}
NOUN = {"Q": "quarter", "Y": "year", "M": "month", "W": "week"}


def apply_vwap_hist(df, c):
    """Price vs the FINAL VWAP of earlier periods (up to 2 periods back).
    A cross counts only if it happened since the current period began.
    Returns (mask, labels, recency) where recency = bars since the qualifying cross (NaN for above/below)."""
    c = {**VH_DEFAULTS, **c}
    conds, labels, recs = [], [], []
    ev, days = c["vh_event"], c["vh_days"]
    for P in ("Q", "Y"):
        sel = c[f"vh_{P.lower()}"]
        ks = {"prev": [1], "prev2": [2], "either": [1, 2]}.get(sel, [])
        if not ks:
            continue
        cond = pd.Series(False, index=df.index)
        rec = pd.Series(np.inf, index=df.index)
        for k in ks:
            if ev == "cross_up":
                b = df[f"hxu{k}_{P}"]
                cond |= (b <= days).fillna(False)
                rec = np.minimum(rec, b.fillna(np.inf))
            elif ev == "cross_down":
                b = df[f"hxd{k}_{P}"]
                cond |= (b <= days).fillna(False)
                rec = np.minimum(rec, b.fillna(np.inf))
            elif ev == "above":
                cond |= (df[f"hvd{k}_{P}"] > 0).fillna(False)
            else:
                cond |= (df[f"hvd{k}_{P}"] < 0).fillna(False)
        which = {1: f"previous {NOUN[P]}'s", 2: f"the {NOUN[P]} before that's"}
        what = " or ".join(which[k] for k in ks)
        tail = f" in the last {days} days" if ev.startswith("cross") else ""
        verb = {"cross_up": "crossed up through", "cross_down": "crossed down through", "above": "is above", "below": "is below"}[ev]
        labels.append(f"Price {verb} {what} VWAP{tail} ({sc_name(P)} anchor)")
        conds.append(cond.astype(bool))
        recs.append(rec.replace(np.inf, np.nan))
    if not conds:
        return pd.Series(True, index=df.index), [], pd.Series(np.nan, index=df.index)
    mask = conds[0]
    for m in conds[1:]:
        mask = (mask & m) if c["vh_combine"] != "any" else (mask | m)
    if len(conds) > 1:
        labels.insert(1, "AND" if c["vh_combine"] != "any" else "OR")
    rec = pd.concat(recs, axis=1).min(axis=1)
    return mask, labels, rec


def sc_name(P):
    return PERIODS[P].lower()


# ============================================================ absorption screen
AB_DEFAULTS = dict(ab_type="seller", ab_rvol=1.5, ab_body=0.35, ab_strict=False, ab_rsi_l=5, ab_rsi_tol=3.0,
                   ab_decel=False, ab_days=2, ab_ctx=False, ab_ctx_pct=3.0)
AB_TYPES = {"seller": "Seller absorption (bullish)", "buyer": "Buyer absorption (bearish)", "either": "Either"}


def apply_absorption(df, c):
    """Absorption = heavy volume + a candle that went nowhere + a flattening RSI.
      Seller absorption: close >= open (or a small candle)   -> sellers were absorbed by buyers
      Buyer absorption : close <= open (or a small candle)   -> buyers were absorbed by sellers
      Flattening RSI   : |RSI now - RSI L bars ago| <= tolerance (optionally: and it was moving more before)
    The signal bar can be any of the last `ab_days` bars. Returns (mask, info DataFrame, labels)."""
    c = {**AB_DEFAULTS, **c}
    L, n, tol = int(c["ab_rsi_l"]), int(c["ab_days"]), float(c["ab_rsi_tol"])
    best = {"seller": pd.Series(np.nan, index=df.index), "buyer": pd.Series(np.nan, index=df.index)}
    for i in reversed(range(n)):                       # oldest first, so the most recent match wins
        small = df[f"abd_b{i}"] <= c["ab_body"]
        heavy = df[f"arv_b{i}"] >= c["ab_rvol"]
        up, dn = df[f"aup_b{i}"] == 1, df[f"adn_b{i}"] == 1
        d1 = (df[f"rsi_b{i}"] - df[f"rsi_b{i + L}"]).abs()
        flat = d1 <= tol
        if c["ab_decel"]:
            flat &= (df[f"rsi_b{i + L}"] - df[f"rsi_b{i + 2 * L}"]).abs() > d1
        seller = heavy & (small if c["ab_strict"] else (up | small)) & flat
        buyer = heavy & (small if c["ab_strict"] else (dn | small)) & flat
        if c["ab_ctx"]:                                  # seller absorption after a fall, buyer absorption after a rise
            seller &= df[f"apc_b{i}"] <= -c["ab_ctx_pct"]
            buyer &= df[f"apc_b{i}"] >= c["ab_ctx_pct"]
        best["seller"] = best["seller"].where(~seller.fillna(False), float(i))
        best["buyer"] = best["buyer"].where(~buyer.fillna(False), float(i))
    want = {"seller": ["seller"], "buyer": ["buyer"], "either": ["seller", "buyer"]}[c["ab_type"]]
    s_bar = best["seller"] if "seller" in want else pd.Series(np.nan, index=df.index)
    b_bar = best["buyer"] if "buyer" in want else pd.Series(np.nan, index=df.index)
    mask = s_bar.notna() | b_bar.notna()
    bar = pd.concat([s_bar, b_bar], axis=1).min(axis=1)
    both = s_bar.notna() & b_bar.notna() & (s_bar == b_bar)
    kind = np.where(both, "Both (small candle)", np.where(s_bar.notna() & (b_bar.isna() | (s_bar <= b_bar)), "Seller absorption", "Buyer absorption"))
    idx = np.nan_to_num(bar.values, nan=0).astype(int)
    rows = np.arange(len(df))

    def pick(prefix):
        return np.column_stack([df[f"{prefix}_b{i}"].values for i in range(5)])[rows, idx]
    rv, bd, up, dn = pick("arv"), pick("abd"), pick("aup"), pick("adn")
    rsi_now = np.column_stack([df[f"rsi_b{i}"].values for i in range(5)])[rows, idx]
    rsi_then = np.column_stack([df[f"rsi_b{i + L}"].values for i in range(5)])[rows, idx]
    candle = np.where(bd <= c["ab_body"], "Small", np.where((up == 1) & (dn == 0), "Green", np.where((dn == 1) & (up == 0), "Red", "Flat")))
    info = pd.DataFrame({"kind": kind, "bar": idx, "rvol": rv, "body": bd, "candle": candle,
                         "rsi": rsi_now, "rsi_chg": rsi_now - rsi_then}, index=df.index)
    side = {"seller": "close ≥ open (or small candle)", "buyer": "close ≤ open (or small candle)",
            "either": "close ≥ open for sellers / close ≤ open for buyers (or a small candle)"}[c["ab_type"]]
    if c["ab_strict"]:
        side = "small candle"
    labels = [f"Volume ≥ {c['ab_rvol']:g}× average", f"Candle: {side} (body ≤ {c['ab_body']:g}× ATR)",
              f"RSI flat: moved ≤ {tol:g} pts over {L} bars" + (" and was moving more before" if c["ab_decel"] else ""),
              f"Signal in the last {n} bar{'s' if n > 1 else ''}"]
    if c["ab_ctx"]:
        labels.append(f"After a move of ≥ {c['ab_ctx_pct']:g}% into the bar")
    return mask, info, labels


# ===================================================================== pivot points
PIVOT_TYPES = {"std": "Standard", "fib": "Fibonacci", "wdy": "Woodie", "cls": "Classic", "cam": "Camarilla", "dm": "DeMark"}
PIVOT_ABBR = {"std": "Std", "fib": "Fib", "wdy": "Wdy", "cls": "Cls", "cam": "Cam", "dm": "DM"}   # priority order = dict order
PIVOT_PERIODS = {"D": "Daily", "W": "Weekly", "M": "Monthly"}
PIVOT_LEVELS = ["P", "R1", "R2", "R3", "S1", "S2", "S3"]


def pivot_levels(kind, O, H, L, C):
    """Pivot levels computed from the previous period's open/high/low/close (scalars or numpy arrays)."""
    O, H, L, C = (np.asarray(x, dtype=float) for x in (O, H, L, C))
    R = H - L
    P = (H + L + C) / 3
    if kind == "fib":
        return dict(P=P, R1=P + 0.382 * R, R2=P + 0.618 * R, R3=P + R, S1=P - 0.382 * R, S2=P - 0.618 * R, S3=P - R)
    if kind == "wdy":
        p = (H + L + 2 * C) / 4
        return dict(P=p, R1=2 * p - L, R2=p + R, R3=H + 2 * (p - L), S1=2 * p - H, S2=p - R, S3=L - 2 * (H - p))
    if kind == "cls":
        return dict(P=P, R1=2 * P - L, R2=P + R, R3=P + 2 * R, R4=P + 3 * R, S1=2 * P - H, S2=P - R, S3=P - 2 * R, S4=P - 3 * R)
    if kind == "cam":
        k = (1.1 / 12, 1.1 / 6, 1.1 / 4, 1.1 / 2)
        out = dict(P=P)
        for i in range(4):
            out[f"R{i + 1}"], out[f"S{i + 1}"] = C + R * k[i], C - R * k[i]
        return out
    if kind == "dm":
        X = np.where(C < O, H + 2 * L + C, np.where(C > O, 2 * H + L + C, H + L + 2 * C))
        return dict(P=X / 4, R1=X / 2 - L, S1=X / 2 - H)
    return dict(P=P, R1=2 * P - L, R2=P + R, R3=H + 2 * (P - L), S1=2 * P - H, S2=P - R, S3=L - 2 * (H - P))   # standard


def _pivot_columns(d):
    """For every pivot type x period (daily / weekly / monthly) x level: the level now, and how many bars ago the close
    crossed up / down through it (the level in force on each bar is the one computed from the previous period)."""
    o, h, l, c = (d[k].values.astype(float) for k in ("open", "high", "low", "close"))
    n = len(c)
    prev_c = np.r_[np.nan, c[:-1]]
    out = {}
    with np.errstate(invalid="ignore"):
        for X in PIVOT_PERIODS:
            key = np.arange(n) if X == "D" else np.asarray(_period_key(d.index, X))
            start = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
            grp = np.repeat(np.arange(len(start)), np.diff(np.r_[start, n]))
            end = np.r_[start[1:] - 1, n - 1]
            O, H, L, C = o[start], np.maximum.reduceat(h, start), np.minimum.reduceat(l, start), c[end]
            for t in PIVOT_TYPES:
                lv = pivot_levels(t, O, H, L, C)
                for name in PIVOT_LEVELS:
                    applied = np.r_[np.nan, lv[name][:-1]][grp] if name in lv else np.full(n, np.nan)
                    prev_l = np.r_[np.nan, applied[:-1]]
                    ok = np.isfinite(applied) & np.isfinite(prev_l)
                    out[f"pv_{t}_{X}_{name}"] = float(applied[-1]) if np.isfinite(applied[-1]) else np.nan
                    out[f"pxu_{t}_{X}_{name}"] = _bars_since(ok & (c > applied) & (prev_c <= prev_l), 20)
                    out[f"pxd_{t}_{X}_{name}"] = _bars_since(ok & (c < applied) & (prev_c >= prev_l), 20)
    return out


PV_DEFAULTS = dict(pv_types=["std", "fib"], pv_period="W", pv_level="P", pv_event="cross_up", pv_days=3,
                   pv_still=True, pv_match="any")
PV_EVENTS = {"cross_up": "Closed above (crossed up)", "cross_down": "Closed below (crossed down)",
             "above": "Is above", "below": "Is below"}


def apply_pivot(df, c):
    """Pivot-point screen. For every selected pivot type the condition is tested on the same level / period;
    Standard and Fibonacci come first in the priority order. Returns (mask, info, labels):
    info has n_match (how many selected types agree), types (their names), recent (bars since the cross)."""
    c = {**PV_DEFAULTS, **c}
    types = [t for t in PIVOT_TYPES if t in (c["pv_types"] or [])] or ["std", "fib"]
    X, lvl, ev, days = c["pv_period"], c["pv_level"], c["pv_event"], int(c["pv_days"])
    close = df["close"]
    oks, recs = {}, {}
    for t in types:
        pv = df[f"pv_{t}_{X}_{lvl}"]
        b = pd.Series(np.nan, index=df.index)
        if ev == "cross_up":
            b = df[f"pxu_{t}_{X}_{lvl}"]
            ok = (b <= days) & ((close > pv) if c["pv_still"] else True)
        elif ev == "cross_down":
            b = df[f"pxd_{t}_{X}_{lvl}"]
            ok = (b <= days) & ((close < pv) if c["pv_still"] else True)
        elif ev == "above":
            ok = close > pv
        else:
            ok = close < pv
        oks[t] = pd.Series(ok, index=df.index).fillna(False).astype(bool)
        recs[t] = b.where(oks[t])
    n_match = sum(oks[t].astype(int) for t in types)
    mask = (n_match == len(types)) if c["pv_match"] == "all" else (n_match >= 1)
    names = [[PIVOT_TYPES[t] for t in types if oks[t].iat[i]] for i in range(len(df))]
    crossed = [" · ".join(f"{PIVOT_ABBR[t]} {int(recs[t].iat[i])}d" for t in types if oks[t].iat[i] and pd.notna(recs[t].iat[i]))
               for i in range(len(df))]
    info = pd.DataFrame({"n_match": n_match.values, "types": [" + ".join(x) for x in names], "crossed": crossed,
                         "recent": pd.concat(list(recs.values()), axis=1).min(axis=1).values}, index=df.index)
    tl = " / ".join(PIVOT_TYPES[t] for t in types)
    what = {"cross_up": f"closed above (crossed up through) the {PIVOT_PERIODS[X].lower()} {lvl}" + (f" in the last {days} days" ),
            "cross_down": f"closed below (crossed down through) the {PIVOT_PERIODS[X].lower()} {lvl} in the last {days} days",
            "above": f"is above the {PIVOT_PERIODS[X].lower()} {lvl}", "below": f"is below the {PIVOT_PERIODS[X].lower()} {lvl}"}[ev]
    labels = [f"Price {what}", f"Pivot types: {tl} ({'all must agree' if c['pv_match'] == 'all' else 'any; stocks confirmed by more types rank first'})"]
    if ev.startswith("cross") and c["pv_still"]:
        labels.append("and still on that side today")
    return mask, info, labels
