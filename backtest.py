"""Backtest of the dashboard's long setups on stored daily bars (no look-ahead)."""
import numpy as np
import pandas as pd
import streamlit as st

import data
import screener as sc

SETUPS = ["Support sweep", "VWAP band reclaim", "Seller absorption", "Closed above pivot", "Crossed up volume profile level"]


def signals(d, c):
    """Boolean Series: True on the bar whose close completes every selected setup and filter."""
    o, h, l, cl, v = d.open, d.high, d.low, d.close, d.volume.astype(float)
    pc = cl.shift(1)
    rvol = v / v.shift(1).rolling(20).mean()
    atr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1).ewm(alpha=1 / 14, adjust=False).mean()
    gain = cl.diff().clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-cl.diff().clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    up = lambda lv: (cl > lv) & (pc <= lv.shift(1))
    key = lambda p: pd.Series(sc._period_key(d.index, p), index=d.index)
    sig = (rvol >= c["rvol"]) & ((cl * v).rolling(20).mean() >= c["min_bn"] * 1e9)

    if "Support sweep" in c["setups"]:
        if c["support"] in ("d20", "d60"):
            sup = l.shift(1).rolling(int(c["support"][1:])).min()
        else:
            k = key("W" if c["support"] == "pw" else "M")
            sup = k.map(l.groupby(k).min().shift(1))
        wick = (np.minimum(o, cl) - l) / (h - l).replace(0, np.nan)
        sig &= (l < sup) & (cl > sup) & (wick >= c["wick"] / 100)
    if "VWAP band reclaim" in c["setups"]:
        vw, sd = sc.vwap_bands(d, c["vwap_per"])
        k = key(c["vwap_per"])
        sig &= up(vw + c["band"] * sd) & (sd.shift(1) > 0) & (k == k.shift(1))
    if "Seller absorption" in c["setups"]:
        body = (cl - o).abs() / atr
        sig &= (rvol >= c["ab_rvol"]) & ((cl >= o) | (body <= 0.35)) & ((rsi - rsi.shift(5)).abs() <= 3)
    if "Closed above pivot" in c["setups"]:
        k = key(c["pv_per"])
        g = d.groupby(k).agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        lv = sc.pivot_levels(c["pv_type"], g.open, g.high, g.low, g.close)[c["pv_level"]]
        sig &= up(k.map(pd.Series(lv, index=g.index).shift(1)))
    if "Crossed up volume profile level" in c["setups"]:
        k = key(c["vp_per"])
        i = ["POC", "VAH", "VAL"].index(c["vp_level"])
        prof = pd.Series({p: sc._profile(seg)[i] for p, seg in d.groupby(k)}).sort_index()
        sig &= up(k.map(prof.shift(1)))
    if c["sma"]:
        sig &= cl > cl.rolling(c["sma"]).mean()
    sig &= rsi <= c["rsi_max"]
    return sig.fillna(False)


def trades_for(sym, d, c):
    """One position at a time. Entry next open; if stop and target share a bar, the stop is assumed first."""
    sig = signals(d, c).to_numpy()
    o, h, l, cl = (d[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    out, free = [], 0
    for i in np.flatnonzero(sig):
        e = i + 1
        if i < free or e >= len(d):
            continue
        entry = o[e] * (1 + c["slip"] / 100)
        stop = l[i] * (1 - c["buffer"] / 100)
        if not o[e] > stop:
            continue
        target = entry + c["rr"] * (entry - stop)
        exit_px = None
        for j in range(e, min(e + c["hold"], len(d))):
            if l[j] <= stop:
                exit_px, why = min(o[j], stop), "stop"
            elif h[j] >= target:
                exit_px, why = max(o[j], target), "target"
            elif j == e + c["hold"] - 1:
                exit_px, why = cl[j], "time"
            if exit_px is not None:
                break
        if exit_px is None:          # still open at the end of the data: not counted
            continue
        pnl = exit_px * (1 - (c["slip"] + c["sell_fee"]) / 100) - entry * (1 + c["buy_fee"] / 100)
        out.append(dict(symbol=data.label(sym), signal=d.index[i].date(), entry_date=d.index[e].date(),
                        exit_date=d.index[j].date(), entry=entry, stop=stop, exit=exit_px, result=why,
                        return_pct=pnl / entry * 100, R=pnl / (entry - stop)))
        free = j
    return out


def stats(t):
    if t.empty:
        return {"Trades": 0}
    win, lossr = t.R[t.R > 0].sum(), -t.R[t.R <= 0].sum()
    eq = t.sort_values("exit_date").R.cumsum()
    return {"Trades": len(t), "Win rate %": round((t.R > 0).mean() * 100, 1), "Avg R": round(t.R.mean(), 3),
            "Avg return %": round(t.return_pct.mean(), 2), "Profit factor": round(win / lossr, 2) if lossr else np.nan,
            "Total R": round(t.R.sum(), 1), "Max drawdown R": round((eq - eq.cummax().clip(lower=0)).min(), 1)}


def render(db, names):
    st.subheader("Backtest")
    with st.form("bt"):
        a, b, m = st.columns(3)
        setups = a.multiselect("Entry setups (all must be true)", SETUPS, default=["Support sweep"])
        codes = a.text_input("Stocks (blank = all downloaded)", placeholder="BBCA, BBRI")
        min_bn = a.number_input("Min. traded value (Rp bn / day)", 0.0, 100.0, 1.0)
        rvol = a.number_input("Min. relative volume", 0.0, 10.0, 1.5)
        rsi_max = a.slider("Max RSI", 20, 100, 100)
        sma = a.selectbox("Price above SMA", [0, 50, 200], format_func=lambda x: str(x) if x else "Off")
        support = b.selectbox("Sweep support", list(sc.SUPPORTS), format_func=sc.SUPPORTS.get)
        wick = b.slider("Sweep wick %", 0, 80, 40)
        vwap_per = b.selectbox("VWAP period", ["Q", "Y"], format_func=sc.PERIODS.get)
        band = b.selectbox("Reclaimed band (sigma)", [-3, -2, -1, 0, 1], index=1)
        ab_rvol = b.number_input("Absorption volume (x)", 1.0, 10.0, 1.5)
        pv_type = b.selectbox("Pivot type", list(sc.PIVOT_TYPES), format_func=sc.PIVOT_TYPES.get)
        pv_level = b.selectbox("Pivot level", ["P", "R1", "S1"])
        pv_per = b.selectbox("Pivot period", ["W", "M"], format_func=sc.PERIODS.get)
        vp_per = b.selectbox("Profile period", ["M", "Q"], format_func=sc.PERIODS.get)
        vp_level = b.selectbox("Profile level", ["VAL", "POC", "VAH"])
        rr = m.number_input("Target (R)", 0.5, 10.0, 2.0)
        hold = m.number_input("Max holding days", 1, 60, 10)
        buffer = m.number_input("Stop below signal low (%)", 0.0, 10.0, 0.5)
        buy_fee = m.number_input("Buy fee %", 0.0, 1.0, 0.15)
        sell_fee = m.number_input("Sell fee and tax %", 0.0, 1.0, 0.25)
        slip = m.number_input("Slippage % per side", 0.0, 2.0, 0.2)
        go = st.form_submit_button("Run backtest", type="primary")
    if go:
        if not setups:
            st.warning("Pick at least one setup.")
            return
        cfg = dict(setups=setups, min_bn=min_bn, rvol=rvol, rsi_max=rsi_max, sma=sma, support=support, wick=wick,
                   vwap_per=vwap_per, band=band, ab_rvol=ab_rvol, pv_type=pv_type, pv_level=pv_level, pv_per=pv_per,
                   vp_per=vp_per, vp_level=vp_level, rr=rr, hold=int(hold), buffer=buffer, buy_fee=buy_fee,
                   sell_fee=sell_fee, slip=slip)
        px = sc._load_prices(db, days=1200)
        if px.empty:
            st.info("No price data yet. Open the Screener once to download it.")
            return
        want = {data.norm(x) for x in codes.split(",") if x.strip()}
        if want:
            px = px[px.symbol.isin(want)]
        if px.empty:
            st.info("None of those codes has downloaded prices.")
            return
        rows, groups = [], px.groupby("symbol")
        bar = st.progress(0.0)
        for n, (sym, g) in enumerate(groups, 1):
            d = g.set_index("date")[["open", "high", "low", "close", "volume"]].dropna(subset=["high", "low", "close"])
            d["open"] = d["open"].fillna(d["close"])
            if len(d) > 60:
                rows += trades_for(sym, d, cfg)
            bar.progress(n / groups.ngroups)
        bar.empty()
        split = px.date.quantile(0.7).date()
        st.session_state["bt_res"] = (pd.DataFrame(rows), split, groups.ngroups)
    if "bt_res" not in st.session_state:
        return
    t, split, n = st.session_state["bt_res"]
    if t.empty:
        st.info("No trades. Loosen a condition or use fewer setups together.")
        return
    st.caption(f"{n} stocks. Out-of-sample starts {split}.")
    st.dataframe(pd.DataFrame({"All": stats(t), "In-sample": stats(t[t.signal < split]),
                               "Out-of-sample": stats(t[t.signal >= split])}))
    st.caption("Cumulative R by exit date (1R risked per trade; overlapping trades and capital limits are not modelled)")
    st.line_chart(t.sort_values("exit_date").groupby("exit_date").R.sum().cumsum())
    st.dataframe(t.sort_values("signal", ascending=False), hide_index=True)
    st.download_button("Download trades (CSV)", t.to_csv(index=False).encode(), "backtest_trades.csv")
