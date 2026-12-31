"""Streamlit page: stock screener.

Two modes:
  * Screener        - filter panel on the left, results table (4 views) on the right
  * VWAP deviation  - quarterly / yearly VWAP with -1 / -2 / -3 sigma (or +1 / +2 / +3 sigma) screens
"""
import inspect
import time

import numpy as np
import pandas as pd
import streamlit as st

import data
import screener as sc

BUILD = "2026-12-28.1"
VALUE_OPTS = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0]
FILTER_KEYS = ["f_" + k for k in sc.FILTER_DEFAULTS]
UI_DEFAULTS = {"scr_mode": "Screener", "preset_pill": None, "scr_view": "Overview", "scr_search": "",
               "scr_sort": "Value traded", "scr_asc": False,
               "vd_pill": None, "vd_search": "", "vd_sort": "Most stretched", **sc.VD_DEFAULTS, **sc.VH_DEFAULTS,
               "ab_pill": None, "ab_search": "", "ab_sort": "Most recent", **sc.AB_DEFAULTS,
               "vp_per": "Q", "vp_ref": "previous", "vp_cond": "above_vah", "vp_days": 5, "vp_tol": 2.0, "sw_sup": ["d20", "d60", "pw", "pm"], "sw_days": 3, "sw_wick": 40, "sw_rvol": 1.0, "pv_pill": None, "pv_search": "", "pv_sort": "Best match", **sc.PV_DEFAULTS}
KEEP_KEYS = FILTER_KEYS + list(UI_DEFAULTS) + ["scan_scope", "scan_codes", "preset"]
N = st.column_config.NumberColumn

VD_PRESETS = {
    "Quarterly ≤ −1σ": dict(vd_side="below", vd_q=1, vd_y=0, vd_rule="beyond"),
    "Quarterly ≤ −2σ": dict(vd_side="below", vd_q=2, vd_y=0, vd_rule="beyond"),
    "Quarterly ≤ −3σ": dict(vd_side="below", vd_q=3, vd_y=0, vd_rule="beyond"),
    "Yearly ≤ −1σ": dict(vd_side="below", vd_q=0, vd_y=1, vd_rule="beyond"),
    "Yearly ≤ −2σ": dict(vd_side="below", vd_q=0, vd_y=2, vd_rule="beyond"),
    "Yearly ≤ −3σ": dict(vd_side="below", vd_q=0, vd_y=3, vd_rule="beyond"),
    "Both ≤ −2σ": dict(vd_side="below", vd_q=2, vd_y=2, vd_rule="beyond", vd_combine="all"),
    "Bounce off −2σ (quarterly)": dict(vd_side="below", vd_q=2, vd_y=0, vd_rule="bounce", vd_days=5),
    "Quarterly ≥ +2σ": dict(vd_side="above", vd_q=2, vd_y=0, vd_rule="beyond"),
    "Yearly ≥ +2σ": dict(vd_side="above", vd_q=0, vd_y=2, vd_rule="beyond"),
    "Crossed up prev. quarter VWAP": dict(vd_q=0, vd_y=0, vh_q="prev", vh_event="cross_up", vh_days=5),
    "Crossed down prev. quarter VWAP": dict(vd_q=0, vd_y=0, vh_q="prev", vh_event="cross_down", vh_days=5),
    "Crossed up prev. year VWAP": dict(vd_q=0, vd_y=0, vh_y="prev", vh_event="cross_up", vh_days=5),
    "Crossed down prev. year VWAP": dict(vd_q=0, vd_y=0, vh_y="prev", vh_event="cross_down", vh_days=5),
    "Reclaimed Q VWAP (prev or 2 back)": dict(vd_q=0, vd_y=0, vh_q="either", vh_event="cross_up", vh_days=10),
}
PV_PRESETS = {
    "Closed above weekly pivot": dict(pv_period="W", pv_level="P", pv_event="cross_up", pv_days=3),
    "Closed above monthly pivot": dict(pv_period="M", pv_level="P", pv_event="cross_up", pv_days=5),
    "Closed above daily pivot": dict(pv_period="D", pv_level="P", pv_event="cross_up", pv_days=1),
    "Above weekly pivot (Std + Fib agree)": dict(pv_period="W", pv_level="P", pv_event="above", pv_match="all"),
    "Broke weekly R1": dict(pv_period="W", pv_level="R1", pv_event="cross_up", pv_days=3),
    "Broke monthly R1": dict(pv_period="M", pv_level="R1", pv_event="cross_up", pv_days=5),
    "Reclaimed weekly S1": dict(pv_period="W", pv_level="S1", pv_event="cross_up", pv_days=3),
    "Closed below weekly pivot": dict(pv_period="W", pv_level="P", pv_event="cross_down", pv_days=3),
}
VD_PRESETS.update({
    "Crossed up through −1σ (quarterly)": dict(vd_side="below", vd_q=1, vd_y=0, vd_rule="cross_up"),
    "Crossed up through −2σ (quarterly)": dict(vd_side="below", vd_q=2, vd_y=0, vd_rule="cross_up"),
    "Crossed up through +1σ (quarterly)": dict(vd_side="above", vd_q=1, vd_y=0, vd_rule="cross_up"),
})
AB_PRESETS = {
    "Seller absorption (today)": dict(ab_type="seller", ab_days=1),
    "Buyer absorption (today)": dict(ab_type="buyer", ab_days=1),
    "Seller absorption, last 3 days": dict(ab_type="seller", ab_days=3),
    "Heavy-volume doji": dict(ab_type="either", ab_strict=True, ab_rvol=2.0, ab_days=2),
    "Seller absorption after a drop": dict(ab_type="seller", ab_ctx=True, ab_ctx_pct=4.0, ab_days=3),
    "Buyer absorption after a rally": dict(ab_type="buyer", ab_ctx=True, ab_ctx_pct=4.0, ab_days=3),
}
SORTS = {"Value traded": "value20_bn", "1D change": "chg_1d", "1M change": "chg_1m", "Relative volume": "rvol",
         "RSI": "rsi", "From 52w high": "from_hi", "Symbol": "symbol"}


def stretch(fn):
    """Full-width kwargs that work on both new and old Streamlit versions."""
    return {"width": "stretch"} if "width" in inspect.signature(fn).parameters else {"use_container_width": True}


# ------------------------------------------------------------------ state
def init_state():
    for k, v in sc.FILTER_DEFAULTS.items():
        st.session_state.setdefault("f_" + k, v)
    for k, v in UI_DEFAULTS.items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("preset", None)
    st.session_state.setdefault("scan_scope", "all")
    st.session_state.setdefault("scan_codes", "")


def reset_filters(clear_pill=True):
    for k, v in sc.FILTER_DEFAULTS.items():
        st.session_state["f_" + k] = v
    st.session_state["preset"] = None
    if clear_pill:
        st.session_state["preset_pill"] = None


def apply_preset(name):
    reset_filters(clear_pill=False)
    st.session_state["preset"] = name
    for k, v in sc.PRESETS[name][1].items():
        st.session_state["f_" + k] = v


def _on_pill():
    v = st.session_state.get("preset_pill")
    apply_preset(v) if v else reset_filters()


def _on_vd_pill():
    v = st.session_state.get("vd_pill")
    if v:
        for k, val in {**sc.VD_DEFAULTS, **sc.VH_DEFAULTS, **VD_PRESETS[v]}.items():
            st.session_state[k] = val


def reset_vd():
    for k, v in {**sc.VD_DEFAULTS, **sc.VH_DEFAULTS}.items():
        st.session_state[k] = v
    st.session_state["vd_pill"] = None


def _on_ab_pill():
    v = st.session_state.get("ab_pill")
    if v:
        for k, val in {**sc.AB_DEFAULTS, **AB_PRESETS[v]}.items():
            st.session_state[k] = val


def _on_pv_pill():
    v = st.session_state.get("pv_pill")
    if v:
        for k, val in {**sc.PV_DEFAULTS, **PV_PRESETS[v]}.items():
            st.session_state[k] = list(val) if isinstance(val, list) else val


def reset_pv():
    for k, v in sc.PV_DEFAULTS.items():
        st.session_state[k] = list(v) if isinstance(v, list) else v
    st.session_state["pv_pill"] = None


def reset_ab():
    for k, v in sc.AB_DEFAULTS.items():
        st.session_state[k] = v
    st.session_state["ab_pill"] = None


def goto_chart(sym, results=None, vwap_period=None, pivot=None):
    """Callback: switch to the chart view on `sym`, remembering the result list for prev/next."""
    st.session_state["cur_sym"] = sym
    st.session_state["sym_box"] = sym
    st.session_state["view"] = "Chart"
    st.session_state["results"] = list(results or [])
    st.session_state["open_vwap"] = vwap_period
    st.session_state["open_pivot"] = pivot


def _ago(ts):
    if not ts:
        return "never"
    s = time.time() - ts
    if s < 90:
        return "just now"
    if s < 5400:
        return f"{int(s // 60)} min ago"
    if s < 172800:
        return f"{int(s // 3600)} h ago"
    return f"{int(s // 86400)} days ago"


@st.cache_data(show_spinner=False)
def _snap(db, stamp):
    return sc.load_snapshot(db)


# ------------------------------------------------------------------- scan
def quick_symbols(universe):
    """The liquid, well-known stocks first (about a minute) so the screener has content right away."""
    uni = set(universe)
    q = [s for s in data.starter_codes() if s in uni]
    return q or universe[:150]


def _scan_symbols(universe):
    if st.session_state.get("scan_scope") == "codes":
        raw = st.session_state.get("scan_codes", "").replace("\n", ",").replace(";", ",").replace(" ", ",")
        syms = [data.norm(c) for c in raw.split(",") if c.strip()]
        return [s for s in dict.fromkeys(syms) if s != data.INDEX_SYM]
    return universe


def run_scan(db, demo, symbols, fresh_hours):
    with st.status("Scanning the market...", expanded=True) as status:
        bar = st.progress(0.0, text="Starting...")

        def cb(frac, msg):
            bar.progress(min(1.0, max(0.0, frac)), text=msg)

        stats = sc.download_universe(db, symbols, demo, progress=cb, fresh_hours=fresh_hours)
        bar.progress(1.0, text="Calculating indicators...")
        snap = sc.build_snapshot(db, progress=cb)
        st.session_state["scan_failed"] = stats["failed"]
        if snap.empty:
            status.update(label="No price data could be downloaded", state="error")
            st.error("Yahoo Finance returned no data. This usually means a temporary rate limit: "
                     "wait a minute and press the retry button below.")
            return False
        status.update(label=f"Done: {len(snap)} stocks analysed", state="complete", expanded=False)
    st.rerun()


def _ensure(db, demo, universe):
    """Make sure a current snapshot exists. Returns its info, or None when the page cannot show a table yet."""
    info = sc.snapshot_info(db)
    if info["n"] and info["ver"] != sc.SNAP_VERSION:                 # older app version: rebuild from stored prices
        with st.spinner("Updating the screener data (new VWAP band columns)..."):
            sc.build_snapshot(db)
        info = sc.snapshot_info(db)
    if info["n"]:
        return info
    if not st.session_state.get("auto_scan_tried"):                   # first visit: no click needed
        st.session_state["auto_scan_tried"] = True
        st.info(f"First visit: downloading prices for {len(quick_symbols(universe))} liquid stocks so the screener "
                "has data. This takes about a minute.")
        run_scan(db, demo, quick_symbols(universe), fresh_hours=6)
    with st.container(border=True):
        st.markdown("#### The screener has no price data yet")
        st.write("The automatic download did not finish (Yahoo may be rate-limiting, or the connection dropped). "
                 "Nothing is lost: finished batches are saved and the scan resumes where it stopped.")
        c1, c2 = st.columns(2)
        if c1.button(f"Retry quick scan ({len(quick_symbols(universe))} stocks)", type="primary", **stretch(st.button)):
            run_scan(db, demo, quick_symbols(universe), fresh_hours=6)
        if c2.button(f"Scan all {len(universe)} stocks", **stretch(st.button)):
            run_scan(db, demo, universe, fresh_hours=6)
    return None


def _status_row(db, demo, universe, info):
    c0, c1, c2, c3 = st.columns([8.6, 2.0, 1.2, 1.2], vertical_alignment="center")
    with c0:
        st.segmented_control("Mode", ["Screener", "VWAP deviation", "Absorption", "Pivot points", "Volume profile", "Support sweep"], key="scr_mode",
                             label_visibility="collapsed")
    age_h = (time.time() - info["at"]) / 3600 if info["at"] else 999
    c1.caption(f"**{info['n']:,} stocks** · latest prices **{info['last']}** · calculated {_ago(info['at'])}"
               + ("  ·  over a day old: press *Update data*" if age_h > 20 else ""))
    with c2:
        with st.popover("Scan options", **stretch(st.popover)):
            st.radio("Which stocks to update", ["all", "codes"], key="scan_scope",
                     format_func=lambda x: f"All {len(universe)} stocks in the list" if x == "all" else "Only the codes I type")
            if st.session_state["scan_scope"] == "codes":
                st.text_area("Codes (comma separated)", key="scan_codes", placeholder="BBCA, BBRI, TLKM")
    with c3:
        if st.button("Update data", type="primary", help="Download the newest prices and recalculate everything.",
                     **stretch(st.button)):
            run_scan(db, demo, _scan_symbols(universe), fresh_hours=3)
    if info["n"] < 0.7 * len(universe):
        a, b = st.columns([6, 2], vertical_alignment="center")
        a.info(f"Showing the {info['n']} most liquid stocks of {len(universe)}. Scan the rest to cover the whole market "
               f"(about {max(1, round(len(universe) / 40 * 4 / 60))} min).")
        if b.button(f"Scan all {len(universe)} stocks", **stretch(st.button)):
            run_scan(db, demo, universe, fresh_hours=6)
    failed = st.session_state.get("scan_failed") or []
    if failed:
        with st.expander(f"{len(failed)} stocks could not be downloaded (delisted, renamed or rate-limited)"):
            st.write(", ".join(data.label(s) for s in failed))
            st.caption("Press *Update data* to retry. Stocks that keep failing are usually delisted.")


# ----------------------------------------------------------- shared pieces
def _results_block(res, show, cfg, vw_hint, key, pivot_hint=None):
    """Table with row selection + 'open in chart' + CSV."""
    event = st.dataframe(show, hide_index=True, column_config=cfg, on_select="rerun", selection_mode="single-row",
                         key=key, height=min(640, 36 * (len(show) + 1) + 3), **stretch(st.dataframe))
    sel = list(event.selection.rows) if event is not None and event.selection else []
    syms = list(res["symbol"])
    b1, b2, b3 = st.columns([2.4, 1.6, 6], vertical_alignment="center")
    if sel and sel[0] < len(syms):
        s = syms[sel[0]]
        b1.button(f"Open {data.label(s)} in chart", type="primary", on_click=goto_chart, args=(s, syms, vw_hint, pivot_hint),
                  key=key + "_open", **stretch(st.button))
    else:
        b1.button("Open first result in chart", type="primary", on_click=goto_chart, args=(syms[0], syms, vw_hint, pivot_hint),
                  key=key + "_open", **stretch(st.button))
    b2.download_button("Download CSV", show.to_csv(index=False).encode(), "idx_screener.csv", "text/csv",
                       key=key + "_csv", **stretch(st.download_button))
    b3.caption("Tick the box at the left of a row to pick a stock. In the chart, ◀ ▶ step through all results.")


def _search(res, q):
    q = (q or "").strip().lower()
    if not q:
        return res
    hit = res["symbol"].str.lower().str.contains(q, regex=False) | res["name"].fillna("").str.lower().str.contains(q, regex=False)
    return res[hit]


def _empty_hint(parts):
    st.warning("No stock matches all the filters. Try loosening one of them.")
    counts = sorted(((int(m.sum()), label) for label, m in parts))
    st.caption("How many stocks pass each filter on its own (smallest = strictest): "
               + "; ".join(f"{label} → {n}" for n, label in counts[:4]))


# ----------------------------------------------------------- general screener
def _filter_panel():
    h1, h2 = st.columns([1, 1], vertical_alignment="center")
    h1.markdown("**Filters**")
    h2.button("Clear all", on_click=reset_filters, icon=":material/restart_alt:", **stretch(st.button))
    with st.expander("VWAP", expanded=True):
        st.caption("σ = volume-weighted standard deviation of price around the VWAP.")
        st.selectbox("VWAP restarts every", list(sc.PERIODS), format_func=sc.PERIODS.get, key="f_vwap_period")
        st.selectbox("Price position", list(sc.VWAP_POS), format_func=sc.VWAP_POS.get, key="f_vwap_pos")
        if st.session_state["f_vwap_pos"].startswith("cross"):
            st.slider("Within the last N days", 1, 20, key="f_vwap_days")
    with st.expander("Trend"):
        st.selectbox("Price vs SMA 20", list(sc.SMA_OPTS), format_func=sc.SMA_OPTS.get, key="f_sma20")
        st.selectbox("Price vs SMA 50", list(sc.SMA_OPTS), format_func=sc.SMA_OPTS.get, key="f_sma50")
        st.selectbox("Price vs SMA 200", list(sc.SMA_OPTS), format_func=sc.SMA_OPTS.get, key="f_sma200")
        st.selectbox("Moving-average order", list(sc.MA_STATE), format_func=sc.MA_STATE.get, key="f_ma_state")
        st.selectbox("Recent crossover", list(sc.MA_CROSS), format_func=sc.MA_CROSS.get, key="f_ma_cross")
        if st.session_state["f_ma_cross"] != "any":
            st.slider("Within the last N days", 1, 60, key="f_ma_cross_days")
    with st.expander("Momentum"):
        st.slider("RSI (14)", 0, 100, key="f_rsi", help="Below 30 is often called oversold, above 70 overbought.")
        st.selectbox("MACD (12, 26, 9)", list(sc.MACD_OPTS), format_func=sc.MACD_OPTS.get, key="f_macd")
        if "cross" in st.session_state["f_macd"]:
            st.slider("Within the last N days", 1, 20, key="f_macd_days")
        st.slider("1-month change (%)", -50, 100, key="f_chg_1m",
                  help="Drag the ends inward to set a minimum / maximum. The outer ends mean 'no limit'.")
    with st.expander("Volume & range"):
        st.slider("Relative volume at least (×)", 0.0, 5.0, step=0.1, key="f_rvol_min",
                  help="2.0 = today's volume is at least double the 20-day average.")
        st.slider("Within X% of 52-week high (100 = off)", 5, 100, key="f_hi_within")
        st.slider("New 52-week high in last N days (0 = off)", 0, 20, key="f_hi_days")
        st.checkbox("Bollinger squeeze (bands unusually narrow)", key="f_squeeze")
    with st.expander("Price & liquidity"):
        st.caption("Many IDX stocks trade very thinly; these defaults hide illiquid and inactive ones.")
        st.select_slider("Min. avg traded value (Rp bn / day)", VALUE_OPTS, key="f_min_value_bn")
        st.number_input("Min. price (Rp)", min_value=0, step=10, key="f_min_price")
        st.slider("Hide stocks not traded for N days", 1, 30, key="f_active_days")


VIEW_SPECS = {
    "Overview": [("Close", "close", "%.0f", None), ("1D %", "chg_1d", "%.1f", None), ("5D %", "chg_5d", "%.1f", None),
                 ("1M %", "chg_1m", "%.1f", None), ("RVOL", "rvol", "%.1f", "Volume today ÷ 20-day average volume"),
                 ("RSI", "rsi", "%.0f", "RSI (14)"),
                 ("Value Rp bn/d", "value20_bn", "%.1f", "Average traded value per day over 20 days")],
    "Performance": [("Close", "close", "%.0f", None), ("1D %", "chg_1d", "%.1f", None), ("5D %", "chg_5d", "%.1f", None),
                    ("1M %", "chg_1m", "%.1f", None), ("3M %", "chg_3m", "%.1f", None), ("6M %", "chg_6m", "%.1f", None),
                    ("From 52w high %", "from_hi", "%.1f", "0 = at the 52-week high"),
                    ("From 52w low %", "from_lo", "%.1f", "0 = at the 52-week low")],
    "Technical": [("Close", "close", "%.0f", None), ("RSI", "rsi", "%.0f", "RSI (14)"),
                  ("MACD hist", "macd_hist", "%.2f", "MACD histogram (12, 26, 9)"),
                  ("vs SMA20 %", "vs_sma20", "%.1f", "Distance of price from the 20-day average"),
                  ("vs SMA50 %", "vs_sma50", "%.1f", None), ("vs SMA200 %", "vs_sma200", "%.1f", None),
                  ("BB width rank", "bb_rank", "%.0f", "Bollinger band width, percentile over 6 months. 20 or less = squeeze")],
    "VWAP": [("Close", "close", "%.0f", None), ("VWAP Q", "vwap_Q", "%.0f", "Quarterly VWAP"),
             ("σ Q", "z_Q", "%.2f", "Position in quarterly-VWAP deviations: −2 = on the −2σ band"),
             ("VWAP Y", "vwap_Y", "%.0f", "Yearly VWAP"),
             ("σ Y", "z_Y", "%.2f", "Position in yearly-VWAP deviations: +1 = on the +1σ band")],
}


def _build_view(res, view):
    cols = {"Symbol": res["symbol"].str.replace(".JK", "", regex=False), "Name": res["name"]}
    cfg = {}
    for head, col, fmt, hlp in VIEW_SPECS[view]:
        cols[head] = res[col]
        cfg[head] = N(format=fmt, help=hlp)
    if view == "Technical":
        cols["Trend"] = np.where(res["ma_up"] == 1, "SMA50 > SMA200", np.where(res["ma_up"] == 0, "SMA50 < SMA200", "n/a"))
    if view == "VWAP":
        cols["Zone Q"] = sc.zone_label(res["z_Q"]).values
        cols["Zone Y"] = sc.zone_label(res["z_Y"]).values
    return pd.DataFrame(cols).reset_index(drop=True), cfg


def _general(snap):
    st.pills("Quick screens", list(sc.PRESETS), key="preset_pill", on_change=_on_pill,
             help="One-click starting points. Hover a name for its meaning, then fine-tune the filters on the left.")
    cur = st.session_state.get("preset")
    if cur:
        st.caption(sc.PRESETS[cur][0])
    left, right = st.columns([1, 2.9], gap="medium")
    with left:
        _filter_panel()
    with right:
        t1, t2, t3, t4 = st.columns([2.4, 2.8, 2, 0.9], vertical_alignment="bottom")
        t1.text_input("Search", key="scr_search", placeholder="Code or company name", label_visibility="collapsed")
        t2.segmented_control("View", list(VIEW_SPECS), key="scr_view", label_visibility="collapsed")
        t3.selectbox("Sort by", list(SORTS), key="scr_sort", label_visibility="collapsed")
        t4.toggle("Asc", key="scr_asc", help="Ascending order")
        view = st.session_state.get("scr_view") or "Overview"

        filters = {k: st.session_state["f_" + k] for k in sc.FILTER_DEFAULTS}
        mask, parts = sc.apply_filters(snap, filters)
        res = _search(snap[mask], st.session_state["scr_search"])
        sort_col = SORTS.get(st.session_state["scr_sort"], "value20_bn")
        res = res.sort_values(sort_col, ascending=bool(st.session_state["scr_asc"]), na_position="last")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Stocks matching", f"{len(res):,}", f"of {len(snap):,}", delta_color="off")
        up, dn = int((res["chg_1d"] > 0).sum()), int((res["chg_1d"] < 0).sum())
        m2.metric("Up today", up)
        m3.metric("Down today", dn)
        m4.metric("Median 1D %", f"{res['chg_1d'].median():.2f}" if len(res) else "n/a")
        st.caption("Filters: " + "  ·  ".join(label for label, _ in parts))
        if res.empty:
            _empty_hint(parts)
            return
        show, cfg = _build_view(res, view)
        vw = filters["vwap_period"] if filters["vwap_pos"] != "any" else None
        _results_block(res, show, cfg, vw, "res_table")
    st.caption("Indicators use daily Yahoo Finance data and can differ slightly from other platforms. "
               "A screen is a starting point for research, not a buy or sell signal.")


# ------------------------------------------------------------ VWAP deviation
def _vd_config():
    return {k: st.session_state.get(k) for k in sc.VD_DEFAULTS}


def _zone_table(snap_base, P, minbars):
    d = snap_base[snap_base[f"nb_{P}"] >= minbars]
    cnt = sc.zone_label(d[f"z_{P}"]).value_counts()
    order = list(reversed(sc.ZONE_LABELS))
    out = pd.DataFrame({"Zone": order, "Stocks": [int(cnt.get(z, 0)) for z in order]})
    out["Share %"] = out["Stocks"] / max(1, out["Stocks"].sum()) * 100
    return out


def _vwap_dev(snap):
    left, right = st.columns([1, 2.9], gap="medium")
    with left:
        h1, h2 = st.columns([1, 1], vertical_alignment="center")
        h1.markdown("**VWAP deviation**")
        h2.button("Reset", on_click=reset_vd, key="vd_reset", icon=":material/restart_alt:", **stretch(st.button))
        st.segmented_control("Direction", ["below", "above"], key="vd_side",
                             format_func=lambda x: "Below VWAP (−σ)" if x == "below" else "Above VWAP (+σ)")
        below = (st.session_state.get("vd_side") or "below") == "below"
        sg = "−" if below else "+"
        lvl = lambda k: "Off" if not k else f"{sg}{k}σ"
        st.segmented_control("Quarterly VWAP", [0, 1, 2, 3], key="vd_q", format_func=lvl,
                             help="Quarterly VWAP restarts at the start of each calendar quarter.")
        st.segmented_control("Yearly VWAP", [0, 1, 2, 3], key="vd_y", format_func=lvl,
                             help="Yearly VWAP restarts on 1 January.")
        st.selectbox("Rule", list(sc.VD_RULES), format_func=sc.VD_RULES.get, key="vd_rule")
        if st.session_state["vd_rule"] in ("touch", "bounce", "cross_up", "cross_down"):
            st.slider("Look back (trading days)", 1, 20, key="vd_days")
        if st.session_state["vd_rule"] in ("touch", "bounce"):
            st.segmented_control("Approached from", ["any", "down", "up"], key="vd_from",
                                 format_func={"any": "Any", "down": "Downtrend", "up": "Uptrend"}.get)
            st.slider("Trend window (bars before the touch)", 3, 30, key="vd_trend")
        if st.session_state.get("vd_q") and st.session_state.get("vd_y"):
            st.radio("When both are set", ["all", "any"], key="vd_combine", horizontal=True,
                     format_func=lambda x: "Match both" if x == "all" else "Match either")
        st.slider("Min. trading days in the period", 0, 60, key="vd_minbars",
                  help="Right after a reset (new quarter / year) the VWAP rests on only a few days, so its bands "
                       "are unreliable. This hides stocks whose current period is shorter than this.")
        st.markdown("**Historical VWAP cross**")
        st.caption("Compare price with the *final* VWAP of earlier periods, up to 2 back. A cross only counts if it "
                   "happened since the current period began.")
        st.segmented_control("Quarterly VWAP of", list(sc.VH_LEVELS), key="vh_q", format_func=sc.VH_LEVELS.get,
                             help="Previous = last completed quarter; 2 back = the quarter before that.")
        st.segmented_control("Yearly VWAP of", list(sc.VH_LEVELS), key="vh_y", format_func=sc.VH_LEVELS.get)
        hist_on = any((st.session_state.get(k) or "off") != "off" for k in ("vh_q", "vh_y"))
        if hist_on:
            st.selectbox("Price", list(sc.VH_EVENTS), format_func=sc.VH_EVENTS.get, key="vh_event")
            if st.session_state["vh_event"].startswith("cross"):
                st.slider("Within the last N trading days", 1, 20, key="vh_days")
            if all((st.session_state.get(k) or "off") != "off" for k in ("vh_q", "vh_y")):
                st.radio("When both are set", ["all", "any"], key="vh_combine", horizontal=True,
                         format_func=lambda x: "Match both" if x == "all" else "Match either")
        with st.expander("Liquidity & extra filters"):
            st.select_slider("Min. avg traded value (Rp bn / day)", VALUE_OPTS, key="f_min_value_bn")
            st.number_input("Min. price (Rp)", min_value=0, step=10, key="f_min_price")
            st.slider("Hide stocks not traded for N days", 1, 30, key="f_active_days")
            st.slider("RSI (14)", 0, 100, key="f_rsi")
            st.slider("Relative volume at least (×)", 0.0, 5.0, step=0.1, key="f_rvol_min")
    with right:
        st.pills("Quick screens", list(VD_PRESETS), key="vd_pill", on_change=_on_vd_pill)
        t1, t2 = st.columns([3, 2], vertical_alignment="bottom")
        t1.text_input("Search", key="vd_search", placeholder="Code or company name", label_visibility="collapsed")
        t2.selectbox("Sort by", ["Most stretched", "Most recent cross", "Value traded", "RSI", "1D change"], key="vd_sort",
                     label_visibility="collapsed")

        base_f = {k: st.session_state["f_" + k] for k in ("min_value_bn", "min_price", "active_days", "rsi", "rvol_min")}
        base_mask, _ = sc.apply_filters(snap, base_f)
        base = snap[base_mask]
        cfg_vd = _vd_config()
        cfg_vd["vd_side"] = cfg_vd["vd_side"] or "below"
        cfg_vd["vd_from"] = cfg_vd["vd_from"] or "any"
        cfg_vh = {k: st.session_state.get(k) or sc.VH_DEFAULTS[k] for k in sc.VH_DEFAULTS}
        dev_mask, labels = sc.apply_vwap_dev(base, cfg_vd)
        hist_mask, hlabels, rec = sc.apply_vwap_hist(base, cfg_vh)
        res = _search(base[dev_mask & hist_mask], st.session_state["vd_search"])

        if hist_on and base["hv1_Y"].notna().mean() < 0.5 and cfg_vh["vh_y"] != "off":
            st.info("Most stocks do not have enough price history for the yearly VWAP of earlier years yet. "
                    "Press *Update data* once to download 3 years of prices.")
        with st.expander("Where does the market sit? (stocks per VWAP zone)", expanded=False):
            c1, c2 = st.columns(2)
            pc = st.column_config.ProgressColumn("Share %", min_value=0, max_value=100, format="%.0f")
            for col, P in ((c1, "Q"), (c2, "Y")):
                col.markdown(f"**{sc.PERIODS[P]} VWAP**")
                col.dataframe(_zone_table(base, P, cfg_vd["vd_minbars"]), hide_index=True, column_config={"Share %": pc},
                              **stretch(st.dataframe))

        sigma_P = [P for P, k in (("Q", cfg_vd["vd_q"]), ("Y", cfg_vd["vd_y"])) if k]
        hist_P = [P for P in ("Q", "Y") if cfg_vh[f"vh_{P.lower()}"] != "off"]
        z0 = f"z_{(sigma_P or hist_P or ['Q'])[0]}"
        sort = st.session_state["vd_sort"]
        if sort == "Most stretched":
            res = res.sort_values(z0, ascending=below, na_position="last")
        elif sort == "Most recent cross":
            res = res.assign(_rec=rec.reindex(res.index)).sort_values("_rec", na_position="last").drop(columns="_rec")
        else:
            col, asc = {"Value traded": ("value20_bn", False), "RSI": ("rsi", True), "1D change": ("chg_1d", False)}[sort]
            res = res.sort_values(col, ascending=asc, na_position="last")

        m1, m2, m3 = st.columns(3)
        m1.metric("Stocks matching", f"{len(res):,}", f"of {len(base):,} liquid stocks", delta_color="off")
        m2.metric("Median RSI", f"{res['rsi'].median():.0f}" if len(res) else "n/a")
        m3.metric("Median 1D %", f"{res['chg_1d'].median():.2f}" if len(res) else "n/a")
        rule = (" ".join(labels) if labels else "") + (" AND " if labels and hlabels else "") + " ".join(hlabels)
        st.caption("Rule: " + (rule or "no VWAP condition selected (showing all liquid stocks)"))
        if res.empty:
            st.warning("No stock matches. Try a shallower band (e.g. −1σ), a shorter 'min. trading days', "
                       "a longer look-back, or 'Match either'.")
            return

        shown = [P for P in ("Q", "Y") if P in sigma_P or P in hist_P] or ["Q", "Y"]
        plain = not (sigma_P or hist_P)
        cols = {"Symbol": res["symbol"].str.replace(".JK", "", regex=False), "Name": res["name"], "Close": res["close"]}
        cfg = {"Close": N(format="%.0f")}
        bp = "bl" if below else "bu"
        for P in shown:
            cols[f"σ {P}"] = res[f"z_{P}"]
            cols[f"Zone {P}"] = sc.zone_label(res[f"z_{P}"]).values
            cols[f"VWAP {P}"] = res[f"vwap_{P}"]
            cfg[f"σ {P}"] = N(format="%.2f", help=f"Position in {sc.PERIODS[P].lower()}-VWAP deviations")
            cfg[f"VWAP {P}"] = N(format="%.0f")
            if P in sigma_P or plain:
                for k in (1, 2, 3):
                    cols[f"{sg}{k}σ {P}"] = res[f"{bp}{k}_{P}"]
                    cfg[f"{sg}{k}σ {P}"] = N(format="%.0f", help=f"{sc.PERIODS[P]} VWAP {sg}{k}σ band price")
                cols[f"Days {P}"] = res[f"nb_{P}"]
                k, rule = cfg_vd[f"vd_{P.lower()}"], cfg_vd["vd_rule"]
                if k and rule.startswith("cross"):
                    cols[f"Crossed {P} (days ago)"] = res[f"cx{'u' if rule == 'cross_up' else 'd'}_{'l' if below else 'u'}{k}_{P}"]
                cfg[f"Days {P}"] = N(format="%.0f", help="Trading days since this VWAP restarted")
            if P in hist_P:
                for k, nm in ((1, "Prev"), (2, "2-ago")):
                    cols[f"{nm} {P} VWAP"] = res[f"hv{k}_{P}"]
                    cols[f"vs {nm} {P} %"] = res[f"hvd{k}_{P}"]
                    cfg[f"{nm} {P} VWAP"] = N(format="%.0f", help=f"Final VWAP of the {'previous' if k == 1 else 'second previous'} {sc.NOUN[P]}")
                    cfg[f"vs {nm} {P} %"] = N(format="%.1f", help="Distance of today's close from that level")
                cols[f"Cross {P}"] = _cross_text(res, P)
        cols["RSI"], cols["RVOL"], cols["1D %"], cols["Value Rp bn/d"] = res["rsi"], res["rvol"], res["chg_1d"], res["value20_bn"]
        cfg.update({"RSI": N(format="%.0f"), "RVOL": N(format="%.1f"), "1D %": N(format="%.1f"),
                    "Value Rp bn/d": N(format="%.1f")})
        show = pd.DataFrame(cols).reset_index(drop=True)
        _results_block(res, show, cfg, shown[0], "vd_table")
    st.caption("A price below the −2σ band is statistically stretched versus that period's VWAP. That can mean an "
               "oversold bounce or a genuine breakdown, so check the chart. Not a buy or sell signal.")


def _cross_text(res, P):
    ups = {k: res[f"hxu{k}_{P}"].values for k in (1, 2)}
    dns = {k: res[f"hxd{k}_{P}"].values for k in (1, 2)}
    out = []
    for j in range(len(res)):
        parts = []
        for k, nm in ((1, "prev"), (2, "2 back")):
            if not np.isnan(ups[k][j]):
                parts.append(f"↑ {nm} ({int(ups[k][j])}d ago)")
            if not np.isnan(dns[k][j]):
                parts.append(f"↓ {nm} ({int(dns[k][j])}d ago)")
        out.append(" · ".join(parts))
    return out


# ---------------------------------------------------------------- absorption
def _absorption(snap):
    left, right = st.columns([1, 2.9], gap="medium")
    with left:
        h1, h2 = st.columns([1, 1], vertical_alignment="center")
        h1.markdown("**Absorption**")
        h2.button("Reset", on_click=reset_ab, key="ab_reset", icon=":material/restart_alt:", **stretch(st.button))
        st.segmented_control("Type", list(sc.AB_TYPES), key="ab_type", format_func=sc.AB_TYPES.get)
        st.markdown("**1 · High volume**")
        st.slider("Volume vs 20-day average (×)", 1.0, 5.0, step=0.1, key="ab_rvol",
                  help="2.0 = the bar traded at least double its recent average volume.")
        st.markdown("**2 · Candle**")
        st.slider("Small candle: body ≤ N × ATR", 0.1, 1.5, step=0.05, key="ab_body",
                  help="Body = |close − open|. ATR = 14-day average true range. A small body on heavy volume means "
                       "price went nowhere despite the effort.")
        st.checkbox("Small candle only (strict)", key="ab_strict",
                    help="Off: seller absorption also accepts any candle that closed at/above its open, buyer "
                         "absorption any candle closing at/below its open. On: only small candles count.")
        st.markdown("**3 · Flattening RSI**")
        st.slider("Look back (bars)", 3, 8, key="ab_rsi_l")
        st.slider("RSI may move at most (points)", 0.5, 10.0, step=0.5, key="ab_rsi_tol",
                  help="RSI now versus RSI that many bars ago.")
        st.checkbox("…and it was moving more before (decelerating)", key="ab_decel",
                    help="Requires the RSI change in the window before to be larger than in the latest window.")
        st.markdown("**Signal timing**")
        st.slider("Signal within the last N bars", 1, 5, key="ab_days", help="1 = today's bar only.")
        st.checkbox("Require a prior move into the bar", key="ab_ctx",
                    help="Seller absorption after a fall, buyer absorption after a rise (move over the 10 bars before the signal bar).")
        if st.session_state["ab_ctx"]:
            st.slider("Prior move at least (%)", 1.0, 15.0, step=0.5, key="ab_ctx_pct")
        with st.expander("Liquidity & extra filters"):
            st.select_slider("Min. avg traded value (Rp bn / day)", VALUE_OPTS, key="f_min_value_bn")
            st.number_input("Min. price (Rp)", min_value=0, step=10, key="f_min_price")
            st.slider("Hide stocks not traded for N days", 1, 30, key="f_active_days")
            st.slider("RSI (14) range", 0, 100, key="f_rsi")
    with right:
        st.pills("Quick screens", list(AB_PRESETS), key="ab_pill", on_change=_on_ab_pill)
        st.caption("**Seller absorption** (bullish): heavy volume, the candle closes at or above its open (or is small) "
                   "and RSI is flattening: selling was absorbed by buyers. **Buyer absorption** (bearish) is the mirror "
                   "image: heavy volume, close at or below the open (or small), RSI flat.")
        t1, t2 = st.columns([3, 2], vertical_alignment="bottom")
        t1.text_input("Search", key="ab_search", placeholder="Code or company name", label_visibility="collapsed")
        t2.selectbox("Sort by", ["Most recent", "Highest RVOL", "Smallest body", "Flattest RSI", "Value traded"],
                     key="ab_sort", label_visibility="collapsed")

        base_f = {k: st.session_state["f_" + k] for k in ("min_value_bn", "min_price", "active_days", "rsi")}
        base_mask, _ = sc.apply_filters(snap, base_f)
        base = snap[base_mask]
        cfg_ab = {k: st.session_state.get(k, v) for k, v in sc.AB_DEFAULTS.items()}
        cfg_ab["ab_type"] = cfg_ab["ab_type"] or "seller"
        mask, info, labels = sc.apply_absorption(base, cfg_ab)
        res = _search(base[mask], st.session_state["ab_search"])
        inf = info.loc[res.index]
        order = {"Most recent": (["bar", "rvol"], [True, False]), "Highest RVOL": (["rvol"], [False]),
                 "Smallest body": (["body"], [True]), "Flattest RSI": (["_flat"], [True]),
                 "Value traded": (["_val"], [False])}[st.session_state["ab_sort"]]
        key_df = inf.assign(_flat=inf["rsi_chg"].abs(), _val=res["value20_bn"])
        idx = key_df.sort_values(order[0], ascending=order[1], na_position="last").index
        res, inf = res.loc[idx], inf.loc[idx]

        m1, m2, m3 = st.columns(3)
        m1.metric("Stocks matching", f"{len(res):,}", f"of {len(base):,} liquid stocks", delta_color="off")
        m2.metric("Seller / buyer", f"{int((inf['kind'] == 'Seller absorption').sum())} / {int((inf['kind'] == 'Buyer absorption').sum())}")
        m3.metric("Median RVOL", f"{inf['rvol'].median():.1f}×" if len(res) else "n/a")
        st.caption("Rule: " + "  ·  ".join(labels))
        if res.empty:
            st.warning("No stock matches. Try a lower volume multiple, a larger RSI tolerance, a wider look-back, "
                       "or switch off the strict / prior-move options.")
            return
        ago = np.where(inf["bar"] == 0, "today", inf["bar"].astype(int).astype(str) + "d ago")
        show = pd.DataFrame({
            "Symbol": res["symbol"].str.replace(".JK", "", regex=False), "Name": res["name"], "Close": res["close"],
            "Signal": inf["kind"].values, "When": ago, "RVOL": inf["rvol"].values, "Body/ATR": inf["body"].values,
            "Candle": inf["candle"].values, "RSI": inf["rsi"].values, "RSI Δ": inf["rsi_chg"].values,
            "1D %": res["chg_1d"].values, "Value Rp bn/d": res["value20_bn"].values,
        }).reset_index(drop=True)
        cfg = {"Close": N(format="%.0f"), "RVOL": N(format="%.1f", help="Volume of the signal bar ÷ prior 20-day average"),
               "Body/ATR": N(format="%.2f", help="Candle body in ATRs: small = price went nowhere"),
               "RSI": N(format="%.0f", help="RSI at the signal bar"),
               "RSI Δ": N(format="%.1f", help=f"RSI change over the last {cfg_ab['ab_rsi_l']} bars at the signal bar (near 0 = flat)"),
               "1D %": N(format="%.1f"), "Value Rp bn/d": N(format="%.1f")}
        _results_block(res, show, cfg, None, "ab_table")
    st.caption("Absorption is a context signal: heavy effort with little result. Confirm on the chart (where is price "
               "relative to support, resistance and VWAP?) before acting. Not a buy or sell signal.")



# -------------------------------------------------------------- pivot points
PV_FORMULAS = """
| Type | Pivot (P) | Resistance | Support |
|---|---|---|---|
| **Standard** | (H + L + C) / 3 | R1 = 2P − L · R2 = P + (H − L) · R3 = H + 2(P − L) | S1 = 2P − H · S2 = P − (H − L) · S3 = L − 2(H − P) |
| **Fibonacci** | (H + L + C) / 3 | R1/R2/R3 = P + 0.382 / 0.618 / 1.000 × (H − L) | S1/S2/S3 = P − 0.382 / 0.618 / 1.000 × (H − L) |
| **Woodie** | (H + L + 2C) / 4 | same as Standard, using the Woodie P | same as Standard, using the Woodie P |
| **Classic** | (H + L + C) / 3 | R1 = 2P − L · R2 = P + (H − L) · R3 = P + 2(H − L) · R4 = P + 3(H − L) | S1 = 2P − H · S2 = P − (H − L) · S3 = P − 2(H − L) · S4 = P − 3(H − L) |
| **Camarilla** | (H + L + C) / 3 | Rn = C + (H − L) × 1.1 / 12, 6, 4, 2 (n = 1..4) | Sn = C − (H − L) × 1.1 / 12, 6, 4, 2 |
| **DeMark** | X / 4 | R1 = X / 2 − L | S1 = X / 2 − H |

H, L, C, O = high, low, close and open of the **previous** day / week / month. DeMark: X = H + 2L + C if C < O,
2H + L + C if C > O, H + L + 2C if C = O. The levels stay fixed for the whole current period.
"""


def _pivot(snap):
    left, right = st.columns([1, 2.9], gap="medium")
    with left:
        h1, h2 = st.columns([1, 1], vertical_alignment="center")
        h1.markdown("**Pivot points**")
        h2.button("Reset", on_click=reset_pv, key="pv_reset", icon=":material/restart_alt:", **stretch(st.button))
        st.pills("Pivot types", list(sc.PIVOT_TYPES), selection_mode="multi", key="pv_types",
                 format_func=sc.PIVOT_TYPES.get,
                 help="Standard and Fibonacci are selected by default and always rank first. Add more types to see "
                      "where they agree.")
        st.segmented_control("Pivot period", list(sc.PIVOT_PERIODS), key="pv_period", format_func=sc.PIVOT_PERIODS.get,
                             help="The pivot is calculated from the previous day / week / month.")
        st.selectbox("Level", sc.PIVOT_LEVELS, key="pv_level",
                     help="P = the pivot point itself, R = resistance above it, S = support below it. "
                          "DeMark only has P, R1 and S1.")
        st.selectbox("Condition", list(sc.PV_EVENTS), format_func=sc.PV_EVENTS.get, key="pv_event")
        if st.session_state["pv_event"].startswith("cross"):
            st.slider("Within the last N trading days", 1, 20, key="pv_days")
            st.checkbox("Still on that side today", key="pv_still",
                        help="Hides stocks that crossed and then fell back through the level.")
        if len(st.session_state.get("pv_types") or []) > 1:
            st.radio("When several types are selected", ["any", "all"], key="pv_match",
                     format_func=lambda x: "Any (best-confirmed first)" if x == "any" else "All must agree")
        with st.expander("Liquidity & extra filters"):
            st.select_slider("Min. avg traded value (Rp bn / day)", VALUE_OPTS, key="f_min_value_bn")
            st.number_input("Min. price (Rp)", min_value=0, step=10, key="f_min_price")
            st.slider("Hide stocks not traded for N days", 1, 30, key="f_active_days")
            st.slider("RSI (14)", 0, 100, key="f_rsi")
            st.slider("Relative volume at least (×)", 0.0, 5.0, step=0.1, key="f_rvol_min")
    with right:
        st.pills("Quick screens", list(PV_PRESETS), key="pv_pill", on_change=_on_pv_pill)
        c1, c2, c3 = st.columns([3, 2, 1.4], vertical_alignment="bottom")
        c1.text_input("Search", key="pv_search", placeholder="Code or company name", label_visibility="collapsed")
        c2.selectbox("Sort by", ["Best match", "Most recent cross", "Distance from level", "Value traded", "RVOL"],
                     key="pv_sort", label_visibility="collapsed")
        with c3:
            with st.popover("Formulas", **stretch(st.popover)):
                st.markdown(PV_FORMULAS)

        base_f = {k: st.session_state["f_" + k] for k in ("min_value_bn", "min_price", "active_days", "rsi", "rvol_min")}
        base_mask, _ = sc.apply_filters(snap, base_f)
        base = snap[base_mask]
        cfg_pv = {k: st.session_state.get(k, v) for k, v in sc.PV_DEFAULTS.items()}
        mask, info, labels = sc.apply_pivot(base, cfg_pv)
        types = [t for t in sc.PIVOT_TYPES if t in (cfg_pv["pv_types"] or [])] or ["std", "fib"]
        X, lvl = cfg_pv["pv_period"], cfg_pv["pv_level"]
        same = [sc.PIVOT_TYPES[t] for t in types if t in ("std", "fib", "cls", "cam")]
        if lvl == "P" and len(same) > 1:
            st.info(f"{' and '.join(same)} use the same pivot point, (H + L + C) / 3, so they always agree on **P**. "
                    "They differ on R1, R2, S1 and so on: pick one of those levels to see where Standard and "
                    "Fibonacci disagree. Woodie and DeMark have a different P.")
        res = _search(base[mask], st.session_state["pv_search"])
        inf = info.loc[res.index]
        dist = pd.concat([(res["close"] / res[f"pv_{t}_{X}_{lvl}"] - 1) * 100 for t in types], axis=1).abs().min(axis=1)
        keyf = inf.assign(_dist=dist, _val=res["value20_bn"], _rv=res["rvol"], _neg=-inf["n_match"])
        order = {"Best match": (["_neg", "recent", "_val"], [True, True, False]),
                 "Most recent cross": (["recent", "_neg"], [True, True]),
                 "Distance from level": (["_dist"], [True]), "Value traded": (["_val"], [False]),
                 "RVOL": (["_rv"], [False])}[st.session_state["pv_sort"]]
        idx = keyf.sort_values(order[0], ascending=order[1], na_position="last").index
        res, inf = res.loc[idx], inf.loc[idx]

        m1, m2, m3 = st.columns(3)
        m1.metric("Stocks matching", f"{len(res):,}", f"of {len(base):,} liquid stocks", delta_color="off")
        m2.metric("Confirmed by all selected types", f"{int((inf['n_match'] == len(types)).sum())}" if len(res) else "0")
        m3.metric("Median 1D %", f"{res['chg_1d'].median():.2f}" if len(res) else "n/a")
        st.caption("Rule: " + "  ·  ".join(labels))
        if res.empty:
            st.warning("No stock matches. Try a longer look-back, switch off 'Still on that side today', pick the "
                       "weekly or monthly period, or choose 'Any' when several types are selected.")
            return
        cols = {"Symbol": res["symbol"].str.replace(".JK", "", regex=False), "Name": res["name"], "Close": res["close"],
                "Matched": inf["types"].values, "Crossed": inf["crossed"].values}
        cfg = {"Close": N(format="%.0f")}
        for t in types:
            ab = sc.PIVOT_ABBR[t]
            lv = res[f"pv_{t}_{X}_{lvl}"]
            cols[f"{ab} {lvl}"] = lv.values
            cols[f"vs {ab} {lvl} %"] = ((res["close"] / lv - 1) * 100).values
            cfg[f"{ab} {lvl}"] = N(format="%.0f", help=f"{sc.PIVOT_TYPES[t]} {sc.PIVOT_PERIODS[X].lower()} {lvl}")
            cfg[f"vs {ab} {lvl} %"] = N(format="%.1f", help="Distance of the close from the level (+ = above)")
            if lvl != "R1" and f"pv_{t}_{X}_R1" in res:
                cols[f"{ab} R1"] = res[f"pv_{t}_{X}_R1"].values
                cfg[f"{ab} R1"] = N(format="%.0f")
            if lvl != "S1" and f"pv_{t}_{X}_S1" in res:
                cols[f"{ab} S1"] = res[f"pv_{t}_{X}_S1"].values
                cfg[f"{ab} S1"] = N(format="%.0f")
        cols["RSI"], cols["RVOL"], cols["1D %"], cols["Value Rp bn/d"] = res["rsi"].values, res["rvol"].values, res["chg_1d"].values, res["value20_bn"].values
        cfg.update({"RSI": N(format="%.0f"), "RVOL": N(format="%.1f"), "1D %": N(format="%.1f"), "Value Rp bn/d": N(format="%.1f")})
        show = pd.DataFrame(cols).reset_index(drop=True)
        _results_block(res, show, cfg, None, "pv_table", pivot_hint={"type": types[0], "per": X})
    st.caption("Pivot levels are calculated from the previous period's open, high, low and close on daily Yahoo data. "
               "A close above the pivot is a bullish bias signal, not a guarantee: confirm on the chart. Not a buy or sell signal.")


def _volume_profile(snap):
    left, right = st.columns([1, 2.9], gap="medium")
    with left:
        st.markdown("**Volume profile**")
        st.selectbox("Period", ["Q", "M"], key="vp_per", format_func=sc.PERIODS.get)
        st.selectbox("Profile", ["previous", "current"], key="vp_ref",
                     format_func={"previous": "Previous period", "current": "Current period to date"}.get)
        st.selectbox("Condition", list(sc.VP_CONDS), key="vp_cond", format_func=sc.VP_CONDS.get)
        s = st.session_state
        if s["vp_cond"].startswith(("up_", "dn_")):
            st.slider("Within the last N days", 1, 20, key="vp_days")
        if s["vp_cond"] == "near_poc":
            st.slider("Distance from POC (%)", 0.5, 10.0, step=0.5, key="vp_tol")
        st.select_slider("Min. traded value (Rp bn / day)", VALUE_OPTS, key="f_min_value_bn")
        st.number_input("Min. price (Rp)", min_value=0, step=10, key="f_min_price")
    with right:
        base = snap[sc.apply_filters(snap, {k: st.session_state["f_" + k] for k in ("min_value_bn", "min_price", "active_days")})[0]]
        P, ref = s["vp_per"], s["vp_ref"]
        res = base[sc.apply_vp(base, P, ref, s["vp_cond"], s["vp_days"], s["vp_tol"])].sort_values("value20_bn", ascending=False)
        st.caption(f"{len(res)} of {len(base)} liquid stocks")
        if res.empty:
            st.info("No matches.")
            return
        pre = ("vp" if ref == "current" else "pvp") + P
        show = pd.DataFrame({"Symbol": res["symbol"].str.replace(".JK", "", regex=False), "Name": res["name"],
                             "Close": res["close"], "POC": res[f"{pre}_poc"], "VAH": res[f"{pre}_vah"], "VAL": res[f"{pre}_val"],
                             "vs POC %": (res["close"] / res[f"{pre}_poc"] - 1) * 100, "RSI": res["rsi"],
                             "RVOL": res["rvol"], "Value Rp bn/d": res["value20_bn"]}).reset_index(drop=True)
        cfg = {k: N(format="%.0f") for k in ("Close", "POC", "VAH", "VAL", "RSI")}
        cfg.update({k: N(format="%.1f") for k in ("vs POC %", "RVOL", "Value Rp bn/d")})
        _results_block(res, show, cfg, None, "vp_table")


def _sweep(snap):
    s = st.session_state
    left, right = st.columns([1, 2.9], gap="medium")
    with left:
        st.markdown("**Support sweep (long)**")
        st.pills("Support", list(sc.SUPPORTS), selection_mode="multi", key="sw_sup", format_func=sc.SUPPORTS.get)
        st.slider("Sweep within the last N days", 1, 5, key="sw_days")
        st.slider("Lower wick at least (% of bar range)", 0, 80, step=5, key="sw_wick")
        st.slider("Volume at least (x 20-day average)", 0.0, 4.0, step=0.1, key="sw_rvol")
        st.select_slider("Min. traded value (Rp bn / day)", VALUE_OPTS, key="f_min_value_bn")
        st.number_input("Min. price (Rp)", min_value=0, step=10, key="f_min_price")
    with right:
        st.caption("Price traded below support, closed back above it, and is still above.")
        base = snap[sc.apply_filters(snap, {k: s["f_" + k] for k in ("min_value_bn", "min_price", "active_days")})[0]]
        mask, info = sc.apply_sweep(base, s["sw_sup"] or list(sc.SUPPORTS), s["sw_days"], s["sw_wick"] / 100, s["sw_rvol"])
        inf = info[mask].sort_values(["ago", "n", "rvol"], ascending=[True, False, False])
        res = base.loc[inf.index]
        st.caption(f"{len(res)} of {len(base)} liquid stocks")
        if res.empty:
            st.info("No matches. Try a longer window or a smaller wick.")
            return
        show = pd.DataFrame({"Symbol": res["symbol"].str.replace(".JK", "", regex=False), "Name": res["name"],
                             "Close": res["close"], "Support swept": inf["names"], "Level": inf["level"],
                             "Days ago": inf["ago"], "Depth %": inf["depth"], "Wick %": inf["wick"], "RVOL": inf["rvol"],
                             "RSI": res["rsi"], "Value Rp bn/d": res["value20_bn"]}).reset_index(drop=True)
        cfg = {k: N(format="%.0f") for k in ("Close", "Level", "Days ago", "Wick %", "RSI")}
        cfg.update({k: N(format="%.1f") for k in ("Depth %", "RVOL", "Value Rp bn/d")})
        _results_block(res, show, cfg, None, "sw_table")


# -------------------------------------------------------------------- page
def render(db, demo, names):
    universe = list(names.keys())
    info = _ensure(db, demo, universe)
    if info is None:
        return
    snap = _snap(db, info["at"])
    _status_row(db, demo, universe, info)
    mode = st.session_state.get("scr_mode") or "Screener"
    if mode == "VWAP deviation":
        _vwap_dev(snap)
    elif mode == "Absorption":
        _absorption(snap)
    elif mode == "Volume profile":
        _volume_profile(snap)
    elif mode == "Support sweep":
        _sweep(snap)
    elif mode == "Pivot points":
        _pivot(snap)
    else:
        _general(snap)
