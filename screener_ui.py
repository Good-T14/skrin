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

BUILD = "2026-12-18.2"
VALUE_OPTS = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0]
FILTER_KEYS = ["f_" + k for k in sc.FILTER_DEFAULTS]
UI_DEFAULTS = {"scr_mode": "Screener", "preset_pill": None, "scr_view": "Overview", "scr_search": "",
               "scr_sort": "Value traded", "scr_asc": False,
               "vd_pill": None, "vd_search": "", "vd_sort": "Most stretched", **sc.VD_DEFAULTS}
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
        for k, val in {**sc.VD_DEFAULTS, **VD_PRESETS[v]}.items():
            st.session_state[k] = val


def reset_vd():
    for k, v in sc.VD_DEFAULTS.items():
        st.session_state[k] = v
    st.session_state["vd_pill"] = None


def goto_chart(sym, results=None, vwap_period=None):
    """Callback: switch to the chart view on `sym`, remembering the result list for prev/next."""
    st.session_state["cur_sym"] = sym
    st.session_state["sym_box"] = sym
    st.session_state["view"] = "Chart"
    st.session_state["results"] = list(results or [])
    st.session_state["open_vwap"] = vwap_period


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
    c0, c1, c2, c3 = st.columns([3.2, 5, 1.5, 1.5], vertical_alignment="center")
    with c0:
        st.segmented_control("Mode", ["Screener", "VWAP deviation"], key="scr_mode", label_visibility="collapsed")
    age_h = (time.time() - info["at"]) / 3600 if info["at"] else 999
    c1.caption(f"**{info['n']:,} stocks** · latest prices **{info['last']}** · calculated {_ago(info['at'])}"
               + ("  ·  ⚠️ over a day old: press *Update data*" if age_h > 20 else ""))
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
def _results_block(res, show, cfg, vw_hint, key):
    """Table with row selection + 'open in chart' + CSV."""
    event = st.dataframe(show, hide_index=True, column_config=cfg, on_select="rerun", selection_mode="single-row",
                         key=key, height=min(640, 36 * (len(show) + 1) + 3), **stretch(st.dataframe))
    sel = list(event.selection.rows) if event is not None and event.selection else []
    syms = list(res["symbol"])
    b1, b2, b3 = st.columns([2.4, 1.6, 6], vertical_alignment="center")
    if sel and sel[0] < len(syms):
        s = syms[sel[0]]
        b1.button(f"Open {data.label(s)} in chart", type="primary", on_click=goto_chart, args=(s, syms, vw_hint),
                  key=key + "_open", **stretch(st.button))
    else:
        b1.button("Open first result in chart", type="primary", on_click=goto_chart, args=(syms[0], syms, vw_hint),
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
        if st.session_state["vd_rule"] in ("touch", "bounce"):
            st.slider("Look back (trading days)", 1, 20, key="vd_days")
        if st.session_state.get("vd_q") and st.session_state.get("vd_y"):
            st.radio("When both are set", ["all", "any"], key="vd_combine", horizontal=True,
                     format_func=lambda x: "Match both" if x == "all" else "Match either")
        st.slider("Min. trading days in the period", 0, 60, key="vd_minbars",
                  help="Right after a reset (new quarter / year) the VWAP rests on only a few days, so its bands "
                       "are unreliable. This hides stocks whose current period is shorter than this.")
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
        t2.selectbox("Sort by", ["Most stretched", "Value traded", "RSI", "1D change"], key="vd_sort",
                     label_visibility="collapsed")

        base_f = {k: st.session_state["f_" + k] for k in ("min_value_bn", "min_price", "active_days", "rsi", "rvol_min")}
        base_mask, _ = sc.apply_filters(snap, base_f)
        base = snap[base_mask]
        cfg_vd = _vd_config()
        cfg_vd["vd_side"] = cfg_vd["vd_side"] or "below"
        dev_mask, labels = sc.apply_vwap_dev(base, cfg_vd)
        res = _search(base[dev_mask], st.session_state["vd_search"])

        # --- how the market is distributed around each VWAP
        with st.expander("Where does the market sit? (stocks per VWAP zone)", expanded=False):
            c1, c2 = st.columns(2)
            pc = st.column_config.ProgressColumn("Share %", min_value=0, max_value=100, format="%.0f")
            for col, P in ((c1, "Q"), (c2, "Y")):
                col.markdown(f"**{sc.PERIODS[P]} VWAP**")
                col.dataframe(_zone_table(base, P, cfg_vd["vd_minbars"]), hide_index=True, column_config={"Share %": pc},
                              **stretch(st.dataframe))

        active = [P for P, k in (("Q", cfg_vd["vd_q"]), ("Y", cfg_vd["vd_y"])) if k]
        z0 = f"z_{active[0] if active else 'Q'}"
        sort = st.session_state["vd_sort"]
        if sort == "Most stretched":
            res = res.sort_values(z0, ascending=below, na_position="last")
        else:
            col, asc = {"Value traded": ("value20_bn", False), "RSI": ("rsi", True), "1D change": ("chg_1d", False)}[sort]
            res = res.sort_values(col, ascending=asc, na_position="last")

        m1, m2, m3 = st.columns(3)
        m1.metric("Stocks matching", f"{len(res):,}", f"of {len(base):,} liquid stocks", delta_color="off")
        m2.metric("Median RSI", f"{res['rsi'].median():.0f}" if len(res) else "n/a")
        m3.metric("Median 1D %", f"{res['chg_1d'].median():.2f}" if len(res) else "n/a")
        st.caption("Rule: " + (" ".join(labels) if labels else "no VWAP condition selected (showing all liquid stocks)"))
        if res.empty:
            st.warning("No stock matches. Try a shallower band (e.g. −1σ), a shorter 'min. trading days', "
                       "or 'Match either'.")
            return

        # --- table: both anchors, band prices on the chosen side
        shown = active or ["Q", "Y"]
        cols = {"Symbol": res["symbol"].str.replace(".JK", "", regex=False), "Name": res["name"], "Close": res["close"]}
        cfg = {"Close": N(format="%.0f")}
        bp = "bl" if below else "bu"
        for P in shown:
            cols[f"σ {P}"] = res[f"z_{P}"]
            cols[f"Zone {P}"] = sc.zone_label(res[f"z_{P}"]).values
            cols[f"VWAP {P}"] = res[f"vwap_{P}"]
            for k in (1, 2, 3):
                cols[f"{sg}{k}σ {P}"] = res[f"{bp}{k}_{P}"]
                cfg[f"{sg}{k}σ {P}"] = N(format="%.0f", help=f"{sc.PERIODS[P]} VWAP {sg}{k}σ band price")
            cols[f"Days {P}"] = res[f"nb_{P}"]
            cfg[f"σ {P}"] = N(format="%.2f", help=f"Position in {sc.PERIODS[P].lower()}-VWAP deviations")
            cfg[f"VWAP {P}"] = N(format="%.0f")
            cfg[f"Days {P}"] = N(format="%.0f", help="Trading days since this VWAP restarted")
        cols["RSI"], cols["RVOL"], cols["1D %"], cols["Value Rp bn/d"] = res["rsi"], res["rvol"], res["chg_1d"], res["value20_bn"]
        cfg.update({"RSI": N(format="%.0f"), "RVOL": N(format="%.1f"), "1D %": N(format="%.1f"),
                    "Value Rp bn/d": N(format="%.1f")})
        show = pd.DataFrame(cols).reset_index(drop=True)
        _results_block(res, show, cfg, shown[0], "vd_table")
    st.caption("A price below the −2σ band is statistically stretched versus that period's VWAP. That can mean an "
               "oversold bounce or a genuine breakdown, so check the chart. Not a buy or sell signal.")


# -------------------------------------------------------------------- page
def render(db, demo, names):
    universe = list(names.keys())
    info = _ensure(db, demo, universe)
    if info is None:
        return
    snap = _snap(db, info["at"])
    _status_row(db, demo, universe, info)
    if (st.session_state.get("scr_mode") or "Screener") == "VWAP deviation":
        _vwap_dev(snap)
    else:
        _general(snap)
