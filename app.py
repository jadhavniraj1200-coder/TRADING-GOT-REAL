import csv
import datetime as dt
import os
from zoneinfo import ZoneInfo
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_engine import initialize_upstox, _fetch_upstox_candles, get_market_data
from alert_engine import build_fno_trade_plan

st.set_page_config(
    page_title="F&O Live Signal Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

IST = ZoneInfo("Asia/Kolkata")
LOG_FILE = "signals_log.csv"
WATCHLIST = [
    {"symbol": "NSE_INDEX|Nifty 50", "name": "NIFTY", "lot_size": 65, "strike_step": 50},
    {"symbol": "NSE_INDEX|Nifty Bank", "name": "BANKNIFTY", "lot_size": 30, "strike_step": 100},
]

st.markdown(
    """
    <style>
    .signal-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
    .badge-buy {
        background: #065f46;
        color: #6ee7b7;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.9rem;
    }
    .badge-wait {
        background: #374151;
        color: #fbbf24;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.9rem;
    }
    .status-banner {
        padding: 10px 16px;
        border-radius: 8px;
        font-weight: 600;
        margin-bottom: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_nse_session_status(now_ist: dt.datetime) -> tuple[str, str, str]:
    if now_ist.weekday() >= 5:
        return ("NSE CLOSED (Weekend)", "#374151", "#e5e7eb")

    cur_t = now_ist.time()
    pre_open = dt.time(9, 0)
    mkt_open = dt.time(9, 15)
    vwap_start = dt.time(15, 0)
    intraday_cutoff = dt.time(15, 15)
    cash_expiry_close = dt.time(15, 30)
    fno_close = dt.time(15, 45)

    if cur_t < pre_open:
        return ("PRE-MARKET (Opens 09:15 IST)", "#1e3a8a", "#bfdbfe")
    if pre_open <= cur_t < mkt_open:
        return ("PRE-OPEN SESSION (09:00–09:15 IST)", "#1e3a8a", "#bfdbfe")
    if mkt_open <= cur_t < vwap_start:
        return ("NSE LIVE SESSION (Active Intraday Window)", "#065f46", "#6ee7b7")
    if vwap_start <= cur_t < intraday_cutoff:
        return ("SETTLEMENT VWAP WINDOW (15:00–15:30 IST) — Square off intraday by 15:15", "#78350f", "#fde68a")
    if intraday_cutoff <= cur_t < cash_expiry_close:
        return ("EXPIRY CUTOFF WARNING — Expiring index contracts close at 15:30 IST", "#7f1d1d", "#fecaca")
    if cash_expiry_close <= cur_t < fno_close:
        return ("EXTENDED F&O WINDOW (15:30–15:45 IST) — Non-expiring contracts only", "#78350f", "#fde68a")
    return ("NSE SESSION CLOSED (Quotes are End-of-Day)", "#374151", "#e5e7eb")


def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    return (
        df.set_index("timestamp")
        .resample(rule, origin="start_day")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
        .reset_index()
    )


def _append_log(plan):
    file_exists = os.path.isfile(LOG_FILE)
    row = {
        "timestamp_ist": dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"),
        "underlying": plan.underlying,
        "signal": plan.signal,
        "confidence_pct": plan.confidence_score,
        "contract": plan.contract_symbol,
        "spot": plan.spot_price,
        "option_ltp": plan.option_ltp,
        "entry": plan.entry,
        "stop_loss": plan.stop_loss,
        "target": plan.target,
        "lot_size": plan.lot_size,
        "max_risk_inr": plan.max_risk_inr,
        "ai_note": plan.ai_note.replace("\n", " "),
    }
    with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def _build_candle_chart(m15_df: pd.DataFrame, title: str) -> go.Figure:
    plot_df = m15_df.tail(45).copy()
    plot_df["ema9"] = plot_df["close"].ewm(span=9, adjust=False).mean()
    plot_df["ema21"] = plot_df["close"].ewm(span=21, adjust=False).mean()

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=plot_df["timestamp"],
            open=plot_df["open"],
            high=plot_df["high"],
            low=plot_df["low"],
            close=plot_df["close"],
            name="15m Price",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["timestamp"],
            y=plot_df["ema9"],
            mode="lines",
            name="EMA 9",
            line=dict(color="#38bdf8", width=1.6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["timestamp"],
            y=plot_df["ema21"],
            mode="lines",
            name="EMA 21",
            line=dict(color="#f59e0b", width=1.6),
        )
    )
    fig.update_layout(
        title=title,
        template="plotly_dark",
        height=340,
        margin=dict(l=10, r=10, t=38, b=10),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


with st.sidebar:
    st.header("Scanner Controls")
    auto_refresh = st.toggle("Live Auto-Refresh", value=True)
    refresh_sec = st.selectbox("Refresh Interval (sec)", [30, 60, 120], index=1)
    use_ai = st.toggle("Groq AI Confirmation", value=True)
    log_enabled = st.toggle("Log Signals to CSV", value=True)
    if st.button("Refresh Now", use_container_width=True):
        st.rerun()
    st.divider()
    st.caption("Execution: Signal-Only (Safe Mode)")
    st.caption("Cash & Expiry Close: 15:30 IST")
    st.caption("Non-Expiring F&O Close: 15:45 IST")


st.title("F&O Live Signal Terminal")

try:
    session = initialize_upstox()
except Exception as auth_err:
    st.error(f"Upstox Initialization Error: {auth_err}")
    st.stop()


def render_dashboard():
    now_ist = dt.datetime.now(IST)
    status_text, bg_hex, fg_hex = _get_nse_session_status(now_ist)
    st.markdown(
        f"""
        <div class="status-banner" style="background:{bg_hex}; color:{fg_hex}; display:flex; justify-content:space-between;">
            <span>{status_text}</span>
            <span>{now_ist.strftime('%d %b %Y, %I:%M:%S %p IST')}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(len(WATCHLIST))
    for idx, item in enumerate(WATCHLIST):
        sym = item["symbol"]
        with cols[idx]:
            try:
                raw_1m = _fetch_upstox_candles(session, sym, "1minute", 5)
                raw_30m = _fetch_upstox_candles(session, sym, "30minute", 20)
                m15 = _resample_ohlcv(raw_1m, "15min")
                h4 = _resample_ohlcv(raw_30m, "4h")
                summary = get_market_data(sym, session)

                plan = build_fno_trade_plan(
                    session=session,
                    underlying_key=sym,
                    name=item["name"],
                    m15_df=m15,
                    h4_df=h4,
                    market_summary=summary,
                    use_ai_confirmation=use_ai,
                    lot_size=item["lot_size"],
                    strike_step=item["strike_step"],
                )

                if log_enabled:
                    sig_key = f"{plan.signal}|{plan.contract_symbol}|{round(plan.option_ltp, 1)}"
                    if st.session_state.get(f"last_{sym}") != sig_key:
                        _append_log(plan)
                        st.session_state[f"last_{sym}"] = sig_key

                is_buy = plan.signal.startswith("BUY")
                badge_cls = "badge-buy" if is_buy else "badge-wait"

                st.markdown(
                    f"""
                    <div class="signal-card">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-size:1.2rem; font-weight:700;">{plan.underlying} &nbsp;|&nbsp; Spot: {plan.spot_price:,.2f}</span>
                            <span class="{badge_cls}">{plan.signal} ({plan.confidence_score}%)</span>
                        </div>
                        <div style="margin-top:8px; font-size:1.02rem; color:#93c5fd; font-weight:600;">
                            Contract: {plan.contract_symbol}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Option LTP", f"₹{plan.option_ltp:.2f}")
                m2.metric("Stop Loss", f"₹{plan.stop_loss:.2f}")
                m3.metric("Target", f"₹{plan.target:.2f}")
                m4.metric("Max Risk / Lot", f"₹{plan.max_risk_inr:,.0f}")

                st.info(
                    f"**Lot Size:** {plan.lot_size} | **Capital/Lot:** ₹{plan.capital_required:,.2f}\n\n"
                    f"**Reason:** {plan.reason}\n\n"
                    f"**AI Check:** {plan.ai_note or 'Disabled'}\n\n"
                    f"**Exit Plan:** {plan.exit_guidance}"
                )

                if not m15.empty:
                    st.plotly_chart(
                        _build_candle_chart(m15, f"{plan.underlying} — 15m Chart (EMA 9 / EMA 21)"),
                        use_container_width=True,
                        key=f"chart_{sym}_{now_ist.timestamp()}",
                    )
            except Exception as err:
                st.error(f"{item['name']} Error: {err}")

    st.divider()
    st.subheader("Signal Analytics & Recent Log")
    if os.path.isfile(LOG_FILE):
        full_df = pd.read_csv(LOG_FILE)
        total_scans = len(full_df)
        buy_signals = int(full_df["signal"].astype(str).str.startswith("BUY").sum())
        avg_conf = float(full_df["confidence_pct"].mean()) if total_scans > 0 else 0.0
        ai_confirmed = int(full_df["ai_note"].astype(str).str.upper().str.startswith("CONFIRM").sum())

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Logged Signals", total_scans)
        s2.metric("Active BUY Triggers", buy_signals)
        s3.metric("Avg Confluence", f"{avg_conf:.1f}%")
        s4.metric("AI Confirmed", ai_confirmed)

        st.dataframe(full_df.tail(15).iloc[::-1], use_container_width=True, hide_index=True)
    else:
        st.caption("No signals logged yet.")


if auto_refresh:
    @st.fragment(run_every=f"{refresh_sec}s")
    def live_fragment():
        render_dashboard()

    live_fragment()
else:
    render_dashboard()
