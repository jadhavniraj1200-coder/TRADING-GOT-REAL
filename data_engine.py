import datetime as dt
from urllib.parse import quote
import pandas as pd
import requests
import os

def _load_upstox_token() -> str:
    try:
        import streamlit as st
        if "UPSTOX_ACCESS_TOKEN" in st.secrets:
            return str(st.secrets["UPSTOX_ACCESS_TOKEN"]).strip()
    except Exception:
        pass
    env_tok = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    if env_tok:
        return env_tok
    try:
        from config import UPSTOX_ACCESS_TOKEN as _cfg_tok
        return str(_cfg_tok or "").strip()
    except Exception:
        return ""

UPSTOX_ACCESS_TOKEN = _load_upstox_token()
BASE_URL = "https://api.upstox.com/v2"


def initialize_upstox() -> dict:
    token = UPSTOX_ACCESS_TOKEN.strip()
    if not token or token == "paste_your_generated_upstox_token_here":
        raise ValueError("UPSTOX_ACCESS_TOKEN is missing or placeholder in config.py")

    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
    }
    return {
        "headers": headers,
        "profile": {"status": "market_data_only"},
    }


def _fetch_upstox_candles(session: dict, instrument_key: str, interval: str, lookback_days: int) -> pd.DataFrame:
    encoded_key = quote(instrument_key, safe="")
    to_date = dt.date.today().strftime("%Y-%m-%d")
    from_date = (dt.date.today() - dt.timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    hist_url = f"{BASE_URL}/historical-candle/{encoded_key}/{interval}/{to_date}/{from_date}"
    hist_resp = requests.get(hist_url, headers=session["headers"], timeout=10)
    hist_resp.raise_for_status()
    candles = hist_resp.json().get("data", {}).get("candles", [])

    intraday_url = f"{BASE_URL}/historical-candle/intraday/{encoded_key}/{interval}"
    intra_resp = requests.get(intraday_url, headers=session["headers"], timeout=10)
    if intra_resp.status_code == 200:
        intra_candles = intra_resp.json().get("data", {}).get("candles", [])
        candles = intra_candles + candles

    if not candles:
        return pd.DataFrame()

    df = pd.DataFrame(candles, columns=["timestamp", "open", "high", "low", "close", "volume", "oi"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return df


def _format_candles(label: str, df: pd.DataFrame) -> str:
    if df.empty:
        return f"{label}: No candle data available."
    lines = [f"{label} (Last {len(df)} candles):"]
    for _, row in df.iterrows():
        ts = row["timestamp"].strftime("%Y-%m-%d %H:%M")
        lines.append(
            f"  [{ts}] O: {row['open']:.2f} | H: {row['high']:.2f} | L: {row['low']:.2f} | C: {row['close']:.2f}"
        )
    return "\n".join(lines)


def get_market_data(symbol: str, session: dict | None = None) -> str:
    active_session = session or initialize_upstox()

    raw_30m = _fetch_upstox_candles(active_session, instrument_key=symbol, interval="30minute", lookback_days=20)
    if not raw_30m.empty:
        h4_df = (
            raw_30m.set_index("timestamp")
            .resample("4h", origin="start_day")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
            .dropna()
            .tail(10)
            .reset_index()
        )
    else:
        h4_df = pd.DataFrame()

    raw_1m = _fetch_upstox_candles(active_session, instrument_key=symbol, interval="1minute", lookback_days=5)
    if not raw_1m.empty:
        m15_df = (
            raw_1m.set_index("timestamp")
            .resample("15min", origin="start_day")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
            .dropna()
            .tail(10)
            .reset_index()
        )
    else:
        m15_df = pd.DataFrame()

    h4_summary = _format_candles("4-Hour", h4_df)
    m15_summary = _format_candles("15-Minute", m15_df)
    return f"Symbol: {symbol}\n{h4_summary}\n\n{m15_summary}"

