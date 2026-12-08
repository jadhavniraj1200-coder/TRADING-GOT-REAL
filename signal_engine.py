import numpy as np
import pandas as pd
from ai_brain import get_ai_decision


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean().bfill()


def _compute_vwap(df: pd.DataFrame) -> pd.Series:
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].replace(0, np.nan)
    cum_pv = (typical_price * vol).cumsum()
    cum_v = vol.cumsum()
    vwap = cum_pv / cum_v
    return vwap.fillna(df["close"])


def evaluate_technical_strategies(df_15m: pd.DataFrame, df_4h: pd.DataFrame | None = None) -> dict:
    if df_15m is None or df_15m.empty or len(df_15m) < 20:
        return {
            "consensus_signal": "HOLD",
            "confidence": 0.0,
            "strategy_votes": {},
            "indicators": {},
        }

    df = df_15m.copy().sort_values("timestamp").reset_index(drop=True)
    close = df["close"].astype(float)
    ema_fast = close.ewm(span=9, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()
    rsi = _compute_rsi(close, period=14)
    atr = _compute_atr(df, period=14)
    vwap = _compute_vwap(df) if "volume" in df.columns else close

    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) > 1 else last_close
    fast_now, slow_now = float(ema_fast.iloc[-1]), float(ema_slow.iloc[-1])
    fast_prev, slow_prev = float(ema_fast.iloc[-2]), float(ema_slow.iloc[-2])
    rsi_now = float(rsi.iloc[-1])
    atr_now = float(atr.iloc[-1])
    vwap_now = float(vwap.iloc[-1])

    votes: dict[str, str] = {}

    if fast_now > slow_now and fast_prev <= slow_prev:
        votes["ema_crossover"] = "BUY"
    elif fast_now < slow_now and fast_prev >= slow_prev:
        votes["ema_crossover"] = "SELL"
    elif fast_now > slow_now and last_close > fast_now:
        votes["ema_crossover"] = "BUY"
    elif fast_now < slow_now and last_close < fast_now:
        votes["ema_crossover"] = "SELL"
    else:
        votes["ema_crossover"] = "HOLD"

    if rsi_now < 30.0:
        votes["rsi_14"] = "BUY"
    elif rsi_now > 70.0:
        votes["rsi_14"] = "SELL"
    elif rsi_now >= 55.0 and last_close > prev_close:
        votes["rsi_14"] = "BUY"
    elif rsi_now <= 45.0 and last_close < prev_close:
        votes["rsi_14"] = "SELL"
    else:
        votes["rsi_14"] = "HOLD"

    if last_close > vwap_now and prev_close <= vwap_now:
        votes["vwap_breakout"] = "BUY"
    elif last_close < vwap_now and prev_close >= vwap_now:
        votes["vwap_breakout"] = "SELL"
    elif last_close > vwap_now and fast_now > slow_now:
        votes["vwap_breakout"] = "BUY"
    elif last_close < vwap_now and fast_now < slow_now:
        votes["vwap_breakout"] = "SELL"
    else:
        votes["vwap_breakout"] = "HOLD"

    if df_4h is not None and not df_4h.empty and len(df_4h) >= 5:
        h4_close = df_4h["close"].astype(float)
        h4_ema = h4_close.ewm(span=5, adjust=False).mean()
        if float(h4_close.iloc[-1]) > float(h4_ema.iloc[-1]):
            votes["htf_4h_trend"] = "BUY"
        elif float(h4_close.iloc[-1]) < float(h4_ema.iloc[-1]):
            votes["htf_4h_trend"] = "SELL"
        else:
            votes["htf_4h_trend"] = "HOLD"

    buy_count = sum(1 for v in votes.values() if v == "BUY")
    sell_count = sum(1 for v in votes.values() if v == "SELL")
    total_voters = max(1, len(votes))

    if buy_count > sell_count and buy_count >= 2:
        consensus = "BUY"
        confidence = round(buy_count / total_voters, 2)
    elif sell_count > buy_count and sell_count >= 2:
        consensus = "SELL"
        confidence = round(sell_count / total_voters, 2)
    else:
        consensus = "HOLD"
        confidence = round(max(buy_count, sell_count) / total_voters, 2)

    return {
        "consensus_signal": consensus,
        "confidence": confidence,
        "strategy_votes": votes,
        "indicators": {
            "ltp": round(last_close, 2),
            "ema_9": round(fast_now, 2),
            "ema_21": round(slow_now, 2),
            "rsi_14": round(rsi_now, 2),
            "vwap": round(vwap_now, 2),
            "atr_14": round(atr_now, 2),
        },
    }


def generate_trading_signal(
    symbol: str,
    market_data_summary: str,
    df_15m: pd.DataFrame | None = None,
    df_4h: pd.DataFrame | None = None,
    use_ai_confirmation: bool = True,
) -> dict:
    tech = evaluate_technical_strategies(df_15m=df_15m, df_4h=df_4h) if df_15m is not None else {
        "consensus_signal": "HOLD",
        "confidence": 0.0,
        "strategy_votes": {},
        "indicators": {},
    }

    ai_signal = None
    if use_ai_confirmation:
        enriched_prompt = (
            f"{market_data_summary}\n\n"
            f"Strategy Indicator Snapshot: {tech.get('indicators', {})}\n"
            f"Rule Votes: {tech.get('strategy_votes', {})}"
        )
        ai_signal = get_ai_decision(enriched_prompt).strip().upper()

    rule_sig = tech["consensus_signal"]
    if use_ai_confirmation and ai_signal in ("BUY", "SELL", "HOLD"):
        if rule_sig == ai_signal:
            final_signal = rule_sig
        elif rule_sig == "HOLD" and ai_signal in ("BUY", "SELL"):
            final_signal = ai_signal
        elif ai_signal == "HOLD":
            final_signal = "HOLD"
        else:
            final_signal = "HOLD"
    else:
        final_signal = rule_sig

    return {
        "symbol": symbol,
        "signal": final_signal,
        "rule_signal": rule_sig,
        "ai_signal": ai_signal,
        "confidence": tech["confidence"],
        "strategy_votes": tech["strategy_votes"],
        "indicators": tech["indicators"],
        "execution_enabled": False,
    }