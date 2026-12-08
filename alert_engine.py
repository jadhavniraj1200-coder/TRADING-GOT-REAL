from dataclasses import dataclass
import datetime as dt
import pandas as pd
import requests
from ai_brain import get_ai_decision

OPTION_CHAIN_URL = "https://api.upstox.com/v2/option/chain"
CONTRACTS_URL = "https://api.upstox.com/v2/option/contract"


@dataclass
class FnOTradePlan:
    underlying: str
    spot_price: float
    signal: str
    contract_symbol: str
    instrument_key: str
    option_ltp: float
    entry: float
    stop_loss: float
    target: float
    lot_size: int
    capital_required: float
    max_risk_inr: float
    confidence_score: int
    reason: str
    exit_guidance: str
    ai_note: str = ""


def _compute_rsi(series: pd.Series, period: int = 14) -> float:
    if len(series) < period + 1:
        return 50.0
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, 1e-9)
    val = (100 - (100 / (1 + rs))).iloc[-1]
    return float(val) if pd.notna(val) else 50.0


def _compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    if len(df) < 2:
        return 25.0
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period).mean().iloc[-1]
    return float(atr) if pd.notna(atr) and atr > 0 else 25.0


def _compute_session_vwap(df: pd.DataFrame) -> float:
    if df is None or df.empty or "volume" not in df.columns:
        return float(df["close"].iloc[-1])
    last_day = df["timestamp"].dt.date.iloc[-1]
    day_df = df[df["timestamp"].dt.date == last_day]
    if day_df.empty or day_df["volume"].sum() <= 0:
        return float(df["close"].iloc[-1])
    typical_price = (day_df["high"] + day_df["low"] + day_df["close"]) / 3.0
    return float((typical_price * day_df["volume"]).sum() / day_df["volume"].sum())


def _get_active_expiries(session: dict, underlying_key: str) -> list[str]:
    resp = requests.get(
        CONTRACTS_URL,
        headers=session["headers"],
        params={"instrument_key": underlying_key},
        timeout=10,
    )
    resp.raise_for_status()
    contracts = resp.json().get("data", [])
    today_str = dt.date.today().strftime("%Y-%m-%d")
    expiries = sorted({c["expiry"] for c in contracts if c.get("expiry", "") >= today_str})
    if not expiries:
        raise ValueError("No active F&O expiry contracts returned by Upstox.")
    return expiries


def _fetch_quality_option(
    session: dict, underlying_key: str, spot: float, option_type: str, step: int = 50
) -> dict:
    expiries = _get_active_expiries(session, underlying_key)
    atm_strike = round(spot / step) * step

    for idx, expiry in enumerate(expiries[:2]):
        resp = requests.get(
            OPTION_CHAIN_URL,
            headers=session["headers"],
            params={"instrument_key": underlying_key, "expiry_date": expiry},
            timeout=10,
        )
        resp.raise_for_status()
        chain = resp.json().get("data", [])
        if not chain:
            continue

        best_row = min(chain, key=lambda r: abs(float(r.get("strike_price", 0)) - atm_strike))
        strike = int(float(best_row["strike_price"]))
        leg_key = "call_options" if option_type == "CE" else "put_options"
        leg = best_row.get(leg_key, {})
        market_data = leg.get("market_data", {})
        ltp = float(market_data.get("ltp") or 0.0)
        inst_key = leg.get("instrument_key", "")
        iv = float(leg.get("option_greeks", {}).get("iv") or 0.0)
        delta = float(leg.get("option_greeks", {}).get("delta") or (0.5 if option_type == "CE" else -0.5))

        # Avoid expiry-day penny options (< Rs 45) prone to rapid theta decay
        if ltp >= 45.0 or idx == len(expiries[:2]) - 1:
            return {
                "expiry": expiry,
                "strike": strike,
                "option_type": option_type,
                "instrument_key": inst_key,
                "ltp": ltp,
                "iv": iv,
                "delta": delta,
            }

    raise ValueError("Unable to fetch valid option contract.")


def build_fno_trade_plan(
    session: dict,
    underlying_key: str,
    name: str,
    m15_df: pd.DataFrame,
    h4_df: pd.DataFrame,
    market_summary: str,
    use_ai_confirmation: bool = True,
    lot_size: int = 65,
    strike_step: int = 50,
) -> FnOTradePlan:
    closes = m15_df["close"].astype(float)
    spot = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2]) if len(closes) >= 2 else spot
    ema9 = float(closes.ewm(span=9, adjust=False).mean().iloc[-1])
    ema21 = float(closes.ewm(span=21, adjust=False).mean().iloc[-1])
    rsi = _compute_rsi(closes, 14)
    atr = _compute_atr(m15_df, 14)
    vwap = _compute_session_vwap(m15_df)
    has_volume = m15_df["volume"].sum() > 0

    htf_bias = "NEUTRAL"
    if h4_df is not None and len(h4_df) >= 2:
        h4_c = h4_df["close"].astype(float)
        h4_f = float(h4_c.ewm(span=9, adjust=False).mean().iloc[-1])
        h4_s = float(h4_c.ewm(span=21, adjust=False).mean().iloc[-1])
        htf_bias = "BULLISH" if h4_f > h4_s else ("BEARISH" if h4_f < h4_s else "NEUTRAL")

    # Multi-factor confluence scoring (0-100)
    bull_checks = [
        ema9 > ema21,
        spot > ema9 and prev_close > ema21,
        52.0 <= rsi <= 68.0,
        htf_bias == "BULLISH",
        (spot >= vwap) if has_volume else True,
    ]
    bear_checks = [
        ema9 < ema21,
        spot < ema9 and prev_close < ema21,
        32.0 <= rsi <= 48.0,
        htf_bias == "BEARISH",
        (spot <= vwap) if has_volume else True,
    ]

    bull_score = int(round(sum(bull_checks) / len(bull_checks) * 100))
    bear_score = int(round(sum(bear_checks) / len(bear_checks) * 100))

    if bull_score >= 80 and all(bull_checks[:4]):
        signal = "BUY CE"
        opt_type = "CE"
        confidence = bull_score
        reason = (
            f"High-confluence BULLISH ({confidence}%): Spot {spot:.1f} > EMA9 {ema9:.1f} > EMA21 {ema21:.1f}, "
            f"RSI14={rsi:.1f}, HTF={htf_bias}."
        )
    elif bear_score >= 80 and all(bear_checks[:4]):
        signal = "BUY PE"
        opt_type = "PE"
        confidence = bear_score
        reason = (
            f"High-confluence BEARISH ({confidence}%): Spot {spot:.1f} < EMA9 {ema9:.1f} < EMA21 {ema21:.1f}, "
            f"RSI14={rsi:.1f}, HTF={htf_bias}."
        )
    else:
        opt_type = "PE" if spot < ema21 else "CE"
        confidence = max(bull_score, bear_score)
        signal = f"WAIT ({opt_type} STANDBY)"
        trigger_lvl = min(ema9, ema21) if opt_type == "PE" else max(ema9, ema21)
        side_word = "below" if opt_type == "PE" else "above"
        reason = (
            f"Filtered low-accuracy setup ({confidence}% confluence): Spot={spot:.1f}, EMA9={ema9:.1f}, "
            f"EMA21={ema21:.1f}, RSI14={rsi:.1f}, HTF={htf_bias}. Need clean close {side_word} {trigger_lvl:.1f} + HTF match."
        )

    opt = _fetch_quality_option(session, underlying_key, spot, opt_type, step=strike_step)
    ltp = opt["ltp"]
    abs_delta = max(0.35, min(0.75, abs(opt["delta"])))

    # ATR + Delta scaled option risk management (1 : 1.8 R:R)
    expected_opt_move = max(ltp * 0.15, atr * abs_delta)
    entry = round(ltp, 2)
    stop_loss = round(max(1.0, entry - expected_opt_move), 2)
    target = round(entry + expected_opt_move * 1.8, 2)
    capital_req = round(entry * lot_size, 2)
    max_risk = round((entry - stop_loss) * lot_size, 2)
    contract_label = f"{name} {opt['expiry']} {opt['strike']} {opt['option_type']}"

    ai_note = ""
    if use_ai_confirmation:
        prompt = (
            f"Setup: {signal} ({confidence}% confluence) | {contract_label} @ LTP {ltp} (Delta={opt['delta']:.2f}, IV={opt['iv']:.1f}%)\n"
            f"Spot: {spot:.2f} | 15m EMA9: {ema9:.2f} | EMA21: {ema21:.2f} | RSI14: {rsi:.1f} | HTF: {htf_bias}\n"
            f"Plan: Entry={entry}, SL={stop_loss}, Target={target} (1 Lot={lot_size}, Risk=Rs {max_risk})"
        )
        ai_note = get_ai_decision(prompt)
        # Veto active BUY signal if AI explicitly outputs SKIP
        if signal.startswith("BUY") and ai_note.upper().startswith("SKIP"):
            signal = f"WAIT ({opt_type} AI-VETOED)"
            reason = f"AI vetoed entry despite {confidence}% technicals: {ai_note}"

    return FnOTradePlan(
        underlying=name,
        spot_price=round(spot, 2),
        signal=signal,
        contract_symbol=contract_label,
        instrument_key=opt["instrument_key"],
        option_ltp=ltp,
        entry=entry,
        stop_loss=stop_loss,
        target=target,
        lot_size=lot_size,
        capital_required=capital_req,
        max_risk_inr=max_risk,
        confidence_score=confidence,
        reason=reason,
        exit_guidance="Book 50% at +1R, move SL to cost; hard intraday square-off at 15:15 IST.",
        ai_note=ai_note,
    )


def format_fno_alert(plan: FnOTradePlan) -> str:
    lines = [
        f"[{plan.signal} | Score: {plan.confidence_score}%] {plan.contract_symbol}  (Spot: {plan.spot_price:.2f})",
        f"Option LTP: Rs {plan.option_ltp:.2f} | Entry: Rs {plan.entry:.2f} | SL: Rs {plan.stop_loss:.2f} | Target: Rs {plan.target:.2f}",
        f"Lot Size: {plan.lot_size} | Capital/Lot: Rs {plan.capital_required:,.2f} | Max Risk/Lot: Rs {plan.max_risk_inr:,.2f}",
        f"Reason: {plan.reason}",
        f"Exit: {plan.exit_guidance}",
    ]
    if plan.ai_note:
        lines.append(f"AI Check: {plan.ai_note}")
    return "\n".join(lines)
