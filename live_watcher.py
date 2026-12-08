import csv
import datetime as dt
import os
import time
from data_engine import initialize_upstox, _fetch_upstox_candles, get_market_data
from alert_engine import build_fno_trade_plan, format_fno_alert

LOG_FILE = "signals_log.csv"
WATCHLIST = [
    {"symbol": "NSE_INDEX|Nifty 50", "name": "NIFTY", "lot_size": 65, "strike_step": 50},
    {"symbol": "NSE_INDEX|Nifty Bank", "name": "BANKNIFTY", "lot_size": 30, "strike_step": 100},
]


def _resample_ohlcv(df, rule: str):
    if df is None or df.empty:
        return df
    return (
        df.set_index("timestamp")
        .resample(rule, origin="start_day")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
        .reset_index()
    )


def _append_signal_log(plan):
    file_exists = os.path.isfile(LOG_FILE)
    row = {
        "timestamp_ist": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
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


def run_fno_watcher(interval_sec: int = 60, cooldown_sec: int = 600, use_ai: bool = True):
    session = initialize_upstox()
    last_alert_time = {}
    last_signal_type = {}
    print(f"F&O Scanner running (Interval: {interval_sec}s | Cooldown: {cooldown_sec}s | Log: {LOG_FILE})...")

    while True:
        now_ts = time.time()
        for item in WATCHLIST:
            sym = item["symbol"]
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

                sig_changed = last_signal_type.get(sym) != plan.signal
                cooldown_elapsed = (now_ts - last_alert_time.get(sym, 0)) >= cooldown_sec

                if sig_changed or cooldown_elapsed:
                    if plan.signal.startswith("BUY"):
                        print("\a", end="", flush=True)
                    print("\n" + "=" * 72)
                    print(format_fno_alert(plan))
                    print("=" * 72)
                    _append_signal_log(plan)
                    last_alert_time[sym] = now_ts
                    last_signal_type[sym] = plan.signal
                else:
                    print(".", end="", flush=True)
            except Exception as exc:
                print(f"\n[{item['name']} Error] {exc}")

        time.sleep(interval_sec)


if __name__ == "__main__":
    run_fno_watcher()
