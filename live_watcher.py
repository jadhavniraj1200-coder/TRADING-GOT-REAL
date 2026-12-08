import time
from alert_engine import append_alerts_to_log, build_trade_plan, format_trade_alert, is_indian_market_open
from data_engine import _fetch_upstox_candles, get_market_data, initialize_upstox
from scanner import build_watchlist


def run_live_signal_watcher(
    poll_interval_seconds: int = 300,
    equity_limit: int = 15,
    fo_underlyings: list[str] | None = None,
    use_ai_confirmation: bool = True,
    only_during_market_hours: bool = True,
    alert_on_hold: bool = False,
) -> None:
    """
    Continuously scans the Indian market watchlist (indices, equities, F&O)
    and emits structured BUY/SELL trade alerts with Entry, SL, TP, Exit, and Reason.
    Never executes live trades.
    """
    session = initialize_upstox()
    watchlist = build_watchlist(equity_limit=equity_limit, fo_underlyings=fo_underlyings)
    seen_keys: set[tuple[str, str]] = set()

    print(f"Loaded {len(watchlist)} Indian market instruments. Starting signal-only watcher...")
    while True:
        if only_during_market_hours and not is_indian_market_open():
            print("Outside NSE/BSE trading hours (09:15-15:30 IST). Sleeping 60s...")
            time.sleep(60)
            continue

        triggered_alerts: list[dict] = []
        for item in watchlist:
            key = item["instrument_key"]
            sym = item["symbol"]
            seg = item["segment"]
            try:
                raw_30m = _fetch_upstox_candles(session, instrument_key=key, interval="30minute", lookback_days=20)
                df_4h = (
                    raw_30m.set_index("timestamp")
                    .resample("4h", origin="start_day")
                    .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                    .dropna()
                    .tail(10)
                    .reset_index()
                    if not raw_30m.empty
                    else None
                )

                raw_1m = _fetch_upstox_candles(session, instrument_key=key, interval="1minute", lookback_days=3)
                df_15m = (
                    raw_1m.set_index("timestamp")
                    .resample("15min", origin="start_day")
                    .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                    .dropna()
                    .tail(30)
                    .reset_index()
                    if not raw_1m.empty
                    else None
                )

                if df_15m is None or df_15m.empty:
                    continue

                summary = get_market_data(key, session=session)
                alert = build_trade_plan(
                    symbol=key,
                    trading_symbol=sym,
                    segment=seg,
                    df_15m=df_15m,
                    df_4h=df_4h,
                    market_data_summary=summary,
                    use_ai_confirmation=use_ai_confirmation,
                )

                action = alert["action"]
                dedup_token = (key, f"{action}_{alert['entry']}_{alert['timestamp_ist'][:16]}")
                if action in ("BUY", "SELL") and dedup_token not in seen_keys:
                    seen_keys.add(dedup_token)
                    triggered_alerts.append(alert)
                    print(format_trade_alert(alert))
                elif alert_on_hold and action == "HOLD":
                    print(format_trade_alert(alert))
            except Exception as exc:
                print(f"[WARN] {sym} ({key}) scan error: {exc}")

        if triggered_alerts:
            append_alerts_to_log(triggered_alerts)

        time.sleep(poll_interval_seconds)


if __name__ == "__main__":
    run_live_signal_watcher(
        poll_interval_seconds=300,
        equity_limit=15,
        fo_underlyings=["NIFTY", "BANKNIFTY", "SENSEX", "RELIANCE", "HDFCBANK", "TCS"],
        use_ai_confirmation=False,  # Set True once ready to use Groq quota across all scanned instruments
        only_during_market_hours=True,
    )