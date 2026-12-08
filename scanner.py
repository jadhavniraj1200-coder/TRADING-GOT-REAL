import datetime as dt
import json
from urllib.parse import quote
import pandas as pd
import requests
from ai_brain import get_ai_decision
from config import UPSTOX_ACCESS_TOKEN
from data_engine import get_market_data, initialize_upstox
from universe import (
    BASE_URL,
    CORE_INDICES,
    get_derivatives_universe,
    get_equity_universe,
    load_instruments_df,
)


def _fetch_ltp_batch(instrument_keys: list[str], headers: dict) -> dict[str, float]:
    ltps: dict[str, float] = {}
    chunk_size = 400
    for i in range(0, len(instrument_keys), chunk_size):
        chunk = instrument_keys[i : i + chunk_size]
        encoded = ",".join(quote(k, safe="") for k in chunk)
        url = f"{BASE_URL}/market-quote/ltp?instrument_key={encoded}"
        resp = requests.get(url, headers=headers, timeout=15)
        if resp.ok:
            data = resp.json().get("data", {})
            for _, info in data.items():
                key = info.get("instrument_token")
                if key and "last_price" in info:
                    ltps[key] = float(info["last_price"])
    return ltps


def select_near_atm_derivatives(
    fo_df: pd.DataFrame,
    spot_ltp_map: dict[str, float],
    strikes_each_side: int = 3,
    include_futures: bool = True,
) -> list[str]:
    """
    Filters F&O contracts to current/nearest expiry plus optional futures (`FUT`)
    and near-ATM calls/puts (`CE`/`PE`) around live spot LTPs.
    """
    if fo_df.empty:
        return []

    selected_keys: list[str] = []
    for underlying, grp in fo_df.groupby("underlying_symbol"):
        valid_expiries = sorted(grp["expiry_dt"].dropna().unique())
        if not valid_expiries:
            continue
        nearest_expiry = valid_expiries[0]
        exp_grp = grp[grp["expiry_dt"] == nearest_expiry]

        if include_futures:
            fut_keys = exp_grp[exp_grp["instrument_type"] == "FUT"]["instrument_key"].tolist()
            selected_keys.extend(fut_keys[:2])

        spot = spot_ltp_map.get(underlying)
        opts = exp_grp[exp_grp["instrument_type"].isin(["CE", "PE"])].copy()
        if spot is not None and not opts.empty and "strike_price" in opts.columns:
            strikes = sorted(opts["strike_price"].dropna().unique())
            if strikes:
                atm_strike = min(strikes, key=lambda s: abs(float(s) - spot))
                atm_idx = strikes.index(atm_strike)
                lo = max(0, atm_idx - strikes_each_side)
                hi = min(len(strikes), atm_idx + strikes_each_side + 1)
                target_strikes = set(strikes[lo:hi])
                opt_keys = opts[opts["strike_price"].isin(target_strikes)]["instrument_key"].tolist()
                selected_keys.extend(opt_keys)

    return list(dict.fromkeys(selected_keys))


def build_watchlist(
    equity_limit: int = 50,
    fo_underlyings: list[str] | None = None,
    include_bse_sensex: bool = True,
) -> list[dict]:
    """
    Builds a multi-segment Indian market watchlist covering:
    - Core indices (Nifty 50, Bank Nifty, Fin Nifty, India VIX, Sensex, Bankex)
    - Top NSE equities
    - Near-ATM F&O contracts (futures + calls/puts) across Nifty, Bank Nifty, Sensex, and F&O stocks
    """
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {UPSTOX_ACCESS_TOKEN}",
    }
    nse_df = load_instruments_df("NSE")
    bse_df = load_instruments_df("BSE") if include_bse_sensex else None

    watchlist: list[dict] = []

    for label, key in CORE_INDICES.items():
        if not include_bse_sensex and key.startswith("BSE_"):
            continue
        watchlist.append({"instrument_key": key, "symbol": label, "segment": "INDEX"})

    eq_df = get_equity_universe("NSE", df=nse_df).head(equity_limit)
    for _, row in eq_df.iterrows():
        watchlist.append({
            "instrument_key": row["instrument_key"],
            "symbol": row["trading_symbol"],
            "segment": "NSE_EQ",
        })

    spot_keys = [
        CORE_INDICES["NIFTY_50"],
        CORE_INDICES["BANK_NIFTY"],
        CORE_INDICES["FIN_NIFTY"],
    ]
    if include_bse_sensex:
        spot_keys.append(CORE_INDICES["SENSEX"])

    raw_ltps = _fetch_ltp_batch(spot_keys, headers)
    spot_by_underlying = {
        "NIFTY": raw_ltps.get(CORE_INDICES["NIFTY_50"], 0.0),
        "BANKNIFTY": raw_ltps.get(CORE_INDICES["BANK_NIFTY"], 0.0),
        "FINNIFTY": raw_ltps.get(CORE_INDICES["FIN_NIFTY"], 0.0),
        "SENSEX": raw_ltps.get(CORE_INDICES["SENSEX"], 0.0),
    }

    nse_fo_df = get_derivatives_universe(underlying_symbols=fo_underlyings, exchange="NSE", df=nse_df)
    nse_fo_keys = select_near_atm_derivatives(nse_fo_df, spot_by_underlying, strikes_each_side=3)

    fo_meta = nse_fo_df.set_index("instrument_key").to_dict("index")
    for key in nse_fo_keys:
        meta = fo_meta.get(key, {})
        watchlist.append({
            "instrument_key": key,
            "symbol": meta.get("trading_symbol", key),
            "segment": "NSE_FO",
        })

    if bse_df is not None:
        bse_fo_df = get_derivatives_universe(
            underlying_symbols=["SENSEX"] if not fo_underlyings else fo_underlyings,
            exchange="BSE",
            df=bse_df,
        )
        bse_fo_keys = select_near_atm_derivatives(bse_fo_df, spot_by_underlying, strikes_each_side=3)
        bse_meta = bse_fo_df.set_index("instrument_key").to_dict("index")
        for key in bse_fo_keys:
            meta = bse_meta.get(key, {})
            watchlist.append({
                "instrument_key": key,
                "symbol": meta.get("trading_symbol", key),
                "segment": "BSE_FO",
            })

    return watchlist


def run_market_scan(
    equity_limit: int = 25,
    fo_underlyings: list[str] | None = None,
    output_file: str = "signals_output.json",
) -> list[dict]:
    session = initialize_upstox()
    watchlist = build_watchlist(equity_limit=equity_limit, fo_underlyings=fo_underlyings)
    results = []

    for item in watchlist:
        key = item["instrument_key"]
        try:
            market_str = get_market_data(key, session=session)
            signal = get_ai_decision(market_str)
            status = "ok"
        except Exception as exc:
            signal = "HOLD"
            status = f"error: {exc}"

        results.append({
            "timestamp": dt.datetime.now().isoformat(),
            "symbol": item["symbol"],
            "instrument_key": key,
            "segment": item["segment"],
            "signal": signal,
            "status": status,
        })

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    default_underlyings = ["NIFTY", "BANKNIFTY", "FINNIFTY", "SENSEX", "RELIANCE", "HDFCBANK", "TCS", "INFY"]
    signals = run_market_scan(equity_limit=20, fo_underlyings=default_underlyings)
    actionable = [s for s in signals if s["signal"] in ("BUY", "SELL")]
    print(f"Scanned {len(signals)} instruments. Actionable signals: {len(actionable)}")
    for row in actionable:
        print(f"  [{row['segment']}] {row['symbol']} ({row['instrument_key']}) -> {row['signal']}")