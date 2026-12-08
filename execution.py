import requests
from config import UPSTOX_ACCESS_TOKEN

ORDER_URL = "https://api.hft.upstox.com/v2/order/place"


def execute_trade(symbol: str, decision: str, quantity: int = 1, product: str = "I") -> str:
    """
    Places a market order on Upstox for a given instrument_key (`symbol`).
    - decision == "BUY" -> market BUY order
    - decision == "SELL" -> market SELL order
    - decision == "HOLD" -> no order placed
    `product`: "I" for Intraday (MIS), "D" for Delivery (CNC), "MTF" for Margin Trading Facility.
    Returns a string describing success or error.
    """
    action = (decision or "").strip().upper()
    if action == "HOLD":
        return f"HOLD: No order placed for {symbol}."
    if action not in ("BUY", "SELL"):
        return f"ERROR: Invalid decision '{decision}' for {symbol}. Expected BUY, SELL, or HOLD."
    if quantity <= 0:
        return f"ERROR: Quantity must be greater than 0 (got {quantity}) for {symbol}."

    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {UPSTOX_ACCESS_TOKEN}",
    }
    payload = {
        "quantity": int(quantity),
        "product": product,
        "validity": "DAY",
        "price": 0.0,
        "tag": "ai_hedge_fund",
        "instrument_token": symbol,
        "order_type": "MARKET",
        "transaction_type": action,
        "disclosed_quantity": 0,
        "trigger_price": 0.0,
        "is_amo": False,
    }

    try:
        resp = requests.post(ORDER_URL, json=payload, headers=headers, timeout=10)
        data = resp.json() if resp.content else {}
        if resp.ok and data.get("status") == "success":
            order_id = data.get("data", {}).get("order_id", "N/A")
            return f"SUCCESS: {action} market order placed for {symbol} (qty={quantity}, product={product}, order_id={order_id})."
        err_msg = data.get("message") or data.get("errors") or resp.text or f"HTTP {resp.status_code}"
        return f"ERROR: Failed to place {action} order for {symbol} — {err_msg}"
    except Exception as exc:
        return f"ERROR: Exception placing {action} order for {symbol} — {exc}"