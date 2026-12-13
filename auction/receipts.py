"""Receipt checks shared by live capture, history and offline datasets."""
from .metadata import ROOMS


def verified_bid(row):
    """A 1P leaderboard reading, never a button press or the room's high bid."""
    state = row.get("state")
    price = row.get("confirmed_bid")
    if (not isinstance(state, dict) or type(state.get("room")) is not int
            or state["room"] not in ROOMS or type(price) is not int):
        return
    start, step = ROOMS[state["room"]]
    if price < start or (price - start) % step:
        return
    if row.get("event") == "settlement":
        return price
    if (row.get("event") != "snapshot" or row.get("stage") != "最终拍卖"
            or state.get("round") != 5):
        return
    final = row.get("final", {})
    if not isinstance(final, dict):
        return
    highest = final.get("highest")
    if type(highest) is int and price > highest:
        return
    left = final.get("left")
    if (final.get("step") not in (None, step)
            or (left is not None and (type(left) is not int or not 0 <= left < 5))):
        return
    return price


def receipt_bids(row):
    """Include 1P readings made between full snapshots in a moving auction."""
    prices = set()
    if price := verified_bid(row):
        prices.add(price)
    series = row.get("confirmed_bids")
    if row.get("event") == "settlement" and isinstance(series, list):
        for price in series:
            if verified_bid(dict(event="settlement", state=row.get("state"), confirmed_bid=price)):
                prices.add(price)
    return prices


def receipt_issue(row):
    """Detect legacy receipts taken while rows were still being revealed.

    A partial OCR result or empty bottom rows alone are normal. Require both
    a missing personal payout and multiple proven items in the blank tail.
    Unknown cells (-1) are never evidence of empty space.
    """
    if (row.get("event") != "settlement" or row.get("source") != "screen"
            or any(row.get(k) is not None for k in ("won", "net", "expense"))):
        return ""
    board, state = row.get("settlement_board"), row.get("state")
    if not isinstance(board, dict) or not isinstance(state, dict):
        return ""
    grid, items = board.get("grid"), state.get("items")
    if (not isinstance(items, list) or not isinstance(grid, list) or len(grid) != 10
            or not all(isinstance(line, list) and len(line) == 12 for line in grid)):
        return ""
    last = max((y for y, line in enumerate(grid, 1)
                if any(type(c) is not int or c != 0 for c in line)), default=0)
    missing = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        x, y, w, h = (item.get(k) for k in ("x", "y", "w", "h"))
        if (all(type(v) is int and v > 0 for v in (x, y, w, h))
                and y > last and x + w <= 13 and y + h <= 11):
            missing.add((x, y))
    if len(missing) >= 2:
        return "结算棋盘未显示拍前已知物品，疑似揭晓中截取，箱值未核实"
    return ""
