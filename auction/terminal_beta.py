"""A read-only reference for systematic bias after the last observed clue round."""
from statistics import fmean, median

from .rush import PHASES

MIN_GAMES = 20


def eligible(result):
    low, mid, high = (result.get(k) for k in ("low", "median", "high"))
    packing = result.get("packing") or {}
    return (not result.get("warnings") and result.get("mode") != "算术锁价"
            and all(type(v) is int for v in (low, mid, high))
            and 0 < low < mid < high < 100_000_000
            and isinstance(packing, dict) and packing.get("feasible", 1) != 0)


def observation(rows, sample):
    """Use the arrival estimate once, not later quotes or a settlement prediction."""
    last = None
    for row in rows:
        if row.get("event") != "snapshot":
            continue
        turn = row["state"]["round"]
        if row.get("stage") in PHASES:
            last = turn
        elif turn == 5 and row.get("stage") == "最终拍卖":
            r = row["result"]
            if last in (2, 3, 4) and eligible(r):
                return last, (r["low"], r["median"], r["high"], sample["label"]["box_value"])
            return None


def fit(rows):
    """One signed deviation per match in units of its own half-interval."""
    offsets = [(actual-mid)/(high-mid if actual > mid else mid-low)
               for low, mid, high, actual in rows]
    n = len(offsets)
    if n < MIN_GAMES:
        return None
    shift = median(offsets)
    consistent = sum(x*shift > 0 for x in offsets)
    if consistent < .6*n:
        return None
    # A small group should move the estimate only part of the way. Even
    # a badly underestimated tail cannot pull it more than half a band.
    return n, min(.5, max(-.5, shift))*n/(n+MIN_GAMES), consistent


def valid(params):
    if not isinstance(params, (tuple, list)) or len(params) != 3:
        return False
    n, shift, consistent = params
    return (type(n) is int and n >= MIN_GAMES and type(shift) in (int, float)
            and 0 < abs(shift) <= .5 and type(consistent) is int and .6*n <= consistent <= n)


def _reference(low, mid, high, shift):
    return mid + round(shift * (high-mid if shift > 0 else mid-low))


def predict(state, result, extra, history):
    turn = extra.get("last_round")
    if (state.get("round") != 5 or extra.get("stage") != "最终拍卖"
            or type(turn) is not int or turn not in (2, 3, 4) or not eligible(result)):
        return None
    if (state.get("match_id") is not None and history and not getattr(history, "anonymous", False)
            and state["match_id"] in history.get((state.get("room"), state.get("agent"), 5), {})):
        return None
    params = getattr(history, "terminal", {}).get((state.get("room"), state.get("agent"), turn))
    if not valid(params):
        return None
    n, shift, consistent = params
    value = _reference(result["low"], result["median"], result["high"], shift)
    return dict(last_round=turn, support=n, estimate=value, consistent=consistent,
                direction="低估" if shift > 0 else "高估")


def check(records, timeline, *, last=None):
    """Always report both MAE and ±20% hits. One first-final frame per game."""
    order = sorted(timeline, key=lambda mid: timeline[mid][0])
    recent = set(order[-last:]) if last else None
    for (_, _, turn), rows in sorted(records.items()):
        errors = []
        for i, key in enumerate(order):
            if key not in rows or (recent is not None and key not in recent):
                continue
            params = fit(rows[k] for k in order[:i] if k in rows and timeline[k][1] < timeline[key][0])
            if params:
                low, mid, high, actual = rows[key]
                estimate = _reference(low, mid, high, params[1])
                errors.append((abs(mid-actual), abs(estimate-actual), actual))
        if errors:
            def metric(i):
                mae = fmean(e[i] for e in errors)
                hits = sum(e[i] <= .2*e[2] for e in errors)
                return f"{mae:,.0f} 币（误差 ≤ 20% 有 {hits} 局）"
            print(f"终拍参考 · 最后所见线索第 {turn} 轮 · {'最近' if last else '逐局前推'} "
                  f"{len(errors)} 局 · 平均绝对误差  P50 {metric(0)}   Beta {metric(1)}")
