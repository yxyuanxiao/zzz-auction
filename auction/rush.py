"""Read-only early-auction advice. Never supplies a quote to the click policy."""
from functools import lru_cache
import json

from .bidding import ceiling
from .metadata import REF, ROOMS

PHASES = ("线索购买", "公共线索", "线索拍卖")
MODEL = "rush-grnn-v1"
VERDICTS = {"consider": "可考虑抢拍", "wait": "先不抢", "pending": "待核实",
            "closed": "停止建议"}
# Gaussian width in log box value. Require support on BOTH sides of the
# comparison, separately from the effective sample size of the box estimator.
WIDTH = .18
MIN_NEIGHBOURS = 15


def _valid_bid(bid, room):
    start, step = ROOMS[room]
    return type(bid) is int and (bid == 0 or (bid >= start and (bid-start) % step == 0))


def _elite(games):
    """JD-SkQ, auction-tycoon-mumu/data/elite.json (CC BY-NC 4.0)."""
    for game in games:
        s = game["sample"]
        end, fee, bids = s["rounds"], s["rush_fee"], s["rival_bids"]
        if (end not in (2, 3, 4) or s["value"] <= 0 or len(bids) != 3
                or not all(_valid_bid(b, 50000) for b in bids)):
            continue
        if fee:
            if fee != (5-end)*50000 or s["rush_seat"] not in (1, 2, 3):
                continue
        elif end != 4 or s["rush_seat"] is not None:
            continue
        # A missing phase is not evidence that the player was still playing.
        stages = {(t, phase) for t, phase in s["phase_trace"] if phase in PHASES}
        yield s["value"], end if fee else 5, max(bids), stages


def _rich(games):
    """LLsetnow/ZZZ-Auction-Sim has round labels but no reliable initiator."""
    from .catalog import EXCLUDED_PRIOR_MATCHES
    room = 100000
    for g in games:
        if (g["entry_fee"] != room or g["character"] != "叶瞬光"
                or g["match_id"] in EXCLUDED_PRIOR_MATCHES):
            continue
        end, early, top = g["ended_round"], g["early_final"], g["final_highest_bid"]
        # On a loss opponent_max_bid includes other costs. Use the observed
        # top bid only when the winner's receipt leaves less than one tick.
        if (type(g["won"]) is not bool or type(early) is not bool or g["box_value"] <= 0
                or end not in (2, 3, 4) or (not early and end != 4)
                or not top or not _valid_bid(top, room) or not g["winner_total_cost"]
                or not 0 <= g["winner_total_cost"] - room - top < ROOMS[room][1]):
            continue
        bid = g["opponent_max_bid"] if g["won"] else top
        if _valid_bid(bid, room) and (not g["won"] or bid < top):
            yield g["box_value"], end if early else 5, bid, None


def references(room):
    if room == 50000:
        path = REF / "auction-tycoon-mumu/data/elite.json"
        return list(_elite(json.loads(path.read_bytes())["matches"]))
    if room == 100000:
        path = REF / "ZZZ-Auction-Sim/data/matches_dataset.json"
        return list(_rich(json.loads(path.read_bytes())["records"]))
    return []


class RushModel:
    """General regression neural network, one radial unit per historical game.

    The input at inference is a *hypothesis* from this frame's math estimate.
    Historical final values index the conditional market, never live inputs.
    """
    def __init__(self, room, rows):
        import numpy as np
        self.room = room
        self.centres = np.log([r[0] for r in rows])
        self.end = np.array([r[1] for r in rows])
        self.rival = np.array([r[2] for r in rows])
        start, step = ROOMS[room]
        self.required = np.where(self.rival > 0, self.rival + step, start)
        self.reached = {(t, p): np.array([r[3] is None or (t, p) in r[3] for r in rows])
                        & (self.end >= t) for t in (2, 3, 4) for p in PHASES}

    def weights(self, value, turn, stage):
        import numpy as np
        if not self.centres.size or value <= 0:
            return None
        point = np.log(value)
        if not self.centres.min() <= point <= self.centres.max():
            return None
        z = (self.centres - point) / WIDTH
        w = np.exp(-.5*z*z)
        # No extrapolation from the tail of a Gaussian. Pool rival quotes by
        # closing round. Use only games reaching this phase for the hazard.
        at_risk = w * self.reached[turn, stage]
        now, later = w * (self.end == turn), w * (self.end > turn)
        support = []
        for group in (now, later, at_risk):
            if group.sum() < 1:
                return None
            group /= group.sum()
            support.append(1 / (group @ group))
        if min(support) < MIN_NEIGHBOURS:
            return None
        return now, later, float(at_risk @ (self.end == turn)), int(min(support))

    def compare(self, value, turn, stage, budget, fee, cap, wait_cap):
        """Proxy for the extra surplus vs waiting. Both paths can lose.

        Current-round closes are a proxy for rushing ourselves. On waiting,
        another player can pay the fee, or play can reach a later round.
        Charge our fee even when the required bid is unaffordable.
        """
        import numpy as np
        parts = self.weights(value, turn, stage)
        if parts is None:
            return None
        now, later, rate, support = parts
        # Entry and past clues are sunk in both arms, including on a loss.
        # They still constrain both bid caps.
        profit = np.maximum(budget - self.required, 0)
        free = profit * (self.required <= wait_cap)
        paid = profit * (self.required <= cap)
        delta = now @ paid - fee - (rate*(now @ free) + (1-rate)*(later @ free))
        return dict(rate=round(rate, 3), rival_bid=round(float(now @ self.rival)),
                    delta=round(float(delta)), support=support)


@lru_cache(maxsize=2)
def market(room):
    try:
        rows = references(room)
        return RushModel(room, rows) if rows else None
    except (OSError, ValueError, KeyError, TypeError, MemoryError):
        # Incomplete optional data must not interrupt math or game control.
        return None


def advice(state, result, frame, *, limit=None, closed=None):
    """No live wallet, raw OCR, or future settlement fields in the output."""
    room, turn, stage = state["room"], state["round"], frame["stage"]
    if turn not in (2, 3, 4) or stage not in PHASES:
        return None
    fee = room * (5-turn)
    verified = frame.get("fee") == fee
    available = frame.get("rush_available")
    if type(available) is not bool:
        available = None
    data = dict(model=MODEL, fee=fee if verified else None, available=available)

    def emit(decision, reason):
        return dict(data, decision=decision, reason=reason)

    if closed:
        data["closed"] = closed
        return emit("closed", "已出现抢拍公示" if closed == "notice" else "投入已增加，疑似已付抢拍费")
    if not verified:
        return emit("pending", "等待核实本轮抢拍费")
    if available is not True:
        return emit("pending", "抢拍按钮未亮" if available is False else "等待核实抢拍按钮")
    if result.get("warnings") or not result.get("bid_cap"):
        return emit("wait", "估价有警告或没有可用出价档位")
    spent = state["spent"]
    if type(frame.get("spent")) is not int or frame["spent"] != spent:
        return emit("pending", "等待核实累计投入")
    p10, p25, mid = (result.get(k) for k in ("low", "p25", "median"))
    if not all(type(v) is int for v in (p10, p25, mid)) or not 0 < p10 <= p25 <= mid:
        return emit("pending", "等待完整估价区间")
    wait_cap = result["bid_cap"]
    if limit is not None:
        if not limit:
            return emit("wait", "自动终拍已关闭")
        wait_cap = min(wait_cap, ceiling(limit+room, room, 0))
    cap = min(wait_cap, ceiling(p25, room, spent+fee))
    data["cap"] = cap
    if not cap:
        return emit("wait", "扣除抢拍费后不足起拍价")
    wallet = frame.get("wallet")
    if type(wallet) is not int or wallet < cap+fee:
        return emit("pending", "余额未核实或不足以覆盖抢拍费和报价上限")
    if stage != "公共线索" and (frame.get("shop_seconds") or 0) < 3:
        return emit("pending", "倒计时未核实或不足 3 秒")
    model = market(room)
    if not model:
        return emit("pending", "场次参考数据不可用")
    # Use P25 as the box budget in both scenarios. Also move the market
    # hypothesis down from P50 to P25 to guard against a high point estimate.
    args = turn, stage, p25, fee, cap, wait_cap
    base = model.compare(mid, *args)
    cautious = model.compare(p25, *args)
    if not base or not cautious:
        return emit("wait", "相近箱值的抢拍或等待样本不足")
    data.update(base, conservative_delta=cautious["delta"],
                scope="phase" if room == 50000 else "round")
    if turn == 4 and stage == "线索拍卖":
        return emit("wait", "已到最后一轮线索拍卖，保留抢拍费")
    # The P10 check requires room for a legal quote above the mean rival bid.
    if min(cap, ceiling(p10, room, spent+fee)) <= base["rival_bid"]:
        return emit("wait", "低估值下难以超过同类局对手报价")
    if base["delta"] <= 0:
        return emit("wait", "提前结束的估计收益不足以覆盖抢拍费")
    if cautious["delta"] <= 0:
        return emit("wait", "按偏低箱值复算，抢拍优势消失")
    return emit("consider", "按 P50 和 P25 估计，扣费后抢拍都更划算")
