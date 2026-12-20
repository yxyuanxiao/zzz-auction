"""Read-only Beta forecast of the highest rival quote, conditional on play so far."""
from math import isfinite

from .bidding import SAMPLE_WARNING
from .dividends import break_even_bid, share
from .metadata import ROOMS
from .rush import MIN_NEIGHBOURS, PHASES, WIDTH, _valid_bid, market


def _final_evidence(room, final, own):
    """Return rival floor, price held by 1P, and any readout caveat.

    A final preview and a submitted bid are not receipts. Never assign our
    leading price to an opponent. Equal prices cannot be traded twice.
    """
    if not isinstance(final, dict) or final.get("highest") is None:
        return None, None, "缺少终拍最高价，仅按相似局估计"
    top, leading = final["highest"], final.get("leading")
    if not _valid_bid(top, room) or final.get("step") not in (None, ROOMS[room][1]):
        return None, None, "终拍报价档位未核实，仅按相似局估计"
    if ((own is not None and (not _valid_bid(own, room) or own > top))
            or (leading is True and (not top or own not in (None, top)))
            or (leading is False and own and own == top)):
        return None, None, "本人报价与领先状态冲突，仅按相似局估计"
    if top == 0:
        return None, None, ""
    if leading is True or own == top:
        return None, top, ""
    if leading is False or own is not None:
        return top, None, ""
    return None, None, "暂未确认最高价归属，仅按相似局估计"


def predict(state, result, stage=None, final=None, own_bid=None, *, last_round=None, closed=None):
    """Forecast from public reference games, P50 and verified current prices.

    During clue rounds all games that reached this point are eligible, even
    those that went on to later rounds. In the final exclude paths that
    ended before the last observed clue round. Never infer an early close
    merely because capture stopped seeing clue pages.
    """
    data = dict(status="unavailable", reason="", rival_bid=None, rate=None,
                scope=None, pressure=None, support=0, rival_floor=None)

    def missing(reason):
        if data["rival_floor"] is not None:
            return dict(data, status="limited", reason=reason + "，仅确认对手当前报价")
        return dict(data, reason=reason)

    if not isinstance(state, dict) or not isinstance(result, dict):
        return missing("缺少拍前估价")
    room, turn = state.get("room"), state.get("round")
    if type(room) is not int or room not in (50000, 100000):
        return missing("该场次缺少对手报价数据")
    if type(turn) is not int or turn not in range(1, 6):
        return missing("回合未核实")

    cap = result.get("bid_cap")
    if not _valid_bid(cap, room) or not cap:
        cap = None
    floor = held = None
    caveat = ""
    if turn == 5:
        if stage in (None, "最终拍卖"):
            floor, held, caveat = _final_evidence(room, final, own_bid)
        else:
            caveat = "未见终拍界面，仅按相似局估计"
        if floor is not None:
            data["rival_floor"] = floor
            if cap and floor >= cap:
                data["pressure"] = 1.0

    mid = result.get("median")
    if type(mid) not in (int, float) or not 0 < mid < 100_000_000 or not isfinite(mid):
        return missing("缺少有效箱值估计")
    spent = state.get("spent")
    # High confirmed quotes often have too few analogues. Preserve a
    # deterministic what-if, separate from any forecast of further raises.
    if (floor is not None and type(spent) is int and spent >= 0 and type(mid) is int
            and (not result.get("warnings") or result["warnings"] == [SAMPLE_WARNING])):
        cost = room + spent
        data["at_quote"] = scenario = dict(net=share(floor + room, mid) - cost,
                                           break_even_bid=break_even_bid(mid, room, cost))
        high = result.get("high")
        if type(high) is int and mid <= high < 100_000_000:
            scenario["high_net"] = share(floor + room, high) - cost
    try:
        import numpy as np
        model = market(room)
        if model is None or model.room != room or not model.centres.size:
            return missing("该场次缺少对手报价数据")
        point = np.log(mid)
        if not model.centres.min() <= point <= model.centres.max():
            return missing("估价超出参考局箱值范围")
        # Use the same radial units and width as the early-auction model,
        # but forecast all reachable outcomes, not just early closes.
        weights = np.exp(-.5 * ((model.centres - point) / WIDTH)**2)
        scope = None
        if turn in (2, 3, 4):
            if room == 50000 and stage in PHASES:
                weights *= model.reached[turn, stage]
                scope = "phase"
            else:
                weights *= model.end >= turn
                scope = "round"
        if turn == 5 and type(last_round) is int and last_round in (2, 3, 4):
            data["last_round"] = last_round
            weights *= model.end >= last_round
            if closed == "notice":
                weights *= model.end == last_round
        if floor is not None:
            weights *= model.rival >= floor
        elif held is not None:
            weights *= model.rival != held
        mass = weights.sum()
        if mass < 1:
            return missing("相似报价样本不足")
        weights /= mass
        data["support"] = int(1 / (weights @ weights) + 1e-9)
        if data["support"] < MIN_NEIGHBOURS:
            return missing("相似报价样本不足")
        data["rival_bid"] = round(float(weights @ model.rival))
        if scope:
            data.update(rate=round(float(weights @ (model.end == turn)), 3), scope=scope)
        if cap:
            data["pressure"] = round(float(weights @ (model.rival >= cap)), 3)
        # This is a pass scenario, not a promised payout. An already leading
        # player cannot voluntarily retract the bid. Do not double-count a
        # possible 1P rush fee as part of a rival's expense.
        if (held is None and type(spent) is int and spent >= 0
                and (turn != 5 or not caveat)):
            costs = model.rush_cost if closed == "possible_payment" else model.wait_cost
            payouts = np.where(model.rival > 0, share(costs, mid), 0)
            data.update(pass_dividend=round(float(weights @ payouts)),
                        pass_recovery=round(float(weights @ (payouts >= room+spent)), 3),
                        break_even_bid=break_even_bid(mid, room, room+spent))
    except (ArithmeticError, ImportError, KeyError, MemoryError, OSError, TypeError, ValueError):
        return missing("对手参考数据暂不可用")

    if result.get("warnings"):
        caveat = caveat or "箱值估计有警告，对手预测仅供参考"
    if caveat:
        return dict(data, status="limited", reason=caveat)
    if floor is not None:
        reason = "已计入对手当前最高价"
    elif held is not None:
        reason = "本人领先，已排除本人报价"
    else:
        reason = "按同场次、相似箱值的对局估计"
    return dict(data, status="ok", reason=reason)
