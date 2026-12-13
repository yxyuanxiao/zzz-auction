"""按整局做五折留出，诊断已知真实箱值时的提前终拍概率和对手报价。"""
import argparse
import random
import sys
from statistics import fmean

if __name__ == "__main__":
    sys.dont_write_bytecode = True

from auction.rush import PHASES, RushModel, references


def report(label, scores, fmt):
    valid = [pair for pair in scores if pair is not None]
    if not valid:
        print(f"  {label}  有效覆盖 0/{len(scores)}，样本不足")
        return
    base, model = map(fmean, zip(*valid))
    print(f"  {label}  {base:{fmt}} → {model:{fmt}}  "
          f"有效覆盖 {len(valid)}/{len(scores)}（{len(valid)/len(scores):.2%}）")


def check(room, name, seed):
    rows = references(room)
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    phases = PHASES if room == 50000 else PHASES[:1]
    rates, bids = [], []
    for fold in range(5):
        test = set(order[fold::5])
        model = RushModel(room, [row for i, row in enumerate(rows) if i not in test])
        for turn in (2, 3, 4):
            closing = model.end == turn
            for phase in phases:
                reached = model.reached[turn, phase]
                # Both baselines and the kernel weights use training games only.
                rate = closing[reached].mean() if reached.any() else None
                price = model.rival[closing].mean() if closing.any() else None
                for i in test:
                    value, end, bid, stages = rows[i][:4]
                    if end < turn or (stages is not None and (turn, phase) not in stages):
                        continue
                    weights = model.weights(value, turn, phase)
                    event = int(end == turn)
                    rates.append(None if weights is None else
                                 ((rate - event)**2, (weights[2] - event)**2))
                    # One bid per early close, even when several phases were observed.
                    if event and phase == PHASES[0]:
                        bids.append(None if weights is None else
                                    (abs(price - bid), abs(weights[0] @ model.rival - bid)))
    scope = "回合和阶段" if room == 50000 else "回合，无法区分抢拍发起人"
    print(f"\n{name} · {len(rows)} 局 · 提前率按{scope}")
    report("本轮提前终拍概率 Brier", rates, ".6f")
    report("抢拍局对手报价 MAE（币）", bids, ",.0f")


def response_cases(rows):
    """Replay only previously verified, actionable frames. Count matches, not frames.

    Archived advice contains the cap after paying but not the user's limit.
    If the waiting cap is ambiguous, test both endpoints. The difference in
    caps is at most one price step in these rooms.
    """
    from auction.bidding import ceiling
    from auction.rush import market
    turns = set()
    eligible = False
    for row in rows:
        hint = row.get("rush")
        if (row.get("event") != "snapshot" or not isinstance(hint, dict)
                or hint.get("available") is not True or "delta" not in hint
                or row.get("stage") not in PHASES):
            continue
        s, r, stage = row["state"], row["result"], row["stage"]
        t, room, spent = s["round"], s["room"], s.get("spent")
        if t not in (2, 3, 4) or (t == 4 and stage == "线索拍卖"):
            continue
        fee, cap, budget = hint.get("fee"), hint.get("cap"), r.get("p25")
        if (not all(type(x) is int and x > 0 for x in (cap, budget, r.get("bid_cap")))
                or type(spent) is not int or spent < 0 or fee != room*(5-t)):
            continue
        model = market(room)
        if not model:
            continue
        upper = min(r["bid_cap"], ceiling(budget, room, spent))
        if cap < ceiling(budget, room, spent+fee):
            upper = cap
        saved = hint.get("wait_cap")
        limits = {saved} if type(saved) is int and cap <= saved <= upper else {cap, upper}
        cases = [model.compare(r["median"], t, stage, budget, fee, cap, limit, spent=spent)
                 for limit in limits]
        if all(cases):
            eligible = True
            if all(c["delta"] <= 0 and "response_threshold" in c for c in cases):
                turns.add(t)
    return eligible, turns


def local_check(path):
    """Read-only diagnostics. One first-final forecast per verified loss."""
    from auction.collection import _matches, classify
    from auction.dividends import received
    from auction.opponent_beta import predict
    from auction.rush import _valid_bid
    for room, venue in ((50000, "新贵场"), (100000, "富豪场")):
        gross, income, price_errors, payout_errors = [], [], [], []
        compared, sensitive = 0, []
        for mid, rows in _matches(path, []):
            try:
                audit, games, _ = classify(mid, rows)
            except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError):
                continue
            if not games or audit["room"] != room or audit["agent"] != "叶瞬光":
                continue
            valid, turns = response_cases(rows)
            compared += valid
            if turns:
                sensitive.append(turns)
            end = next(r for r in rows if r.get("event") == "settlement")
            if (amount := received(end)) is None:
                continue
            gross.append(amount)
            income.append(end["net"])
            # Only predictions on arrival. The last quote is a proxy outcome,
            # not an input to either model, and need not be the clearing bid.
            turn, first, last = None, None, None
            for r in rows:
                if r.get("event") != "snapshot":
                    continue
                if r.get("stage") == "最终拍卖":
                    first = first or r
                    last = r.get("final") or {}
                elif first is None and r.get("stage") in PHASES:
                    turn = r["state"]["round"]
            if not first or not isinstance(last, dict):
                continue
            args = (first["state"], first["result"], first["stage"], first.get("final"),
                    first.get("confirmed_bid"))
            predictions = [predict(*args), predict(*args, last_round=turn, closed=first.get("rush_closed"))]
            top = last.get("highest")
            if _valid_bid(top, room) and top and last.get("leading") is False:
                price_errors.append(tuple(abs(p["rival_bid"]-top) for p in predictions)
                                    if all(p.get("rival_bid") is not None for p in predictions) else None)
            payout_errors.append(tuple(abs(p["pass_dividend"]-amount) for p in predictions)
                                 if all(p.get("pass_dividend") is not None for p in predictions) else None)
        if compared:
            rounds = "、".join(map(str, sorted(set().union(*sensitive))))
            print(f"{venue} · {compared} 局可复算抢拍时机 · {len(sensitive)} 局曾出现"
                  "落拍时对手多加一档才可能反超等待并盈利的情形"
                  + (f"（第 {rounds} 轮）" if rounds else ""))
        if not gross:
            continue
        print(f"\n{venue} · 叶瞬光 · {len(gross)} 局落拍可核算 · {sum(x>0 for x in gross)} 局有分红"
              f" · {sum(x>0 for x in income)} 局净赚 · 分红 {sum(gross):,} · 合计净收益 {sum(income):+,}")
        print("  终拍首帧，全部结束轮次 → 结合已见轮次与抢拍公示")
        report("与末帧对手最高报价的 MAE（币）", price_errors, ",.0f")
        report("落拍分红 MAE（币）", payout_errors, ",.0f")
    print("终拍误差只统计可核算落拍局。末帧报价可能低于成交价，不能据此推断主动抢拍会带来多少额外收入。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="分折随机种子，默认 42")
    parser.add_argument("--local", action="store_true", help="只读核对本机落拍分红和终拍首帧预测")
    args = parser.parse_args()
    if args.local:
        from auction.metadata import LOG
        local_check(LOG)
        sys.exit()
    seed = args.seed
    print(f"整局五折留出 · 随机种子 {seed} · 基线 → 模型 · 分数越低越好")
    print("基线取训练集同回合（同阶段）提前率和同回合抢拍局对手均价，只比较模型有足够样本的记录。")
    check(50000, "新贵场", seed)
    check(100000, "富豪场", seed)
    print("\n检验使用历史真实箱值，未计入实战估价误差。结果仅供条件诊断，不能用于判断抢拍收益。")
