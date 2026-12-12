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
                    value, end, bid, stages = rows[i]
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="分折随机种子，默认 42")
    seed = parser.parse_args().seed
    print(f"整局五折留出 · 随机种子 {seed} · 基线 → 模型 · 分数越低越好")
    print("基线取训练集同回合（同阶段）提前率和同回合抢拍局对手均价，只比较模型有足够样本的记录。")
    check(50000, "新贵场", seed)
    check(100000, "富豪场", seed)
    print("\n检验使用历史真实箱值，未计入实战估价误差。结果仅供条件诊断，不能用于判断抢拍收益。")
