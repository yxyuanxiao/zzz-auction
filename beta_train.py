"""Fit local Beta models from verified prior games. No replay writes or game input."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

import numpy as np

from auction import DATA, LOG, predict
from auction import confidence_beta, hidden_beta
from auction.beta import Beta, VERSION, model_path
from auction.collection import board_training_examples
from auction.partial_labels import hidden_bounds


def examples(path, room, agent):
    # Replay observations only. Even a saved model output in the archive
    # cannot feed back into a new fit.
    baseline = Beta(room, agent)
    games = defaultdict(list)
    for sample in board_training_examples(path, room, agent):
        state = sample["observation"]["state"]
        board = sample["label"]["settlement_board"]
        if board["occupied_cells"] < state.get("known", {}).get("min_cells", 0):
            continue
        try:
            r = predict(state, beta=baseline)
        except ValueError:
            continue
        heads = r["beta"]
        keys = hidden_beta.FIELDS
        if any("base" not in heads[k] for k in keys):
            continue
        base = {k: heads[k]["base"] for k in keys}
        x = hidden_beta.features(state, r, *base.values())
        actual = sample["label"]["box_value"]
        bounds = hidden_bounds(state, board, actual)
        if bounds is None:
            continue
        label = {}
        if heads["hidden_count"]["status"] != "exact":
            label["hidden_count"] = len(board["items"]) - len(state.get("items", []))
        if heads["hidden_value"]["status"] != "exact" and bounds[1]-bounds[0] <= .02*actual:
            label["hidden_value"] = sum(bounds)/2
        if label:
            games[sample["match_id"]].append(((x, base, label), heads))
    return list(games.values())


def train(games):
    return hidden_beta.fit([[row for row, _ in g] for g in games])


def check(games):
    """Hold out all rounds of each match. Report MAE with equal match weights."""
    errors = defaultdict(list)
    for i, game in enumerate(games):
        models = train(games[:i]+games[i+1:])
        per_game = defaultdict(list)
        for (x, base, label), heads in game:
            count = base["hidden_count"]
            for key in hidden_beta.FIELDS:
                if key not in models or key not in label:
                    continue
                head = heads[key]
                options = np.array(head["options"]) if "options" in head else None
                estimate = hidden_beta._head(x, models[key], base[key], head["low"],
                                              head["high"], options)["estimate"]
                if key == "hidden_count":
                    count = estimate
                else:
                    estimate = min(estimate, head["cap"]) if count else 0
                per_game[key].append((abs(base[key]-label[key]), abs(estimate-label[key])))
        for key, pairs in per_game.items():
            errors[key].append(tuple(map(fmean, zip(*pairs))))
    for key, label in zip(hidden_beta.FIELDS, ("隐藏件数", "隐藏价值")):
        pairs = errors[key]
        if pairs:
            a, b = map(fmean, zip(*pairs))
            print(f"{label} · 整局留一 · {len(pairs)} 局 · 平均绝对误差  数学 {a:,.2f}   Beta {b:,.2f}")


def build(path, room, agent, output):
    games = examples(path, room, agent)
    print(f"已核验 {len(games)} 局棋盘，共 {sum(map(len, games))} 个回合样本")
    check(games)
    hidden = train(games)
    history = confidence_beta.load(path)
    # A kernel model needs centres and targets only, no IDs or actual prices.
    confidence = {turn: [([float(a) for a in x], err) for x, err in rows.values()]
                  for (venue, role, turn), rows in history.items() if (venue, role) == (room, agent)}
    if not hidden and not any(len(v) >= confidence_beta.MIN_GAMES for v in confidence.values()):
        raise ValueError("有效局数不足，未写入模型")
    model = dict(version=VERSION, catalog=DATA["version"], room=room, agent=agent,
                 hidden=hidden, confidence=confidence)
    raw = json.dumps(model, ensure_ascii=False, allow_nan=False).encode("utf8")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        tmp.write(raw)
    Path(tmp.name).replace(output)
    print("可信度各轮独立局数", {t:len(v) for t,v in sorted(confidence.items())})
    print("已保存本机 Beta 模型", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--room", type=int, choices=(50000, 100000), default=50000)
    args = p.parse_args()
    try:
        build(LOG, args.room, "叶瞬光", model_path(args.room, "叶瞬光"))
    except (ValueError, OSError) as exc:
        p.error(str(exc))
