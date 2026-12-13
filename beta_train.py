"""Fit local Beta models from verified prior games. No replay writes or game input."""
import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

import numpy as np

from auction import DATA, LOG, predict
from auction import beta, confidence_beta, hidden_beta
from auction.collection import board_training_examples
from auction.partial_labels import hidden_bounds


@dataclass
class Game:
    observed: float
    settled: float
    rows: list = field(default_factory=list)


def examples(path, room, agent):
    # Replay observations only. Even a saved model output in the archive
    # cannot feed back into a new fit.
    baseline = beta.Beta(room, agent)
    games = {}
    for sample in board_training_examples(path, room, agent):
        # Keep the first observation even when that round has no usable
        # label. An overlapping game's receipt is not available then.
        observed = datetime.fromisoformat(sample["observation"]["ts"]).timestamp()
        settled = datetime.fromisoformat(sample["settled_at"]).timestamp()
        game = games.setdefault(sample["match_id"], Game(observed, settled))
        game.observed = min(game.observed, observed)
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
            game.rows.append(((x, base, label), heads))
    return sorted((g for g in games.values() if g.rows), key=lambda g: g.observed)


def train(games, *, legacy_value=False):
    return hidden_beta.fit([[row for row, _ in g.rows] for g in games], legacy_value=legacy_value)


def validation_errors(games, *, forward=True):
    """Compare the same rounds, with one unit of weight per held-out game."""
    errors = defaultdict(list)
    for i, game in enumerate(games):
        if forward:
            training = [g for g in games[:i] if g.settled < game.observed]
        else:
            training = games[:i]+games[i+1:]
        if len(training) < hidden_beta.MIN_MATCHES:
            continue
        models = train(training)
        previous = train(training, legacy_value=True)
        per_game = defaultdict(list)
        for (x, base, label), heads in game.rows:
            count = base["hidden_count"]
            for key in hidden_beta.FIELDS:
                if key not in models or key not in label:
                    continue
                head = heads[key]
                options = np.array(head["options"]) if "options" in head else None
                estimates = [hidden_beta._head(x, fitted[key], base[key], head["low"],
                                               head["high"], options)["estimate"]
                             for fitted in (previous, models)]
                if key == "hidden_count":
                    count = estimates[-1]  # the two versions share the count head
                else:
                    estimates = [min(v, head["cap"]) if count else 0 for v in estimates]
                per_game[key].append(tuple(abs(v-label[key]) for v in (head["estimate"], *estimates)))
        for key, pairs in per_game.items():
            errors[key].append(tuple(map(fmean, zip(*pairs))))
    return errors


def check(games, *, forward=True):
    errors = validation_errors(games, forward=forward)
    split = "逐局前推" if forward else "整局留一"
    for key, label in zip(hidden_beta.FIELDS, ("隐藏件数", "隐藏价值")):
        pairs = errors[key]
        if pairs:
            a, old, b = map(fmean, zip(*pairs))
            print(f"{label} · {split} · {len(pairs)} 局 · 平均绝对误差  "
                  f"数学 {a:,.2f}   旧版 Beta {old:,.2f}   Beta {b:,.2f}")


def build(path, room, agent, output):
    games = examples(path, room, agent)
    print(f"已核验 {len(games)} 局棋盘，共 {sum(len(g.rows) for g in games)} 个回合样本")
    check(games)
    check(games, forward=False)
    hidden = train(games)
    timeline = {}
    history = confidence_beta.load(path, timeline=timeline)
    confidence_beta.check(history, room, agent, timeline=timeline)
    # A kernel model needs centres and targets only, no IDs or actual prices.
    confidence = {turn: [([float(a) for a in x], err) for x, err in rows.values()]
                  for (venue, role, turn), rows in history.items() if (venue, role) == (room, agent)}
    if not hidden and not any(len(v) >= confidence_beta.MIN_GAMES for v in confidence.values()):
        raise ValueError("有效局数不足，未写入模型")
    model = dict(version=beta.VERSION, catalog=DATA["version"], room=room, agent=agent,
                 hidden=hidden, confidence=confidence)
    raw = json.dumps(model, ensure_ascii=False, allow_nan=False).encode("utf8")
    if len(raw) > beta.MAX_MODEL_BYTES:
        raise ValueError(f"Beta 模型大小为 {len(raw):,} 字节，超过加载上限 "
                         f"{beta.MAX_MODEL_BYTES:,} 字节，未写入模型")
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
        build(LOG, args.room, "叶瞬光", beta.model_path(args.room, "叶瞬光"))
    except (ValueError, OSError) as exc:
        p.error(str(exc))
