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
from auction import beta, confidence_beta, hidden_beta, terminal_beta
from auction.collection import board_training_examples
from auction.item_memory import screen_state
from auction.partial_labels import hidden_bounds


@dataclass
class Game:
    observed: float
    settled: float
    rows: list = field(default_factory=list)
    match_id: str = ""


def examples(path, room, agent):
    # Replay observations only. Even a saved model output in the archive
    # cannot feed back into a new fit.
    baseline = beta.Beta(room, agent)
    games = {}
    for sample in board_training_examples(path, room, agent):
        # Keep the first observation even when that round has no usable
        # label. An overlapping game's receipt is not available then.
        observed = datetime.fromisoformat(sample["observed_at"]).timestamp()
        settled = datetime.fromisoformat(sample["settled_at"]).timestamp()
        game = games.setdefault(sample["match_id"], Game(observed, settled, match_id=sample["match_id"]))
        game.observed = min(game.observed, observed)
        state = sample["observation"]["state"]
        board = sample["label"]["settlement_board"]
        # Recheck the board against this round's own solid reads. Item
        # memory is helpful for prediction but must not become ground truth.
        try:
            raw = screen_state(state)
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        actual = sample["label"]["box_value"]
        bounds = hidden_bounds(raw, board, actual)
        if bounds is None:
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
        label = {}
        if heads["hidden_count"]["status"] != "exact":
            label["hidden_count"] = len(board["items"]) - len(state.get("items", []))
        if heads["hidden_value"]["status"] != "exact" and bounds[1]-bounds[0] <= .02*actual:
            label["hidden_value"] = sum(bounds)/2
        if label:
            game.rows.append(((x, base, label), heads))
    return sorted((g for g in games.values() if g.rows), key=lambda g: g.observed)


def train(games, *, legacy_value=False, keep_warned=False):
    groups = []
    for game in games:
        group = []
        for (x, base, labels), heads in game.rows:
            # Retain count supervision even when the sampled prices are
            # unreliable. Never remove the frame from validation.
            if not keep_warned and heads["hidden_value"].get("math_warning"):
                labels = {k: v for k, v in labels.items() if k != "hidden_value"}
            group.append((x, base, labels))
        groups.append(group)
    return hidden_beta.fit(groups, legacy_value=legacy_value)


def validation_errors(games, *, forward=True, recent=None):
    """Compare the same rounds, with one unit of weight per held-out game."""
    errors = defaultdict(list)
    for i, game in enumerate(games):
        if recent is not None and game.match_id not in recent:
            continue
        if forward:
            training = [g for g in games[:i] if g.settled < game.observed]
        else:
            training = games[:i]+games[i+1:]
        if len(training) < hidden_beta.MIN_MATCHES:
            continue
        models = train(training)
        previous = train(training, keep_warned=True)
        per_game = defaultdict(list)
        for (x, base, label), heads in game.rows:
            counts = [base["hidden_count"]] * 2
            for key in hidden_beta.FIELDS:
                if key not in previous or key not in label:
                    continue
                head = heads[key]
                options = None
                if key == "hidden_count":
                    options = (np.array(head["options"]) if "options" in head else
                               np.arange(head["low"], head["high"] + 1))
                current = {} if head.get("math_warning") else models.get(key, {})
                estimates = [
                    hidden_beta._head(x, fitted, base[key], head["low"], head["high"],
                                      options, use_geometry=blend)["estimate"]
                    for fitted, blend in ((previous[key], False), (current, True))
                ]
                if key == "hidden_count":
                    counts = estimates
                else:
                    estimates = [min(v, head["cap"]) if count else 0
                                 for v, count in zip(estimates, counts)]
                per_game[key].append(tuple(abs(v-label[key]) for v in (head["estimate"], *estimates)))
        for key, pairs in per_game.items():
            errors[key].append(tuple(map(fmean, zip(*pairs))))
    return errors


def check(games, *, forward=True, recent=None):
    errors = validation_errors(games, forward=forward, recent=recent)
    split = "最近对局前推" if recent is not None else "逐局前推" if forward else "整局留一"
    for key, label in zip(hidden_beta.FIELDS, ("隐藏件数", "隐藏价值")):
        pairs = errors[key]
        if pairs:
            a, old, b = map(fmean, zip(*pairs))
            baseline = "不含空位校正" if key == "hidden_count" else "含警告样本训练"
            print(f"{label} · {split} · {len(pairs)} 局 · 平均绝对误差  "
                  f"数学 {a:,.2f}   {baseline} {old:,.2f}   Beta {b:,.2f}")


def build(path, room, agent, output, *, last=None):
    games = examples(path, room, agent)
    print(f"已核验 {len(games)} 局棋盘，共 {sum(len(g.rows) for g in games)} 个回合样本")
    check(games)
    check(games, forward=False)
    timeline, records = {}, {}
    history = confidence_beta.load(path, timeline=timeline, profile=(room, agent), terminal_records=records)
    confidence_beta.check(history, room, agent, timeline=timeline)
    terminal_beta.check(records, timeline)
    if last:
        recent = sorted(timeline, key=lambda mid: timeline[mid][0])[-last:]
        check(games, recent=set(recent))
        confidence_beta.check(history, room, agent, timeline=timeline, last=last)
        terminal_beta.check(records, timeline, last=last)
    if output is None:
        print("仅回测，未写入本机模型")
        return
    hidden = train(games)
    # A kernel model needs centres and targets only, no IDs or actual prices.
    confidence = {turn: [([float(a) for a in x], err) for x, err in rows.values()]
                  for (venue, role, turn), rows in history.items() if (venue, role) == (room, agent)}
    if not hidden and not any(len(v) >= confidence_beta.MIN_GAMES for v in confidence.values()):
        raise ValueError("有效局数不足，未写入模型")
    model = dict(version=beta.VERSION, catalog=DATA["version"], room=room, agent=agent,
                 hidden=hidden, confidence=confidence)
    if (room, agent) in history.pools:
        model["confidence_pool"] = history.pools[room, agent]
    model["terminal"] = {turn: p for (venue, role, turn), p in history.terminal.items()
                         if (venue, role) == (room, agent)}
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
    p.add_argument("--last", type=int, help="另报最近 N 局的逐局前推结果，仍使用全部历史训练")
    p.add_argument("--check-only", action="store_true", help="只回测，不替换已有模型")
    args = p.parse_args()
    if args.last is not None and args.last < 1:
        p.error("--last 应为正整数")
    try:
        output = None if args.check_only else beta.model_path(args.room, "叶瞬光")
        build(LOG, args.room, "叶瞬光", output, last=args.last)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
