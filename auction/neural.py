"""Small residual model trained on settled matches, isolated by room and agent.

The model reads only pre-settlement observations. It never adjusts bid caps,
clue rankings or the mathematical estimate used by the automation.
"""
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .catalog import AGENTS, DATA, ROOMS, ROOT

VERSION = 1
WIDTH = 6
MIN_MATCHES = 30


def _profile(state):
    agent, room = state["agent"], int(state["room"])
    if agent not in AGENTS or room not in ROOMS:
        raise ValueError("无法识别场次或代理人")
    return agent, room


def model_path(state):
    agent, room = _profile(state)
    return ROOT / "local" / f"residual-{room}-{agent}.json"


def _sample(state, result):
    """Explicit allowlist, independent of any saved AI output or settlement data."""
    mean, median, low, high = (float(result[k]) for k in ("mean", "median", "low", "high"))
    if mean <= 0 or low < 0 or math.ceil(low) > math.floor(high):
        raise ValueError("无效的估价区间")
    known = {str(k): v for k, v in state.get("known", {}).items()}
    items = state.get("items", [])
    stage = int(state.get("round", 1))
    if stage not in (1, 2, 3, 4, 5):
        raise ValueError("无效的回合")
    x = np.array([
        math.log(mean), (median - mean) / mean, (high - low) / mean,
        (high + low - 2 * mean) / mean, stage, len(known), len(items),
        len(state.get("complete_cats", [])), "cells" in known,
        known.get("cells", known.get("min_cells", 0)), "8002" in known,
        known.get("8206", -1), known.get("8205", -1),
        sum(i.get("q") == "Z" for i in items), sum(i.get("q") == "S" for i in items),
        sum(float(i.get("price") or 0) for i in items) / mean,
    ], dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("快照含非有限值")
    return stage, x, mean, math.ceil(low), math.floor(high)


def _timestamp(text):
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone(timedelta(hours=8)))
    return dt.astimezone(timezone.utc)


def _matches(rows):
    # Append order breaks ties for loggers that record whole seconds only.
    groups = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not row.get("match_id"):
            continue
        try:
            stamp = _timestamp(row["ts"])
        except (AttributeError, KeyError, ValueError, TypeError, OverflowError):
            continue
        groups.setdefault(str(row["match_id"]), []).append((stamp, index, row))

    matches, profiles = [], set()
    for events in groups.values():
        events.sort()
        settled = [e for e in events if e[2].get("actual") is not None]
        if not settled:
            continue
        stamp, index, final = settled[0]
        try:
            actual = float(final["actual"])
            if (not math.isfinite(actual) or actual <= 0
                    or any(float(e[2]["actual"]) != actual for e in settled)):
                continue
            # Repeated OCR refreshes should not give a match extra influence.
            stages, keys = {}, set()
            for moment, seq, row in events:
                if (moment, seq) >= (stamp, index):
                    break
                state = row["state"]
                keys.add(_profile(state))
                stage, x, mean, lo, hi = _sample(state, row["result"])
                stages[stage] = (x, mean, lo, hi, actual)
            if final.get("state"):
                keys.add(_profile(final["state"]))
            if not stages or len(keys) != 1:
                continue
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            continue
        profiles.update(keys)
        matches.append((stamp, index, list(stages.values())))
    if len(profiles) > 1:
        raise ValueError("每个模型只训练一个场次和一名代理人，请先筛选记录")
    if len(matches) < MIN_MATCHES:
        raise ValueError(f"需要至少 {MIN_MATCHES} 局有效的拍前记录与结算，当前有 {len(matches)} 局")
    return profiles.pop(), [m[2] for m in sorted(matches)]


def _batch(matches):
    rows = [row for match in matches for row in match]
    # Each whole game has equal weight regardless of how many rounds were saved.
    weights = np.array([1 / len(m) for m in matches for _ in m]) / len(matches)
    x, mean, lo, hi, truth = map(np.asarray, zip(*rows))
    return x, mean, lo, hi, truth, weights


def _fit(batch):
    """Full-batch Adam on a robust residual loss, with train-only scaling."""
    x, mean, _, _, truth, weights = batch
    center = weights @ x
    sd = np.sqrt(weights @ ((x - center) ** 2))
    inverse = np.divide(1, sd, out=np.zeros_like(sd), where=sd > 1e-6)
    x = np.clip((x - center) * inverse, -4, 4)
    scale = max(1.0, float(weights @ np.abs(truth - mean)))
    target = (truth - mean) / scale
    rng = np.random.default_rng(341)
    params = [rng.normal(0, .25, (x.shape[1], WIDTH)), np.zeros(WIDTH),
              np.zeros(WIDTH), np.zeros(1)]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    for t in range(1, 81):
        w, b, v, c = params
        h = np.tanh(x @ w + b)
        err = h @ v + c - target
        # Huber loss limits the effect of extreme prices on small replay sets.
        grad = weights * np.clip(err, -0.5, 0.5)
        hidden = np.outer(grad, v) * (1 - h * h)
        grads = [x.T @ hidden + .01 * w, hidden.sum(axis=0),
                 h.T @ grad + .01 * v, np.array([grad.sum()])]
        for j, g in enumerate(grads):
            first[j] = .9 * first[j] + .1 * g
            second[j] = .999 * second[j] + .001 * g * g
            params[j] -= .015 * (first[j] / (1 - .9 ** t)) / (np.sqrt(second[j] / (1 - .999 ** t)) + 1e-8)
    return dict(center=center.tolist(), inverse=inverse.tolist(), scale=scale,
                layers=[p.tolist() for p in params])


def _residual(net, x):
    d = x.shape[1]
    arrays = [np.asarray(p, dtype=float) for p in (net["center"], net["inverse"], *net["layers"])]
    if ([a.shape for a in arrays] != [(d,), (d,), (d, WIDTH), (WIDTH,), (WIDTH,), (1,)]
            or not all(np.isfinite(a).all() for a in arrays)):
        raise ValueError("无效的模型参数")
    center, inverse, w, b, v, c = arrays
    z = np.clip((x - center) * inverse, -4, 4)
    return (np.tanh(z @ w + b) @ v + c) * float(net["scale"])


def _score(batch, net, blend):
    x, mean, lo, hi, truth, weights = batch
    pred = np.clip(np.rint(mean + blend * _residual(net, x)), lo, hi) if blend else mean
    return float(weights @ np.abs(truth - pred))


def train(rows, path=None):
    """Train on earliest ~60%, select blending on ~20%, evaluate on latest ~20%."""
    (agent, room), games = _matches(rows)
    n = len(games)
    hold = round(n / 5)
    training = _batch(games[:-2 * hold])
    validation = _batch(games[-2 * hold:-hold])
    test = _batch(games[-hold:])
    net = _fit(training)
    val_math = _score(validation, net, 0)
    val_ai, blend = min((_score(validation, net, k), k) for k in (.25, .5, 1.))
    enabled = val_ai < val_math
    test_math = _score(test, net, 0)
    test_ai = _score(test, net, blend)
    report = dict(agent=agent, room=room, matches=n, snapshots=sum(map(len, games)),
                  train_matches=n - 2 * hold, val_matches=hold, test_matches=hold,
                  val_math_mae=val_math, val_ai_mae=val_ai,
                  test_math_mae=test_math, test_ai_mae=test_ai,
                  test_used_mae=test_ai if enabled else test_math,
                  enabled=enabled, blend=blend if enabled else 0., candidate_blend=blend)
    path = Path(path) if path is not None else model_path(report)
    model = dict(report, version=VERSION, catalog=DATA["version"], net=net,
                 stages=sorted({int(row[0][4]) for game in games[:-2*hold] for row in game}))
    payload = json.dumps(model, allow_nan=False, ensure_ascii=False, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        tmp.write(payload)
    Path(tmp.name).replace(path)
    return dict(report, path=str(path))


def estimate(state, result, path=None, *, cross_stage=False):
    """Return a bounded fused value, or None if a usable model is unavailable."""
    try:
        if path is None:
            path = model_path(state)
            if not path.exists() and _profile(state)==('叶瞬光',100000) and state.get('round')==5:
                path = ROOT / 'reports' / 'replay-model.json'
                if not path.exists():
                    path = ROOT / 'reports' / 'v1' / 'replay-model.json'
        path = Path(path)
        if path.stat().st_size > 512_000:
            return None
        model = json.loads(path.read_text(encoding="utf-8"))
        if (model["version"] != VERSION or model["catalog"] != DATA["version"]
                or _profile(state) != _profile(model) or model["enabled"] is not True
                or not 0 < model["blend"] <= 1 or not model["val_ai_mae"] < model["val_math_mae"]):
            return None
        stage, x, mean, lo, hi = _sample(state, result)
        if not cross_stage and stage not in model.get("stages", []):
            return None
        with np.errstate(invalid="raise", over="raise"):
            residual = _residual(model["net"], x[None])[0]
            return min(hi, max(lo, round(float(mean + model["blend"] * residual))))
    except (OSError, KeyError, TypeError, ValueError, AttributeError, ArithmeticError, RecursionError):
        return None
