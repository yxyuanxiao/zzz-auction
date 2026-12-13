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

from app_paths import BUNDLE_ROOT
from .catalog import AGENTS, CATS, DATA, GRADES, GROUPS, ROOMS, ROOT, normalize_cat
from .geometry import tile
from .receipts import receipt_issue

VERSION = 2
WIDTH = 6
MIN_MATCHES = 30

# Preserve the V1 prefix exactly, including the round at index 4. The saved
# schema also protects against loading weights after a catalogue reordering.
FEATURE_NAMES = (
    "log_mean", "median_offset", "interval_width", "interval_skew", "round",
    "known", "items", "complete_cats", "exact_cells", "cells", "known_per_cell",
    "count_Z", "count_S", "visible_Z", "visible_S", "visible_price_ratio",
    "placed_cells", "last_placed_cell", "bottom_cells",
    *(f"visible_area_{grade}" for grade in GRADES),
    "partial_cells", "partial_Z", "partial_S", "partial_category",
    *(f"count_{cat}" for cat in CATS),
    "constrained_categories", "total_count", "area_Z", "area_S",
    "log_effective_samples", "warned",
)


def _profile(state):
    agent, room = state["agent"], int(state["room"])
    if agent not in AGENTS or room not in ROOMS:
        raise ValueError("无法识别场次或代理人")
    return agent, room


def model_path(state):
    agent, room = _profile(state)
    return ROOT / "local" / f"residual-{room}-{agent}.json"


def _visible_features(state, result, known):
    """Summarize observed outlines and sparse clues, never a solver layout."""
    placed = set()
    area = dict.fromkeys(GRADES, 0)
    complete = set(map(normalize_cat, state.get("complete_cats", [])))
    counts = dict.fromkeys(complete, 0)
    for item in state.get("items", []):
        cat = normalize_cat(item.get("cat"))
        if cat in complete:
            counts[cat] += 1
        w, h = item.get("w"), item.get("h")
        if not w or not h:
            continue  # Manual observations can lack the size or position.
        if item.get("q") in area:
            area[item["q"]] += int(w) * int(h)
        if "x" in item and "y" in item:
            x, y = item["x"], item["y"]
            tile(x + w - 1, y + h - 1)
            first = tile(x, y)
            placed.update(first + 12*j + i for j in range(h) for i in range(w))

    # A dashed cell can be refreshed or carry both a category and a grade.
    # It does not establish an extra item or the extent of its rectangle.
    partial, z, s, tagged = set(), set(), set(), set()
    for mark in state.get("partial", []):
        try:
            pos = tile(mark.get("x"), mark.get("y"))
        except ValueError:
            continue
        q = mark.get("q")
        cat = normalize_cat(mark.get("cat"))
        if pos in placed or (q not in area and cat not in CATS):
            continue
        partial.add(pos)
        if q == "Z":
            z.add(pos)
        if q == "S":
            s.add(pos)
        if cat in CATS:
            tagged.add(pos)

    facts = {(normalize_cat(scope), key): value
             for scope, entries in state.get("group_facts", {}).items()
             for key, value in entries.items() if key in ("count", "area", "avg", "total", "per_cell")}
    facts.update({GROUPS[k]: known[str(k)] for k in GROUPS if str(k) in known})
    counts.update({cat: value for (cat, key), value in facts.items() if key == "count"})
    counts.update({normalize_cat(k): v for k, v in state.get("category_counts", {}).items()})
    constrained = set(counts) | {scope for scope, _ in facts}
    constrained.update(map(normalize_cat, state.get("category_reveals", {})))
    ess = result.get("effective_samples")
    return [
        len(placed), max(placed, default=-1) + 1, sum(pos >= 96 for pos in placed),
        *(area[q] for q in GRADES),
        len(partial), len(z), len(s), len(tagged),
        *(counts.get(cat, -1) for cat in CATS),
        len(constrained.intersection(CATS)), known.get("8201", facts.get(("全箱", "count"), -1)),
        facts.get(("Z", "area"), -1), facts.get(("S", "area"), -1),
        -1 if ess is None else math.log1p(float(ess)), bool(result.get("warnings")),
    ]


def _sample(state, result, *, version=VERSION):
    """Explicit allowlist, independent of any saved AI output or settlement data."""
    mean, median, low, high = (float(result[k]) for k in ("mean", "median", "low", "high"))
    if mean <= 0 or low < 0 or math.ceil(low) > math.floor(high):
        raise ValueError("无效的估价区间")
    known = {str(k): v for k, v in state.get("known", {}).items()}
    items = state.get("items", [])
    stage = int(state.get("round", 1))
    if stage not in (1, 2, 3, 4, 5):
        raise ValueError("无效的回合")
    features = [
        math.log(mean), (median - mean) / mean, (high - low) / mean,
        (high + low - 2 * mean) / mean, stage, len(known), len(items),
        len(state.get("complete_cats", [])), "cells" in known,
        known.get("cells", known.get("min_cells", 0)), "8002" in known,
        known.get("8206", -1), known.get("8205", -1),
        sum(i.get("q") == "Z" for i in items), sum(i.get("q") == "S" for i in items),
        sum(float(i.get("price") or 0) for i in items) / mean,
    ]
    if version == VERSION:
        features.extend(_visible_features(state, result, known))
    elif version != 1:
        raise ValueError("未知的模型版本")
    x = np.array(features, dtype=float)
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
        # Legacy panel/replay rows have no event field. For explicit screen
        # events only a snapshot can be an input and only settlement a label.
        if any(row.get("event") is not None and
               (row["event"] == "settlement") != (row.get("actual") is not None)
               for _, _, row in events):
            continue
        settled = [e for e in events if e[2].get("actual") is not None]
        if not settled or any(receipt_issue(row) for _, _, row in settled):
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
                if row.get("event") not in (None, "snapshot"):
                    continue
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
    model = dict(report, version=VERSION, features=FEATURE_NAMES, catalog=DATA["version"], net=net,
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
                    path = BUNDLE_ROOT / 'reports' / 'v1' / 'replay-model.json'
        path = Path(path)
        if path.stat().st_size > 512_000:
            return None
        model = json.loads(path.read_text(encoding="utf-8"))
        if (model["version"] not in (1, VERSION) or model["catalog"] != DATA["version"]
                or (model["version"] == VERSION and model.get("features") != list(FEATURE_NAMES))
                or _profile(state) != _profile(model) or model["enabled"] is not True
                or not 0 < model["blend"] <= 1 or not model["val_ai_mae"] < model["val_math_mae"]):
            return None
        stage, x, mean, lo, hi = _sample(state, result, version=model["version"])
        if not cross_stage and stage not in model.get("stages", []):
            return None
        with np.errstate(invalid="raise", over="raise"):
            residual = _residual(model["net"], x[None])[0]
            return min(hi, max(lo, round(float(mean + model["blend"] * residual))))
    except (OSError, KeyError, TypeError, ValueError, AttributeError, ArithmeticError, RecursionError):
        return None
