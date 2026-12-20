"""Local, read-only calibration of the mathematical P50. No bidding policy."""
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import fmean

from .bidding import SAMPLE_WARNING
from . import terminal_beta


MIN_GAMES = 8
TOLERANCE = .20
WIDTH_UNIT = .4
POOL_MIN = 20


class History(dict):
    """Same-round centres plus one compact cross-round fit per profile."""
    def __init__(self):
        super().__init__()
        self.pools = {}
        self.terminal = {}
        self.anonymous = False

    def add_pool(self, room, agent, params):
        if (isinstance(params, (list, tuple)) and len(params) == 4
                and type(params[0]) is int and params[0] >= POOL_MIN
                and all(type(v) in (float, int) and 0 <= v <= 1 for v in params[1:])):
            self.pools[room, agent] = tuple(params)


def _features(state, result):
    """Only information available at prediction time, in fixed kernel units."""
    low, mid, high = (result.get(k) for k in ("low", "median", "high"))
    ess = result.get("effective_samples")
    items = state.get("items", [])
    if (not all(type(v) in (int, float) for v in (low, mid, high))
            or not 0 < low <= mid <= high < 100_000_000 or low == high
            or not isinstance(items, list) or len(items) > 120
            or (ess is not None and (type(ess) not in (int, float)
                                     or not math.isfinite(ess) or ess < 0))):
        return None
    # A low ESS warning can make the simulated interval artificially narrow.
    # Match on both signals instead of treating interval width as confidence.
    return ((high-low)/mid/WIDTH_UNIT, math.log1p(40 if ess is None else ess)/2,
            bool(result.get("warnings")), len(items)/18)


def _conflict(result):
    warnings = result.get("warnings")
    packing = result.get("packing") or {}
    return ((warnings and warnings != [SAMPLE_WARNING])
            or not isinstance(packing, dict) or packing.get("feasible", 1) == 0)


class HistoryBuilder:
    """Keep only calibration points as verified games pass through the exporter."""
    def __init__(self, terminal_records=None):
        self.history = History()
        self.records = {} if terminal_records is None else terminal_records

    def add(self, mid, rows, samples):
        if not samples:
            return
        try:
            sample = samples[-1]
            arrival = terminal_beta.observation(rows, sample)
            if arrival:
                turn, point = arrival
                key = sample["room"], sample["agent"], turn
                self.records.setdefault(key, {})[mid] = point
            for sample in samples:
                obs = sample["observation"]
                result = obs["result"]
                features = _features(obs["state"], result)
                if not features or _conflict(result) or result.get("mode") == "算术锁价":
                    continue
                actual = sample["label"]["box_value"]
                error = abs(result["median"] - actual) / actual
                key = sample["room"], sample["agent"], sample["round"]
                self.history.setdefault(key, {})[mid] = features, error
        except (KeyError, ValueError, TypeError, AttributeError, ArithmeticError):
            return

    def finish(self):
        history = self.history
        for room, agent in {(room, agent) for room, agent, _ in history}:
            history.add_pool(room, agent, _pool(_by_game(history, room, agent).values()))
        for key, points in self.records.items():
            params = terminal_beta.fit(points.values())
            if params:
                history.terminal[key] = params
        return history


def load(path, *, timeline=None, profile=None, terminal_records=None, limit=None, stop=None):
    """Read the archive once. No dataset rebuild, new files or network access."""
    from .collection import _matches, classify
    builder = HistoryBuilder(terminal_records)
    if path is None:
        return builder.history
    try:
        for mid, rows in _matches(Path(path), [], limit=limit, stop=stop):
            try:
                # Shares receipt, schema, sequence and profile checks with the
                # exporter. Only the last valid snapshot of each round is used.
                _, samples, _ = classify(mid, rows)
                if samples and profile and (samples[0]["room"], samples[0]["agent"]) != profile:
                    continue
                if samples and timeline is not None:
                    start = next(row["ts"] for row in rows if row.get("event") == "snapshot")
                    timeline[mid] = (datetime.fromisoformat(start).timestamp(),
                                     datetime.fromisoformat(samples[0]["settled_at"]).timestamp())
                builder.add(mid, rows, samples)
            except (KeyError, ValueError, TypeError, AttributeError, ArithmeticError):
                continue
    except (OSError, ValueError, RecursionError):
        return History()
    return History() if stop and stop.is_set() else builder.finish()


def _width_signal(features):
    """Approximate hit mass for a Gaussian with this simulated P10–P90 width.

    The ±20% target is relative to actual value, so the corresponding interval
    for actual / P50 is asymmetric. Use only the difference from local history,
    since even a tight simulated interval can miss the true value.
    """
    sigma = max(features[0] * WIDTH_UNIT / (2 * 1.28155), 1e-6)
    scale = sigma * math.sqrt(2)
    lower, upper = 1/(1+TOLERANCE), 1/(1-TOLERANCE)
    return (math.erf((upper-1)/scale) + math.erf((1-lower)/scale)) / 2


def _by_game(history, room, agent):
    """Moments of width signal and actual hit, with one vote per match."""
    groups = defaultdict(list)
    for (venue, role, _), rows in history.items():
        if (venue, role) == (room, agent):
            for mid, (x, err) in rows.items():
                z, hit = _width_signal(x), int(err <= TOLERANCE)
                groups[mid].append((z, hit, z*z, z*hit))
    return {mid: tuple(map(fmean, zip(*rows))) for mid, rows in groups.items()}


def _pool(games):
    """Regularised linear probability calibration, with a monotone slope.

    Use 20 pseudo-games centred at 0.5 to stabilise a sparse profile. One
    unit of ridge penalty shrinks the slope towards a half-strength signal.
    """
    games = list(games)
    n = len(games)
    if n < POOL_MIN:
        return None
    sx, sy, sxx, sxy = map(math.fsum, zip(*games))
    center = (sx + 10) / (n + 20)
    rate = (sy + 10) / (n + 20)
    cov = sxy - center*sy - rate*sx + n*center*rate
    var = max(0., sxx - 2*center*sx + n*center*center)
    slope = min(1., max(0., (cov + .5) / (var + 1)))
    return n, center, rate, slope


def _blend(query, local, pool):
    if not pool:
        return local
    _, center, rate, slope = pool
    strength = .5 if query[2] else 1.
    pooled = rate + strength*slope*(_width_signal(query) - center)
    # Keep the same-round similarity signal, without letting a few close
    # observations in a rarely reached round dominate the probability.
    return round(.25*local + .75*max(0., min(1., pooled)), 3)


def _calibrate(query, games):
    """Gaussian kernel classifier with shrinkage towards same-round history."""
    # Four games' weight distributed uniformly prevents one very similar
    # example from determining the result. Jeffreys smoothing avoids 0/100%.
    prior = 4 / len(games)
    pairs = []
    width_sum = 0.
    for features, error in games:
        distance = math.dist(query, features)
        weight = math.exp(-.5 * distance * distance) + prior
        pairs.append((error, weight))
        width_sum += weight * _width_signal(features)
    total = sum(w for _, w in pairs)
    hit = sum(w for err, w in pairs if err <= TOLERANCE)
    baseline = (hit + .5) / (total + 1)
    # A kernel alone reverts to the same prior for very narrow and very wide
    # intervals with few neighbours. A log-odds adjustment limits the change
    # to half the width signal gap (sigmoid slope <= 1/4). Halve it on low ESS.
    gap = _width_signal(query) - width_sum / total
    adjustment = gap if query[2] else 2 * gap
    rate = 1 / (1 + (1/baseline - 1) * math.exp(-adjustment))
    # A weighted median is less sensitive than the mean to rare large misses.
    cumulative = 0.
    for error, weight in sorted(pairs):
        cumulative += weight
        if cumulative >= total / 2:
            break
    return round(rate, 3), round(error, 3), total - 4


def check(history, room, agent, *, timeline=None, last=None):
    """Forward Brier scores. Each round uses strictly earlier matches, never
    another observation of the target match. Give each match equal weight.
    """
    scores, pools = {}, {}
    moments = _by_game(history, room, agent)
    recent = None
    if timeline is not None:
        profile_order = sorted(timeline, key=lambda mid: timeline[mid][0])
        recent = set(profile_order[-last:]) if last else None
        for i, mid in enumerate(profile_order):
            if recent is None or mid in recent:
                pools[mid] = _pool(moments[key] for key in profile_order[:i]
                                   if key in moments and timeline[key][1] < timeline[mid][0])
    for (venue, role, _), rows in history.items():
        if (venue, role) != (room, agent):
            continue
        order = list(rows) if timeline is None else sorted(rows, key=lambda mid: timeline[mid][0])
        for i, mid in enumerate(order):
            if recent is not None and mid not in recent:
                continue
            query, error = rows[mid]
            prior = [rows[key] for key in order[:i] if timeline is None or timeline[key][1] < timeline[mid][0]]
            if len(prior) >= MIN_GAMES:
                baseline = _calibrate(query, prior)[0]
                rate = _blend(query, baseline, pools.get(mid))
                target = int(error <= TOLERANCE)
                scores.setdefault(mid, []).append(((baseline-target)**2, (rate-target)**2))
    if not scores:
        return
    old, new = (fmean(fmean(row[i] for row in game) for game in scores.values())
                for i in (0, 1))
    label = "最近" if recent is not None else "按局前推"
    print(f"可信度 · {label} · {len(scores)} 局 {sum(map(len, scores.values()))} 个回合"
          f" · Brier 分数（越低越好）  原版 {old:.4f}   校准后 {new:.4f}")
    return old, new


def predict(state, result, history=None, *, match_id=None):
    """Estimate P(|P50 - actual| / actual <= 20%) without reading any file."""
    def abstain(reason, support=0):
        return dict(status="unavailable", reason=reason, rate=None, error=None, support=support)

    if _conflict(result):
        return abstain("估价证据有冲突，请复核线索")
    if result.get("mode") == "算术锁价":
        return abstain("算术锁价，仍需确认读数")
    if history is None:
        return abstain("未加载本机对局记录")
    query = _features(state, result)
    if not query:
        return abstain("估价区间缺失或已收缩为单值")
    key = state.get("room"), state.get("agent"), state.get("round")
    excluded = match_id if match_id is not None else state.get("match_id")
    if getattr(history, "anonymous", False):
        # Frozen centre indices are not game IDs.
        excluded = None
    games = [sample for mid, sample in history.get(key, {}).items() if mid != excluded]
    support = len(games)
    if support < MIN_GAMES:
        return abstain(f"同场次、角色和轮次需至少 {MIN_GAMES} 局", support)
    rate, error, mass = _calibrate(query, games)
    pool = getattr(history, "pools", {}).get(key[:2])
    if pool and excluded is not None:
        moments = _by_game(history, *key[:2])
        moments.pop(excluded, None)
        pool = _pool(moments.values())
    rate = _blend(query, rate, pool)
    fields = dict(rate=rate, error=error, support=support)
    if pool:
        fields["pool_support"] = pool[0]
    if result.get("warnings"):
        reason = "有效样本不足，区间可能偏窄"
    elif mass < 2:
        reason = "相近盘面较少，主要参考同轮整体表现"
    elif support < 30:
        reason = "同轮历史局数较少，概率仅供参考"
    else:
        return dict(status="ok", reason="按同轮相似估价和区间宽度校准", **fields)
    return dict(status="limited", reason=reason, **fields)
