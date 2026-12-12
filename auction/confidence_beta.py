"""Local, read-only calibration of the mathematical P50. No bidding policy."""
import math
from pathlib import Path

from .bidding import SAMPLE_WARNING


MIN_GAMES = 8
TOLERANCE = .20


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
    return ((high-low)/mid/.4, math.log1p(40 if ess is None else ess)/2,
            bool(result.get("warnings")), len(items)/18)


def _conflict(result):
    warnings = result.get("warnings")
    packing = result.get("packing") or {}
    return ((warnings and warnings != [SAMPLE_WARNING])
            or not isinstance(packing, dict) or packing.get("feasible", 1) == 0)


def load(path):
    """Read the archive once. No dataset rebuild, new files or network access."""
    from .collection import _matches, classify
    history = {}
    if path is None:
        return history
    try:
        for mid, rows in _matches(Path(path), []):
            try:
                # Shares receipt, schema, sequence and profile checks with the
                # exporter. Only the last valid snapshot of each round is used.
                _, samples, _ = classify(mid, rows)
                for sample in samples:
                    obs = sample["observation"]
                    result = obs["result"]
                    features = _features(obs["state"], result)
                    if not features or _conflict(result) or result.get("mode") == "算术锁价":
                        continue
                    actual = sample["label"]["box_value"]
                    error = abs(result["median"] - actual) / actual
                    key = sample["room"], sample["agent"], sample["round"]
                    history.setdefault(key, {})[mid] = features, error
            except (KeyError, ValueError, TypeError, AttributeError, ArithmeticError):
                continue
    except (OSError, ValueError, RecursionError):
        return {}
    return history


def _calibrate(query, games):
    """Gaussian kernel classifier with shrinkage towards same-round history."""
    # Four games' weight distributed uniformly prevents one very similar
    # example from determining the result. Jeffreys smoothing avoids 0/100%.
    prior = 4 / len(games)
    pairs = []
    for features, error in games:
        distance = math.dist(query, features)
        weight = math.exp(-.5 * distance * distance)
        pairs.append((error, weight + prior))
    total = sum(w for _, w in pairs)
    hit = sum(w for err, w in pairs if err <= TOLERANCE)
    rate = (hit + .5) / (total + 1)
    # A weighted median is less sensitive than the mean to rare large misses.
    cumulative = 0.
    for error, weight in sorted(pairs):
        cumulative += weight
        if cumulative >= total / 2:
            break
    return round(rate, 3), round(error, 3), total - 4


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
    excluded = match_id or state.get("match_id")
    games = [sample for mid, sample in history.get(key, {}).items() if mid != excluded]
    support = len(games)
    if support < MIN_GAMES:
        return abstain(f"同场次、角色和轮次需至少 {MIN_GAMES} 局", support)
    rate, error, mass = _calibrate(query, games)
    if result.get("warnings"):
        reason = "有效样本不足，区间可能偏窄"
    elif mass < 2:
        reason = "相近盘面较少，主要参考同轮整体表现"
    elif support < 30:
        reason = "同轮历史局数较少，概率仅供参考"
    else:
        return dict(status="ok", reason="按同轮相似估价加权", rate=rate,
                    error=error, support=support)
    return dict(status="limited", reason=reason, rate=rate, error=error, support=support)
