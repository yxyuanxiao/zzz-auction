"""Two small residual nets over the *same* feasible draws as mathematical valuation."""
import math

import numpy as np

from .catalog import A, PAD, V
from .count_prior import estimate as geometry_count


FIELDS = ("hidden_count", "hidden_value")
MIN_MATCHES = 8
VALUE_BASIS = "round-facts-v1"


def features(state, result, count, value):
    """No final board, winning bid, actual box value, or historical prediction."""
    items = state.get("items", ())
    mid = max(1, result["median"])
    # min_cells comes from board geometry, not a separate clue. Numeric
    # and JSON keys may coexist in a hand-entered observation.
    facts = {str(k) for k in state.get("known", {})} - {"min_cells"}
    return np.array([state["round"], len(items), sum(i.get("w", 0)*i.get("h", 0) for i in items),
                     sum(i.get("q") == "S" for i in items), sum(i.get("q") == "Z" for i in items),
                     count, value/mid, math.log(mid), (result["high"]-result["low"])/mid,
                     math.log1p(result.get("effective_samples") or 0), len(facts),
                     geometry_count(state)])


def fit(groups, *, legacy_value=False):
    """Fit two Gaussian radial basis networks. One unit of mass per game."""
    models = {}
    for key in FIELDS:
        train, games = [], 0
        for game in groups:
            rows = [(x, base[key], label[key]) for x, base, label in game if key in label]
            if rows:
                games += 1
                train.extend((*row, 1/len(rows)) for row in rows)
        if games < MIN_MATCHES:
            continue
        x, base, target, weight = map(np.asarray, zip(*train))
        # Shape and coverage are more informative than the box price for
        # count. Price residuals are scaled by the *pre-auction* median so
        # that an outlier cannot dominate estimates of cheaper boxes.
        compact = key == "hidden_value" and not legacy_value
        if key == "hidden_count":
            centres = x[:, [0, 1, 2, 5]]
            delta = np.log((target+2)/(base+2)).clip(-1, 1)
        else:
            # Price, quality and geometry already enter the sampled base.
            # In a small archive, pool its errors at a similar stage and
            # amount of clue information instead of matching every feature.
            centres = x[:, [0, 10]] if compact else x[:, :10]
            delta = ((target-base)/np.exp(x[:, 7])).clip(-.5, .5)
        if compact:
            mean = np.average(centres, axis=0, weights=weight)
            std = np.sqrt(np.average((centres-mean)**2, axis=0, weights=weight))
            scale = .5*np.where(std < 1e-6, 1., std)
        else:
            scale = centres.std(0)
            scale[scale < 1e-6] = 1
        models[key] = dict(support=games, kind=key, centres=centres.tolist(),
                           scale=scale.tolist(), weight=weight.tolist(), delta=delta.tolist())
        if compact:
            models[key]["basis"] = VALUE_BASIS
    return models


def _adjust(model, x, base):
    count = model["kind"] == "hidden_count"
    compact = not count and model.get("basis") == VALUE_BASIS
    if count:
        query = x[[0, 1, 2, 5]]
    else:
        # Version 2 models trained before the compact kernel have ten columns.
        query = x[[0, 10]] if compact else x[:10]
    centres, scale, weight, delta = (np.asarray(model[name], dtype=float)
                                     for name in ("centres", "scale", "weight", "delta"))
    if (centres.shape != (len(weight), len(query)) or scale.shape != query.shape
            or delta.shape != weight.shape or weight.ndim != 1 or (scale <= 0).any()
            or (weight < 0).any() or not all(np.isfinite(a).all() for a in (centres, scale, weight, delta))):
        raise ValueError("损坏的隐藏预测模型")
    z = (centres-query)/scale
    weights = weight * np.exp(-.5*np.mean(z*z, axis=1))
    # Fade out in regions with little support rather than extrapolating.
    shift = float(weights @ delta / max(2., weights.sum()))
    if count:
        return .5*(base+2)*math.expm1(shift)
    return (.5 if compact else .25)*math.exp(x[7])*shift


def _head(x, model, base, lo, hi, options=None, *, use_geometry=True):
    """Constrain even a learned correction to the sampled P10–P90 band."""
    n = model.get("support", 0)
    value = base
    if n >= MIN_MATCHES and hi > lo:
        value += _adjust(model, x, base)
    value = round(min(hi, max(lo, value)))
    blended = (use_geometry and options is not None and n >= MIN_MATCHES
               and hi > lo and len(x) > 11 and x[11] >= 0)
    if blended:
        # The residual model and the public prior get equal weight. Project
        # their combined estimate back onto the actual discrete support.
        value = round(min(hi, max(lo, (value + x[11]) / 2)))
    if options is not None:
        value = int(options[np.abs(options - value).argmin()])
    reason = f"本机 {n} 局校正" if n else "仅数学采样，缺少本场次模型"
    if blended:
        reason += "，结合棋盘空位估计"
    return dict(status="limited" if n < 30 else "ok", estimate=value, low=lo, high=hi,
                base=base, support=n, reason=reason)


def _fixed(n, reason):
    return dict(status="exact", estimate=n, low=n, high=n, base=n, reason=reason, support=0)


def _band(values):
    return tuple(map(round, np.quantile(values, [.1, .5, .9], method="nearest")))


def value_breakdown(state, result, evidence, parts, heads):
    """Split visible items by price certainty. Do not infer known prices from P50."""
    n = len(state.get('items', ()))
    known = amount = lower = upper = 0
    # Extra slots reserved by the solver are still in the hidden prediction.
    for pool in evidence.pools[:n]:
        prices = V[pool]
        lo, hi = int(prices.min()), int(prices.max())
        if lo == hi:
            known += 1
            amount += lo
        else:
            lower += lo
            upper += hi
    rest = n - known
    visible = 0 if not rest else None
    value = heads['hidden_value']
    hidden = value.get('estimate')
    locked = result.get('mode') == '算术锁价'
    if rest and not result.get('warnings'):
        if value.get('status') == 'exact' and hidden == 0:
            visible = result['median'] - amount
        elif 'box_values' in parts and 'hidden_value' in parts:
            # Subtract within each paired draw before taking a median. The
            # independently corrected hidden estimate never sets this price.
            visible = round(float(np.median(parts['box_values'] - parts['hidden_value']))) - amount
        if visible is not None:
            visible = min(upper, max(lower, visible))
    subtotal = None
    if type(hidden) is int and visible is not None and not result.get('warnings'):
        subtotal = amount + visible + hidden
        if (not evidence.floor <= subtotal <= evidence.ceiling
                or locked and subtotal != result['median']):
            subtotal = None
    return dict(priced_count=known, priced_value=amount, unpriced_count=rest,
                unpriced_value=visible, total=subtotal, locked=locked)


def predict(state, result, evidence, board, parts, models):
    # Do not derive identities from a single solver layout. Dashed marks can
    # constrain the draws but never remove an item from the hidden component.
    n = len(state.get("items", ()))
    visible = evidence.pools[:n]  # exclude reservations for unlocated items
    total = evidence.known.get(8201)
    known_count = total - n if total is not None else None
    if known_count is None and evidence.known.get("cells") is not None:
        if sum(int(A[p].min()) for p in visible) == evidence.known["cells"]:
            known_count = 0
    if known_count == 0:
        return {key: _fixed(0, "已见全部藏品") for key in FIELDS}
    missing = dict(status="unavailable", estimate=None, support=0, reason="当前线索无法拆分")
    count = _fixed(known_count, "总件数减去实线轮廓") if known_count is not None else missing
    value = missing
    visible_min = sum(int(V[p].min()) for p in visible)
    visible_max = sum(int(V[p].max()) for p in visible)
    if result["mode"] == "算术锁价" and visible_min == visible_max:
        value = _fixed(max(0, result["median"]-visible_min), "整箱锁价减去已确定的价值")
    if board is None or "hidden_value" not in parts or (result.get("packing") or {}).get("feasible") == 0:
        return dict(hidden_count=count, hidden_value=value)

    counts = (board[:, n:] != PAD).sum(1)
    keep = counts == known_count if known_count is not None else np.ones(len(counts), bool)
    if evidence.counts.get("全箱"):
        keep &= np.isin(counts+n, list(evidence.counts["全箱"]))
    if not keep.any():
        return dict(hidden_count=count, hidden_value=value)
    counts = counts[keep]
    prices = parts["hidden_value"][keep]
    low, base, high = _band(counts)
    vlow, vbase, vhigh = _band(prices)
    # After calibration a part must still fit under P50 minus guaranteed
    # visible costs. Keep the raw P10–P90 band for the uncertainty display.
    value_cap = max(0, result["median"]-visible_min)
    vlow = max(0, result["low"]-visible_max, min(value_cap, vlow))
    vhigh = min(vhigh, max(0, result["high"]-visible_min))
    vbase = min(value_cap, vhigh, max(vlow, vbase))
    x = features(state, result, base, vbase)
    if known_count is None:
        options = np.unique(counts)
        count = _head(x, models.get("hidden_count", {}), base, low, high, options)
        if np.any(np.diff(options) > 1):
            count["options"] = options.tolist()
    if value is missing and vlow <= vhigh:
        # A collapsed or conflicting posterior is a poor anchor for a
        # price residual. Keep the mathematical split available as a guide.
        model = {} if result.get("warnings") else models.get("hidden_value", {})
        value = _head(x, model, vbase, vlow, vhigh)
        value["cap"] = value_cap
        value["estimate"] = min(value["estimate"], value_cap) if count["estimate"] else 0
        if result.get("warnings"):
            value["math_warning"] = True
    if result.get("warnings"):
        for head in (count, value):
            if head["status"] in ("ok", "limited"):
                head.update(status="limited", reason="估价有警告，区间可能偏窄")
    return dict(hidden_count=count, hidden_value=value)
