"""Mathematical bid ceilings in auction coins, independent of wallet or UI."""
from .metadata import ROOMS


LOW_SAMPLE_BIDS = ("pause", "p10", "p25", "p50")
DEFAULT_LOW_SAMPLE_BID = "p50"
SAMPLE_WARNING = "有效样本不足，请核对线索，区间可能偏窄"


def ceiling(value, room, spent):
    start, step = ROOMS[room]
    remaining = value - room - spent
    return 0 if remaining < start else start + ((remaining - start) // step) * step


def next_quote(room, final):
    """The first bid in the rich room is 600,000 despite its 500,000 step."""
    start, step = ROOMS.get(room, (None, None))
    top = final.get("highest")
    if type(top) is not int or top < 0 or not step or final.get("step") != step:
        return None
    return top + step if top else start


def final_policy(result, strategy):
    """Require explicit, non-degenerate quantiles from the estimator.

    Never infer eligibility from a warning or rounded ESS alone. Preserve the
    warning as a feature of the original estimate, also in archived snapshots.
    """
    caps = result.get("low_sample_caps")
    if not caps:
        return result
    if (strategy not in LOW_SAMPLE_BIDS or strategy == "pause"
            or result.get("warnings") != [SAMPLE_WARNING]
            or (result.get("packing") or {}).get("feasible", 1) == 0
            or type(caps.get(strategy)) is not int or caps[strategy] < 0):
        return dict(result, low_sample_bid="pause", bid_cap=0)
    return dict(result, low_sample_bid=strategy, bid_cap=caps[strategy])


def selected_quantile(result):
    """Only a verified exception is exempt from the normal payment pause."""
    strategy = result.get("low_sample_bid")
    if (strategy in LOW_SAMPLE_BIDS[1:] and result.get("warnings") == [SAMPLE_WARNING]
            and (result.get("low_sample_caps") or {}).get(strategy) == result.get("bid_cap")
            and type(result.get("bid_cap")) is int):
        return strategy.upper()
    return None
