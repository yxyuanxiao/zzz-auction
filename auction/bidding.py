"""Mathematical bid ceilings in auction coins, independent of wallet or UI."""
from .metadata import ROOMS


NORMAL_BID_FIELDS = {"p25": "p25", "p37.5": "p37_5", "p50": "median"}
NORMAL_BIDS = tuple(NORMAL_BID_FIELDS)
DEFAULT_NORMAL_BID = "p25"
LOW_SAMPLE_BIDS = ("pause", "p10", "p25", "p50")
DEFAULT_LOW_SAMPLE_BID = "p50"
FINAL_BID_MODES = ("step", "minimum")
DEFAULT_FINAL_BID_MODE = "step"
DEFAULT_MINIMUM_BID_SECONDS = 8
DEFAULT_FINAL_STOP_SECONDS = 3
MIN_FINAL_STOP_SECONDS = 1
DEFAULT_PUBLIC_STOP_SECONDS = 3
MIN_PUBLIC_STOP_SECONDS = 1
MAX_PUBLIC_STOP_SECONDS = 60
MIN_BID_SECONDS = 3
MAX_BID_SECONDS = 60
SAMPLE_WARNING = "有效样本不足，请核对线索，区间可能偏窄"


def check_normal_bid(strategy):
    if type(strategy) is not str or strategy not in NORMAL_BIDS:
        raise ValueError("常规终拍请选择 P25、P37.5 或 P50")


def check_public_stop(seconds):
    if type(seconds) is not int or not MIN_PUBLIC_STOP_SECONDS <= seconds <= MAX_PUBLIC_STOP_SECONDS:
        raise ValueError(f"公共线索停止出价秒数须为 {MIN_PUBLIC_STOP_SECONDS} 到 {MAX_PUBLIC_STOP_SECONDS} 秒的整数")


def check_final_options(mode, seconds, stop_seconds=DEFAULT_FINAL_STOP_SECONDS):
    if mode not in FINAL_BID_MODES:
        raise ValueError("终拍出价方式请选择逐档加价或优先最低出价")
    if type(seconds) is not int or not MIN_BID_SECONDS <= seconds <= MAX_BID_SECONDS:
        raise ValueError(f"最低出价倒计时须为 {MIN_BID_SECONDS} 到 {MAX_BID_SECONDS} 秒的整数")
    if type(stop_seconds) is not int or not MIN_FINAL_STOP_SECONDS <= stop_seconds <= MAX_BID_SECONDS:
        raise ValueError(f"停止出价秒数须为 {MIN_FINAL_STOP_SECONDS} 到 {MAX_BID_SECONDS} 秒的整数")
    if mode == "minimum" and stop_seconds > seconds:
        raise ValueError("停止出价秒数不能大于最低出价开始秒数")


def ceiling(value, room, spent):
    start, step = ROOMS[room]
    remaining = value - room - spent
    return 0 if remaining < start else start + ((remaining - start) // step) * step


def normal_policy(result, strategy, room, spent):
    """Apply the configured quantile once, to a fresh P25 estimate only."""
    check_normal_bid(strategy)
    if strategy == DEFAULT_NORMAL_BID:
        return result
    if result.get("warnings") or (result.get("packing") or {}).get("feasible", 1) == 0:
        # Only final_policy may make a low-sample exception.
        return dict(result, normal_bid=strategy, bid_cap=0)
    p25, median = result.get("p25"), result.get("median")
    value = result.get(NORMAL_BID_FIELDS[strategy])
    if (not all(type(v) is int for v in (p25, value, median))
            or not 0 <= p25 <= value <= median
            or result.get("bid_cap") != ceiling(p25, room, spent)):
        return dict(result, normal_bid=strategy, bid_cap=0,
                    warnings=["常规终拍分位或原始上限未核实，暂停自动付款"])
    return dict(result, normal_bid=strategy, bid_cap=ceiling(value, room, spent))


def next_quote(room, final):
    """The first bid in the rich room is 600,000 despite its 500,000 step."""
    start, step = ROOMS.get(room, (None, None))
    top = final.get("highest")
    if type(top) is not int or top < 0 or not step or final.get("step") != step:
        return None
    if top and (top < start or (top - start) % step):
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
