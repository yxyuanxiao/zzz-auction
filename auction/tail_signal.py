"""Read-only checks for a heavy upper tail. No payment or ranking inputs."""
from .opponent_beta import _final_evidence

CUT = 5_000_000
FRACTION = .20


def scenario(turn, share, upper, low, mid, high, warning=False):
    """An upper-quartile scenario only, never an inferred fair price."""
    if (warning or type(turn) is not int or turn != 2
            or type(share) not in (float, int) or not FRACTION <= share <= 1
            or not all(type(x) is int for x in (low, mid, upper, high))
            or not 0 < low < mid < upper <= high < 100_000_000 or high < CUT):
        return None
    return upper


def note(snap):
    """Derive a panel hint from just this frame. Never carry a stale quote."""
    state = snap.get('state') or {}
    result = snap.get('result') or {}
    if (snap.get('stage') != '最终拍卖' or state.get('round') != 5
            or state.get('room') != 50000 or state.get('agent') != '叶瞬光'
            or result.get('mode') == '算术锁价' or result.get('warnings')):
        return ''
    high = result.get('high')
    if type(high) is not int or high <= 0:
        return ''
    tail = result.get('upper_tail') or {}
    if not isinstance(tail, dict):
        return ''
    hint = scenario(snap.get('last_clue_round'), tail.get('share'), tail.get('p75'),
                    result.get('low'), result.get('median'), high)
    lines = []
    if hint:
        lines.append(f"高价情景  P75 {hint:,}  ·  模拟中 {tail['share']:.0%} 达到 500 万")
    final = snap.get('final')
    if (isinstance(final, dict) and final.get('leading') is False and final.get('step') == 250000):
        rival, _, _ = _final_evidence(50000, final, snap.get('confirmed_bid'))
        if rival and rival >= CUT and rival > high:
            lines.append("对手报价已超过模拟 P90，不能据此认定箱值")
    return '  ·  '.join(lines) + '  ·  不参与出价' if lines else ''
