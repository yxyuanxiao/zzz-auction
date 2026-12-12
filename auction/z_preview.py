"""A single, bounded likelihood adjustment for a verified Z-specific offer."""
from math import log

from .catalog import A, MASK, V


# Only new-rich room replays support this association. A conservative 2:1
# heuristic avoids treating the observed 60/60 as a certainty or multiplying
# evidence for repeated observations of the same screen.
_LOG_BONUS = log(2.0)
_NOTICE = '出现过 Z 级专属卡，仅将含 Z 的方案权重乘 2，仍保留无 Z 的可能'


def weight_preview(e, board, w):
    """Adjust log weights once per board, never per item or per card.

    The flag is separate from known facts and confirmed reveals. Neither its
    absence nor the presence of another grade's card carries evidence.
    """
    if e.state.get('z_preview') is not True or e.state.get('room', 50000) != 50000:
        return
    if 8001 in e.known or e.groups.get('Z'):
        return
    red = MASK['Z']
    if not (e.allowed & red).any() or e.ceiling < V[red].min():
        return
    # A Z-only outline already proves existence. Conversely, a full set of
    # observed non-Z items leaves no room to infer any Z from a shop offer.
    visible = [p & e.allowed for p in e.pools]
    if any(not (p & ~red).any() for p in visible):
        return
    room = (e.known.get(8201, e.hi) > len(visible)
            and e.hi > sum(int(A[p].min()) for p in visible))
    if not (room and (e.hidden & red).any()) and not any((p & red).any() for p in visible):
        return
    w[red[board].any(axis=1)] += _LOG_BONUS
    if _NOTICE not in e.deductions:
        e.deductions.append(_NOTICE)
