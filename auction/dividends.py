"""Settlement arithmetic. Amounts are integer auction coins, not bid counts."""
from .metadata import ROOMS


def share(winner_cost, value):
    """Empirical rule for each losing seat. Also works on integer arrays."""
    loss = winner_cost - value
    if isinstance(loss, (int, float)):
        return max(0, loss) // 4
    return loss.clip(min=0) // 4


def break_even_bid(value, room, cost):
    """Conservative rival quote. Count their entry but no optional purchases."""
    start, step = ROOMS[room]
    needed = value + 4*cost - room
    return start + max(0, (needed - start + step - 1) // step) * step


def received(row):
    """Observed gross dividend on a loss. Missing payout/expense stays unknown."""
    if row.get("event") != "settlement" or row.get("won") is not False:
        return None
    state = row.get("state")
    if not isinstance(state, dict) or state.get("round") != 5 or row.get("receipt_issue"):
        return None
    room, spent, net = state.get("room"), state.get("spent"), row.get("net")
    if (type(room) is int and room in ROOMS and type(spent) is int and spent >= 0
            and type(net) is int and net + room + spent >= 0):
        gross = net + room + spent
        cost, value = row.get("winner_cost"), row.get("actual")
        if cost is not None and (type(cost) is not int or type(value) is not int
                                 or cost <= room or share(cost, value) != gross):
            return None
        return gross
    return None
