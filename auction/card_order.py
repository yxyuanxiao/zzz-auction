"""Common tie break for displayed scores and actionable offers."""
from .metadata import CLUES


def reveal(key):
    """Which population is sampled, how many draws and which fields."""
    if 2001 <= key <= 2706:
        family, n = 'random', key % 10
    elif key in (5001, 5002, 5004):
        family, n = 'category', 2 if key == 5002 else 1
    elif 14001 <= key <= 16008:
        family, n = key // 1000, 1
    else:
        return None, 0, frozenset()
    text = CLUES.get(key, {}).get('text', '').replace('最高品质', '')
    fields = ('轮廓', '品质', '品类', '单价') if '完整信息' in text else (
        field for field in ('轮廓', '品质', '品类') if field in text)
    return family, n, frozenset(fields)


def order_key(score, cost, clue):
    _, n, fields = reveal(clue)
    return -score, cost, -n * len(fields), clue


def reprice(previous, result, state):
    """Reuse a complete math ranking only when the sole change is the prices."""
    costs = state["costs"]
    if (not result or not previous or not result.get("engine", "").startswith("math-")
            or dict(previous, costs=costs) != state):
        return
    # information.rank computes gains jointly for this exact set of offers.
    # Never borrow a displayed preview or mutate an earlier training row.
    ranking = []
    for row in result.get("ranking", ()):
        key = str(row["id"])
        cost, gain = costs.get(key), row.get("gain")
        if (type(cost) is not int or cost <= 0 or type(gain) is not int
                or row.get("cost") != previous["costs"].get(key)
                or type(row.get("cost")) is not int or row.get("score") != gain - row["cost"]):
            return
        updated = dict(row, cost=cost, score=gain-cost)
        if 'decision_gain' in row:
            updated['decision_net']=row['decision_gain']-cost
        ranking.append(updated)
    if not ranking or len(ranking) != len(costs) or {r["id"] for r in ranking} != set(state["options"]):
        return
    ranking.sort(key=lambda r: order_key(r["score"], r["cost"], r["id"]))
    return dict(result, ranking=ranking)
