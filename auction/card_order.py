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
