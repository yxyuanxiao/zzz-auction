"""Read the local dataset and audit two pre-auction deductions offline.

Run with python -X utf8 -m studies.constraint_study. Only the report is written.
"""
from collections import Counter
import json

import numpy as np

from auction.boards import geometry, training_board
from auction.catalog import A, GRADES, ITEMS, LOG, MASK, REF, ROOT, SHAPE, V
from auction.evidence import Evidence
from auction.geometry import rectangles, tile
from auction.price_support import deduce


def grade_bounds(e):
    """Conditional on reliable dashed grades, without assuming top-left marks.

    Select pairwise incompatible cells greedily. A shared rectangle could
    represent a single item, so compatible cells do not count twice.
    """
    if len(e.grid.placed) != len(e.pools):
        return {}
    bounds = {}
    for q in GRADES:
        points = set()
        for mark in e.state.get('partial', []):
            if mark.get('q') != q:
                continue
            try:
                pos = 1 << tile(mark.get('x'), mark.get('y'))
            except ValueError:
                continue
            if not pos & e.grid.used:
                points.add(pos)
        if not points:
            continue
        placements = {b for shape in set(SHAPE[e.hidden & MASK[q]])
                      for b in rectangles(int(shape)) if not b & e.grid.used}
        choices = [{b for b in placements if b & pos} for pos in sorted(points)]
        if not all(choices):
            continue
        def largest(group):
            return max(bin(b).count('1') for b in group)

        taken = set()
        sizes = []
        for group in sorted(choices, key=largest):
            if not taken.intersection(group):
                sizes.append(largest(group))
                taken.update(group)
        forced = [int(A[p].max()) for p in e.pools if MASK[q][p].all()]
        other = [int(A[p].max()) for p in e.pools if MASK[q][p].any() and not MASK[q][p].all()]
        cap = max([largest(placements)] + other)
        rest = max(0, e.groups.get(q, {}).get('area', 0) - sum(forced) - sum(sizes))
        bounds[q] = (len(forced), len(sizes), (rest + cap - 1) // cap)
    return bounds


def _prices(pool):
    return sorted(set(map(int, V[pool])))


def _summary(e, d):
    notes = []
    visible = []
    for i, (original, after) in enumerate(zip(e.pools, d.pools)):
        before = original & e.allowed
        if np.array_equal(before, after):
            continue
        visible.append(i)
        item = e.state['items'][i]
        x, y = item.get('x', '?'), item.get('y', '?')
        old, new = _prices(before), _prices(after)
        if len(old) != len(new) and len(new) <= 4:
            values = ' / '.join(f'{v:,}' for v in new)
            notes.append(f'({x},{y}) 从 {len(old)} 种价缩至 {values}')
    removed = (e.hidden & e.allowed) & ~d.hidden
    for q in GRADES:
        odd = MASK[q] & (V % 100 == 50)
        total = e.groups.get(q, {}).get('total')
        if total and odd.sum() == 1 and (removed & odd).any():
            item = ITEMS[int(np.flatnonzero(odd)[0])]
            parity = '奇数' if total % 100 else '偶数'
            notes.append(f"{q} 级总价 {total:,}，{item['name']}的件数必为{parity}，"
                         f"未见物品中已排除该单价 {item['price']:,}")
    for scope, rows in d.branches.items():
        name = f'{scope} 格物品' if isinstance(scope, int) else scope
        values = sorted({r.count for r in rows})
        if values != e.counts[scope]:
            gone = sorted(set(e.counts[scope]) - set(values))
            notes.append(f'{name} 排除件数 ' + '、'.join(map(str, gone)))
        for q, pair in rows[0].subtotals.items():
            ids, price = pair
            if len(ids) > 1 and all(r.subtotals.get(q) == pair for r in rows):
                notes.append(f'{name}内已知的 {len(ids)} 件 {q} 合计 {price:,}')
        if all(len(r.visible) + 1 == r.count and len(r.extra) == 1 and
               r.extra == rows[0].extra for r in rows):
            notes.append(f'{name}另有一件，价格为 {rows[0].extra[0]:,}')
    for size in (1, 2, 4, 6, 9, 12):
        z = MASK['Z'] & (A == size)
        if (removed & z).any() and not (d.hidden & z).any():
            notes.append(f'未见物品可排除 {size} 格 Z')
    return visible, int(removed.sum()), notes


def audit(samples, boards):
    ids = {item['id']: i for i, item in enumerate(ITEMS)}
    games, changed, verified, checks, focused, conflicts = [set() for _ in range(6)]
    final, rows = [], []
    paired = 0
    errors = []
    for sample in samples:
        match = sample['match_id']
        games.add(match)
        state = sample['observation']['state']
        stamp = sample['settled_at'][:16].replace('T', ' ')
        try:
            e = Evidence(state, refine=False)
            d = deduce(e)
            bounds = grade_bounds(e)
        except ValueError as exc:
            errors.append(f"{stamp} 第 {sample['round']} 轮推断冲突，{exc}")
            continue
        visible, removed, notes = _summary(e, d)
        narrowed = bool(visible or removed or any({r.count for r in branches} != set(e.counts[s])
                                                 for s, branches in d.branches.items()))
        if narrowed:
            changed.add(match)
        # Only now read labels. Compare by match and full rectangle, once
        # per identified item across rounds. Never feed receipts into deduce.
        board = training_board(boards.get(match), state, sample['label']['box_value'])
        if board:
            paired += 1
            verified.add(match)
            located = {geometry(item): i for i, item in enumerate(state.get('items', []))}
            for item in board['items']:
                if item.get('id') not in ids or board.get('identity_issue'):
                    continue
                key = match, geometry(item)
                idx = ids[item['id']]
                i = located.get(key[1])
                after = d.hidden if i is None else d.pools[i]
                checks.add(key)
                if i in visible:
                    focused.add(key)
                if not after[idx]:
                    conflicts.add(key)
                    errors.append(f"{stamp} 第 {sample['round']} 轮排除结算物品 {key[1]}")
            if board['graded'] == len(board['items']):
                counts = Counter(i['q'] for i in board['items'])
                for q, parts in bounds.items():
                    if counts[q] < sum(parts):
                        errors.append(f"{stamp} 第 {sample['round']} 轮 {q} 件数下界超过结算")
        if sample['round'] != 5:
            continue
        if narrowed:
            final.append(match)
        if bounds:
            limits = '、'.join(f'{q} ≥ {sum(parts)}' for q, parts in bounds.items())
            notes.append('若虚线可信，件数满足 ' + limits)
        if notes or narrowed:
            rows.append(f"| {stamp} | {'有' if board else '无'} | {len(visible)} | {removed} | "
                        + ('<br>'.join(notes) or '仅缩小候选范围') + ' |')
    lines = [
        '# 拍前线索的逐件反推', '',
        f'复核 {len(games)} 局、{len(samples)} 条回合快照。价格规则在 {len(changed)} 局缩小了候选范围，'
        f'其中 {len(set(final))} 局在终拍时仍能缩小范围。',
        f'取得 {len(verified)} 局双帧结算棋盘，配对 {paired} 条快照。按局和完整轮廓去重，'
        f'核对了 {len(checks)} 件有身份的物品，其中 {len(focused)} 件有过可见候选缩减。'
        f'被排除的已识别物品有 {len(conflicts)} 件。', '',
        '只使用当轮实线、图鉴和数值线索计算价格。对每种可能件数分别检查可凑出的总价，'
        '再对各分支取并集。大范围计算超出预算时放宽为上下界。保留候选不代表存在完整排布。',
        '虚线件数下界单独列出，未参与价格筛选。同一矩形能覆盖的提示不重复计件。'
        '结算只用于核对，棋盘完整时仍可能有物品身份缺失。上述数字不衡量估价误差。', '',
        '## 终拍推断明细', '',
        '时间按结算记录。可见列为候选缩小的轮廓数，未见列为从未见物品候选池排除的图鉴条目数。'
        '坐标从左上角 (1,1) 起算，先列后行。', '',
        '| 结算时间 | 双帧棋盘 | 可见 | 未见 | 部分推断 |',
        '| --- | --- | ---: | ---: | --- |', *rows, '',
        '## 冲突与跳过', '', *(['- ' + err for err in errors] or ['未发现冲突，所有快照均已处理。']),
    ]
    return '\n'.join(lines) + '\n'


def card_signals(samples, boards, decisions):
    """Exploratory diagnostics. No card-based filters are applied to the solver."""
    lines = ['', '## 可以进一步验证的卡面信息', '']
    last = {s['match_id']: s for s in samples if s['round'] == 5}
    if LOG.is_file():
        previous, seen = {}, set()
        with LOG.open(encoding='utf8') as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = row.get('match_id')
                if key not in last or key not in boards or 'state' not in row:
                    continue
                old = previous.get(key)
                previous[key] = row
                if old is None:
                    continue
                clues = set(row.get('confirmed_clues', [])) - set(old.get('confirmed_clues', []))
                if len(clues) != 1 or not clues & {15001, 15003, 15004, 15006, 15007}:
                    continue
                event = key, row.get('round'), next(iter(clues))
                before = {geometry(m) for m in old['state'].get('items', [])}
                after = {geometry(m) for m in row['state'].get('items', [])}
                if not before <= after or len(after - before) != 1 or event in seen:
                    continue
                x, y, w, h = (after - before).pop()
                board = training_board(boards[key], row['state'], last[key]['label']['box_value'])
                if board:
                    seen.add(event)
                    biggest = max(m['w'] * m['h'] for m in board['items'])
                    lines.append(f"- {row['ts'][:19].replace('T', ' ')} 出现最大占格卡，"
                                 f"仅新增 ({x},{y}) 的 {w}×{h} 轮廓，结算最大为 {biggest} 格。")
    lines += ['', '最大占格允许并列。只有在识别稳定且能确认是该卡揭示的物品时，'
              '才能用这个面积限制其他物品。以上为相邻记录对照，未参与价格筛选。', '']
    preview = {3005, 8105, 8206, 8305, 8504}
    for s in decisions:
        if s['match_id'] not in last:
            continue
        obs = s['observation']
        for card in obs.get('offers', []):
            code = card.get('id')
            if code in preview and card.get('buy_enabled') and not card.get('confirmed'):
                known = last[s['match_id']]['observation']['state'].get('known', {})
                unit = {8105: '格', 8206: '件', 8305: '币', 8504: '币/件'}.get(code, '')
                result = f"同局终拍记录为 {known[str(code)]:,} {unit}" if str(code) in known else '无同号数值核对'
                lines.append(f"- {obs['ts'][:19].replace('T', ' ')} 可购买 Z 级专属卡 {code}，{result}。")
    path = REF / 'auction-tycoon-mumu/data/elite.json'
    if path.is_file():
        counts = Counter()
        for game in json.loads(path.read_bytes())['matches']:
            grades = [i['rarity'] for i in game['slots']]
            if not grades or None in grades:
                continue
            data = game['sample']
            rules = [o.get('rule') for o in data['clue_offers']] + [o.get('panel_rule') for o in data['clue_lots']]
            shown = any(rule and rule.get('grade') == 'Z' for rule in rules)
            counts[shown, 'Z' in grades] += 1
        lines += ['', f'另查 JD-SkQ 的新贵场记录（本机 `references/auction-tycoon-mumu/data/elite.json`，'
                  f'CC BY-NC 4.0），共 {sum(counts.values())} 局品质齐全。按局统计个人候选和公共竞拍卡面。', '',
                  '| 卡面记录 | 结算有 Z | 结算无 Z |', '| --- | ---: | ---: |',
                  f'| 出现 Z 专属卡 | {counts[True, True]} | {counts[True, False]} |',
                  f'| 未记录 Z 专属卡 | {counts[False, True]} | {counts[False, False]} |', '',
                  '这项关联可能受版本、选场和记录完整度影响。出现专属卡只能用作概率提示，'
                  '没有记录到专属卡也不能排除有 Z 的盘面。']
    return '\n'.join(lines) + '\n'


def main():
    folder = ROOT / 'local' / 'dataset'

    def read(name):
        path = folder / name
        if name != 'samples.jsonl' and not path.is_file():
            return []
        return [json.loads(line) for line in path.read_bytes().splitlines() if line]

    samples = read('samples.jsonl')
    boards = {r['match_id']: r['label']['settlement_board'] for r in read('boards.jsonl')}
    result = audit(samples, boards) + card_signals(samples, boards, read('decisions.jsonl'))
    path = folder.parent / 'constraint_study.md'
    path.write_text(result, encoding='utf8')
    print(*result.splitlines()[2:4], path, sep='\n')


if __name__ == '__main__':
    main()
