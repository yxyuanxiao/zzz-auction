"""用完整结算盘测试铺放求解器，默认执行 python -m tools.layout_check。

按件独立遮挡位置，只保留遮挡件的宽高和数量。原盘保证有解，任意
满足相同约束的重排都算通过。不使用价值，不检验估价或无解盘识别率。
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from time import perf_counter_ns

from auction.packing import CODES, solve


ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'references'


def footprint(row, col, w, h):
    """独立按坐标验算，避免把跨行矩形误判成合法位掩码。"""
    if not (0 <= row < row+h <= 10 and 0 <= col < col+w <= 12):
        raise ValueError('越界')
    if 10*w+h not in CODES or h >= 10:
        raise ValueError('不支持的尺寸')
    return sum(1 << (12*y+x) for y in range(row, row+h) for x in range(col, col+w))


def read_boards():
    for room in ('public', 'elite'):
        path = REF / 'auction-tycoon-mumu' / 'data' / f'{room}.json'
        for match in json.loads(path.read_bytes())['matches']:
            pieces = [(p['top']-1, p['left']-1, p['width'], p['height']) for p in match['slots']]
            yield room, str(match['id']), pieces, None
    folder = REF / 'zzz-auction' / 'backtest_data' / 'Wuwang777'
    paths = sorted(folder.rglob('*_log.json'))
    if not paths:
        raise FileNotFoundError(f'{folder} 缺少结算日志')
    for path in paths:
        board = json.loads(path.read_bytes())['settled_board']
        pieces = [(p['r'], p['c'], p['w'], p['h']) for p in board['items']]
        yield 'Wuwang777', path.relative_to(folder).as_posix(), pieces, board


def validate(pieces, board):
    if board is not None and board['status'] != 'complete':
        raise ValueError('结算记录不完整')
    used, shapes = 0, []
    for row, col, w, h in pieces:
        mask = footprint(row, col, w, h)
        if mask & used:
            raise ValueError('藏品重叠')
        used |= mask
        shapes.append((10*w+h, mask))
    area = bin(used).count('1')
    if used != (1 << area)-1:
        raise ValueError('前 N 格存在空洞')
    if not 90 <= area <= 118:
        raise ValueError('占格数超出 90–118')
    if board is not None:
        grid = [[None]*12 for _ in range(10)]
        for piece, (r, c, w, h) in zip(board['items'], pieces):
            for y in range(r, r+h):
                for x in range(c, c+w):
                    grid[y][x] = piece['id']
        if board['occupied_cells'] != area or board['grid'] != grid:
            raise ValueError('结算网格和矩形不一致')
    return shapes


def valid_solution(placements, free, hidden):
    try:
        found = Counter()
        for code, index in placements:
            mask = footprint(*divmod(index, 12), *divmod(code, 10))
            if mask & free != mask:
                return False
            free ^= mask
            found[code] += 1
        return not free and found == hidden
    except (TypeError, ValueError, OverflowError):
        return False


def percentiles(values):
    ordered = sorted(values)
    return {f'p{p}': ordered[round((len(ordered)-1)*p/100)] for p in (50, 95, 99)}


def check(boards, percent, seed, budget):
    # 每档重置相同随机种子，使高遮挡率的隐藏集合包含低遮挡率的集合。
    rng = Random(seed)
    outcomes = dict(passed=0, unknown=0, false_rejection=0, invalid_solution=0)
    nodes, times, errors = [], [], []
    hidden_count = total_count = 0
    for key, shapes in boards:
        free, hidden = 0, Counter()
        total_count += len(shapes)
        for code, mask in shapes:
            if rng.random() < percent/100:
                free |= mask
                hidden[code] += 1
                hidden_count += 1
        counts = [hidden[code] for code in CODES]
        start = perf_counter_ns()
        answer, visited = solve(free, counts, budget=budget)
        times.append((perf_counter_ns()-start)/1000)
        nodes.append(visited)
        if answer is None:
            outcomes['unknown'] += 1
        elif answer is False:
            outcomes['false_rejection'] += 1
            errors.append(dict(board=key, error='false_rejection'))
        elif valid_solution(answer, free, hidden):
            outcomes['passed'] += 1
        else:
            outcomes['invalid_solution'] += 1
            errors.append(dict(board=key, error='invalid_solution'))
    return dict(mask_percent=percent, actual_percent=round(100*hidden_count/total_count, 3),
                boards=len(boards), **outcomes, errors=errors, nodes=percentiles(nodes),
                total_ms=round(sum(times)/1000, 2), solve_us=percentiles(times))


def run(seed=341, budget=600):
    boards, excluded, sources = [], [], Counter()
    for source, name, pieces, board in read_boards():
        key = f'{source}/{name}'
        try:
            shapes = validate(pieces, board)
        except ValueError as exc:
            excluded.append(dict(board=key, reason=str(exc)))
            continue
        boards.append((key, shapes))
        sources[source] += 1
    if len(sources) != 3:
        raise ValueError(f'须有三个来源的有效棋盘，实际为 {dict(sources)}')
    return dict(seed=seed, budget=budget, sources=sources, excluded=excluded,
                method='仅用完整、无重叠且连续占用前 90–118 格的真解。按件随机遮位置，保留宽高，允许重排。'
                       'unknown 为超限，false_rejection 为真解错杀，invalid_solution 为摆法错误。'
                       '只计 solve 调用耗时。此项不验证估价、无解盘识别率或连续占格假设。',
                results=[check(boards, p, seed, budget) for p in (20, 50, 75, 100)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=341)
    parser.add_argument('--budget', type=int, default=600)
    parser.add_argument('--output', type=Path, default=ROOT/'reports'/'layout_check.json')
    args = parser.parse_args()
    report = run(args.seed, args.budget)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(text+'\n', encoding='utf8')
    print(text)
    if any(row['false_rejection'] or row['invalid_solution'] for row in report['results']):
        raise SystemExit(1)
