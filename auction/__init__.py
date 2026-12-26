"""Local auction companion. All amounts are in auction coins."""
from datetime import datetime
import json
import os

from .metadata import AGENTS, DATA, LOG, ROOMS
from .bidding import DEFAULT_NORMAL_BID, SAMPLE_WARNING, ceiling

# Tiny matrix operations here do not need a BLAS workspace per logical CPU.
# Set this before either NumPy or SciPy starts, only in this process.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')


def _distribution(y):
    """Bin the final resampled box values. Keep the tails and their mass."""
    import numpy as np
    # Integer edges give half-open bins [start, stop), even for fitted prices
    # with fractional coins. Avoid storing the draws in every snapshot.
    coins = np.floor(y).astype(np.int64)
    lo, hi = int(coins.min()), int(coins.max())
    if lo == hi:
        return dict(start=lo, step=0, counts=[len(coins)])
    # Round up to a readable width. Alignment to coin multiples may add
    # one partial bin to the target of 30.
    minimum = (hi - lo + 29) // 30
    scale = 10 ** max(0, len(str(minimum)) - 2)
    step = next(n * scale for n in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100)
                if n * scale >= minimum)
    start = lo // step * step
    return dict(start=start, step=step, counts=np.bincount((coins - start) // step).tolist())


def predict(state, *, use_ai=False, seed=341, samples=4096, beta=None):
    import numpy as np
    from .evidence import Evidence, number
    from .sampling import sample
    from .witness import Miss
    from .information import rank
    from .packing import prepare
    from .averages import describe
    from .ye_skill import describe as describe_categories

    state = dict({'room':50000,'agent':'叶瞬光','round':1}, **state)
    room = state['room']
    if room not in ROOMS or state['agent'] not in AGENTS or state['round'] not in range(1,6):
        raise ValueError('请核对场次、代理人和回合')
    spent = number(state.get('spent',0))
    e = Evidence(state)
    if beta is None and use_ai:
        from .beta import Beta
        beta = Beta.load(room, state["agent"])
    parts = {} if beta is not None else None
    scoring = {} if state.get('options') else None
    e.review_enabled = room==50000 and state['round']>=2
    prepare(e)
    describe_categories(e)
    e.deductions.extend(describe(e,whole=True))
    warnings = []
    low_sample_final = False
    exact = e.floor==e.ceiling or len(e.targets)==1
    if exact:
        value = next(iter(e.targets.values()),e.floor)
        board, y, eff = None,np.array([value]),None
        mode = '算术锁价'
    else:
        first = None
        try:
            first = sample(e,room,np.random.default_rng(seed),samples,parts=parts,scoring=scoring)
        except Miss:
            pass
        if first is not None and first[2] >= 40:
            board,y,eff = first
        else:
            try:
                board,y,eff = sample(e,room,np.random.default_rng(seed+1),samples*3,
                                     guide=True,parts=parts,scoring=scoring)
            except Miss:
                if first is not None:
                    board,y,eff = first
                else:
                    # Never authorize a payment from a relaxed likelihood.
                    warnings.append('未采到符合单件线索的组合，放宽单件条件仅供参考，请复核线索')
                    board,y,eff = sample(e,room,np.random.default_rng(seed+1),samples*3,
                                         guide=True,parts=parts,scoring=scoring,legacy_witness=True)
        mode = '均价反推' if e.targets or '全箱' in e.domains else '约束采样'
        varied = np.ptp(y) > 0
        if eff < 40 or not varied:
            warnings.append(SAMPLE_WARNING)
            low_sample_final = state['round'] == 5 and eff < 40 and varied
    low, safe, middle, median, high = map(round,np.quantile(y,[.10,.25,.375,.50,.90]))
    cap = 0 if warnings else ceiling(safe, room, spent)
    if e.packing and 'feasible' in e.packing:
        stats = e.packing
        e.deductions.append(f"整盘形状组合，已摆出 {stats['feasible']} 组，排除 {stats['rejected']} 组，"
                            f"待定 {stats['unknown']} 组")
        if not stats['feasible']:
            warnings.append('采样未找到可验证的整盘组合，请复核位置及线索')
            cap = 0
    if scoring is not None:
        scoring['warning']=bool(warnings)
    result = dict(engine='math-v3.7',deductions=e.deductions,packing=e.packing,layout=e.layout,
                  mean=round(float(y.mean())),median=median,low=low,p25=safe,p37_5=middle,high=high,
                  normal_bid=DEFAULT_NORMAL_BID,
                  bid_cap=cap,mode=mode,ai=None,warnings=warnings,
                  effective_samples=None if eff is None else round(eff),
                  candidates=sorted((e.targets or e.domains.get('全箱',{})).values()),
                  ranking=rank(state,e,board,y,room,scoring=scoring))
    if (room == 50000 and state['agent'] == '叶瞬光' and state['round'] == 5
            and not exact and not warnings):
        from .tail_signal import CUT
        result['upper_tail'] = dict(share=float(np.mean(y >= CUT)), p75=round(float(np.quantile(y, .75))))
    if getattr(e, 'refined', None):
        detail = e.refined
        if warnings:
            detail = {k:v for k,v in detail.items() if k in ('ordered','ess','shapes')}
        result['refined'] = detail
        if 'ordered' in detail:
            grid = detail['ordered']
            e.deductions.append(f"按连续铺放和虚线起点假设，至少 {grid['min_items']} 件（仅供核对）"
                                if grid['marks'] else f"按连续铺放推算至少 {grid['min_items']} 件（仅供核对）")
    if low_sample_final and warnings == [SAMPLE_WARNING]:
        # The quote policy belongs to the live match. A standalone prediction
        # still pauses by default, and a collapsed sample never offers a quote.
        result["low_sample_caps"] = {
            name: ceiling(value, room, spent)
            for name, value in (("p10", low), ("p25", safe), ("p50", median))
        }
    if use_ai and not exact:
        from .neural import estimate
        result['ai'] = estimate(state,result)
    if beta is not None:
        if board is not None:
            # Aligned with the hidden subtotals, never stored in the snapshot.
            parts["box_values"] = y
        result["beta"] = beta.estimate(state, result, e, board, parts)
    if not exact and state['round'] == 5:
        from .intervals import reference
        interval = reference(state, low, high, e.floor, e.ceiling)
        if interval is not None:
            result['calibrated_interval'] = interval
    if not exact:
        result['distribution'] = _distribution(y)
    return result


def record(match_id, state, result, actual=None, bid=None, **extra):
    return _record(LOG, match_id, state, result, actual, bid, **extra)


def _record(path, match_id, state, result, actual=None, bid=None, **extra):
    """Build a validated event. An explicit None path keeps it in memory only."""
    from .evidence import number
    if not match_id:
        raise ValueError('局号不能为空')
    if actual is not None and (not number(actual) or actual%50):
        raise ValueError('结算箱值应为 50 的正整数倍')
    if bid is not None:
        number(bid)
    row = dict(extra,match_id=match_id,ts=datetime.now().astimezone().isoformat(),
               state=state,result=result,actual=actual,bid=bid)
    row.setdefault('source','screen')
    if path is None:
        return row
    path.parent.mkdir(parents=True,exist_ok=True)
    line = json.dumps(row,ensure_ascii=False,allow_nan=False).encode('utf8')+b'\n'
    with path.open('ab+') as f:
        # Preserve an interrupted last line without corrupting the next event.
        if f.tell():
            f.seek(-1,2)
            if f.read(1)!=b'\n':
                line = b'\n'+line
        f.write(line)
    return row
