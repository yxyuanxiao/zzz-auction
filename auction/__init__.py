"""Local auction companion. All amounts are in auction coins."""
from datetime import datetime
import json
import os

from .metadata import AGENTS, DATA, LOG, ROOMS
from .bidding import SAMPLE_WARNING, ceiling

# Tiny matrix operations here do not need a BLAS workspace per logical CPU.
# Set this before either NumPy or SciPy starts, only in this process.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')


def predict(state, *, use_ai=False, seed=341, samples=4096, beta=None):
    import numpy as np
    from .evidence import Evidence, number
    from .sampling import sample
    from .information import rank
    from .packing import prepare
    from .averages import describe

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
    prepare(e)
    e.deductions.extend(describe(e,whole=True))
    warnings = []
    low_sample_final = False
    exact = e.floor==e.ceiling or len(e.targets)==1
    if exact:
        value = next(iter(e.targets.values()),e.floor)
        board, y, eff = None,np.array([value]),None
        mode = '算术锁价'
    else:
        board,y,eff = sample(e,room,np.random.default_rng(seed),samples,parts=parts)
        if eff<40:
            # Guide the retry by count evidence without changing the payment threshold.
            board,y,eff = sample(e,room,np.random.default_rng(seed+1),samples*3,guide=True,parts=parts)
        mode = '均价反推' if e.targets or '全箱' in e.domains else '约束采样'
        varied = np.ptp(y) > 0
        if eff < 40 or not varied:
            warnings.append(SAMPLE_WARNING)
            low_sample_final = state['round'] == 5 and eff < 40 and varied
    low, safe, median, high = map(round,np.quantile(y,[.10,.25,.50,.90]))
    cap = 0 if warnings else ceiling(safe, room, spent)
    if e.packing and 'feasible' in e.packing:
        stats = e.packing
        e.deductions.append(f"整盘形状组合，已摆出 {stats['feasible']} 组，排除 {stats['rejected']} 组，"
                            f"待定 {stats['unknown']} 组")
        if not stats['feasible']:
            warnings.append('采样未找到可验证的整盘组合，请复核位置及线索')
            cap = 0
    result = dict(engine='math-v3.3',deductions=e.deductions,packing=e.packing,layout=e.layout,
                  mean=round(float(y.mean())),median=median,low=low,p25=safe,high=high,
                  bid_cap=cap,mode=mode,ai=None,warnings=warnings,
                  effective_samples=None if eff is None else round(eff),
                  candidates=sorted((e.targets or e.domains.get('全箱',{})).values()),
                  ranking=rank(state,e,board,y,room))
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
        result["beta"] = beta.estimate(state, result, e, board, parts)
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
