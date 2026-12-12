"""Local auction companion. All amounts are in auction coins."""
from datetime import datetime
import json
import os

from .metadata import AGENTS, DATA, LOG, ROOMS

# Tiny matrix operations here do not need a BLAS workspace per logical CPU.
# Set this before either NumPy or SciPy starts, only in this process.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')


def predict(state, *, use_ai=False, seed=341, samples=4096):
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
    prepare(e)
    e.deductions.extend(describe(e,whole=True))
    warnings = []
    exact = e.floor==e.ceiling or len(e.targets)==1
    if exact:
        value = next(iter(e.targets.values()),e.floor)
        board, y, eff = None,np.array([value]),None
        mode = '算术锁价'
    else:
        board,y,eff = sample(e,room,np.random.default_rng(seed),samples)
        if eff<40:
            # Retry with additional independent particles before abstaining.
            board,y,eff = sample(e,room,np.random.default_rng(seed+1),samples*3)
        mode = '均价反推' if e.targets or '全箱' in e.domains else '约束采样'
        if eff<40 or np.ptp(y)==0:
            warnings.append('有效样本不足，请核对线索，区间可能偏窄')
    low, safe, median, high = map(round,np.quantile(y,[.10,.25,.50,.90]))
    start, step = ROOMS[room]
    cap = safe-room-spent
    cap = 0 if cap<start or warnings else start+((cap-start)//step)*step
    if e.packing and 'feasible' in e.packing:
        stats = e.packing
        e.deductions.append(f"整盘形状组合，已摆出 {stats['feasible']} 组，排除 {stats['rejected']} 组，"
                            f"待定 {stats['unknown']} 组")
        if not stats['feasible']:
            warnings.append('采样未找到可验证的整盘组合，请复核位置及线索')
            cap = 0
    result = dict(engine='math-v3.1',deductions=e.deductions,packing=e.packing,layout=e.layout,
                  mean=round(float(y.mean())),median=median,low=low,high=high,
                  bid_cap=cap,mode=mode,ai=None,warnings=warnings,
                  effective_samples=None if eff is None else round(eff),
                  candidates=sorted((e.targets or e.domains.get('全箱',{})).values()),
                  ranking=rank(state,e,board,y,room))
    if use_ai and not exact:
        from .neural import estimate
        result['ai'] = estimate(state,result)
    return result


def record(match_id, state, result, actual=None, bid=None, **extra):
    return _record(LOG, match_id, state, result, actual, bid, **extra)


def _record(path, match_id, state, result, actual=None, bid=None, **extra):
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
