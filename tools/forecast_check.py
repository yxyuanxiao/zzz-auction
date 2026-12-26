"""Recompute terminal estimates from pre-bid state, joined to labels only for evaluation."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import argparse
import json
from time import perf_counter

from auction import predict
from auction.metadata import LOG, DATA


def replay(task):
    state,seed=task
    t=perf_counter()
    result=predict(state,seed=seed)
    dt=perf_counter()-t
    more=result.get('refined',{})
    return dict(base=result['median'],price=more.get('price_only',result['median']),
                combined=more.get('median',result['median']),ordered='ordered' in more,
                joint='joint_support' in more,active='median' in more,
                ms=round(dt*1000),warning=bool(result['warnings']))


def metrics(rows):
    import numpy as np
    out={}
    for key in ('base','price','combined'):
        errors=np.array([[v[key]-r['actual'] for v in r['runs']] for r in rows])
        if key=='base':
            before=abs(errors)
        gain=(before-abs(errors)).mean(1)
        bounds=np.random.default_rng(55).choice(gain,(10000,len(gain))).mean(1)
        out[key]=dict(mae=round(float(abs(errors).mean())),bias=round(float(errors.mean())),
                      gain=round(float(gain.mean())),ci95=list(map(round,np.quantile(bounds,[.025,.975]))),
                      by_seed=list(map(round,(before-abs(errors)).mean(0))),
                      hits=round(float((abs(errors)<=.2*np.array([r['actual'] for r in rows])[:,None]).mean()),4))
    out['n']=len(rows)
    out['first_seed']={k:sum(r['runs'][0][k] for r in rows) for k in ('ordered','joint','active','warning')}
    return out


def main():
    p=argparse.ArgumentParser(description='只读回放新贵场叶瞬光终拍，整局配对比较')
    p.add_argument('--seeds',type=int,nargs='+',default=[341,541,741])
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--output',type=str,default=str(LOG.parent/'forecast-check.json'))
    args=p.parse_args()
    rows={}
    for r in map(json.loads,(LOG.parent/'dataset'/'samples.jsonl').read_bytes().splitlines()):
        if (r['version']==DATA['version'] and r['agent']=='叶瞬光' and r['room']==50000 and
                r['round']==5 and r['observation']['stage']=='最终拍卖'):
            if r['match_id'] in rows:
                raise ValueError('终拍重复')
            rows[r['match_id']]=r
    finals=sorted(rows.values(),key=lambda x:datetime.fromisoformat(x['settled_at']))
    values=[dict(game=r['settled_at'][:16],actual=r['label']['box_value'],runs=[]) for r in finals]
    if not values:
        p.error('没有可用终拍记录')
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for seed in args.seeds:
            tasks=[(r['observation']['state'],seed) for r in finals]
            for r,run in zip(values,ex.map(replay,tasks)):
                r['runs'].append(run)
            print(seed,metrics(values),flush=True)
    summary={k:metrics(v) for k,v in [('all',values),('recent',values[-5:]),
             ('after_1215',[r for r in values if r['game']>='2026-12-15'])] if v}
    with open(args.output,'w',encoding='utf8') as f:
        json.dump(dict(seeds=args.seeds,summary=summary,rows=values),f,ensure_ascii=False,indent=2)


if __name__=='__main__':
    main()
