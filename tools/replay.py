"""Replay real pre-auction frames, never importing the upstream applications."""
import argparse
import json
import re
from collections import Counter
from time import perf_counter

import numpy as np
from auction import predict, DATA
from auction.catalog import ROOT, REF, CLUES, CATS, GRADES, prior
from auction.neural import train, estimate


def normalize(text):
    return text.replace('，', '').replace(',', '').replace('日用服饰','服饰日用').strip('。. ')


def known_facts(lines):
    known = {}
    for text in lines:
        line = normalize(text.split('：')[-1])
        for key, card in CLUES.items():
            if not 8001 <= key <= 8519:
                continue
            pattern = normalize(card['text']).replace('{0}',r'([CBASZ]|\d+(?:\.\d{1,2})?)')
            match = re.fullmatch(pattern,line)
            if match:
                v = match.group(1)
                known[str(key)] = v if key==8001 else float(v)
                break
    return known


def parse_frame(frame):
    s = frame['state']
    lines = s['text_clues']
    known = known_facts(lines)
    items = []
    occupied = set()
    for m in s['board']['items']:
        if m.get('dashed'):
            continue
        rect = {(i,j) for i in range(m['r'],m['r']+m['h']) for j in range(m['c'],m['c']+m['w'])}
        if not rect or any(not (0<=i<10 and 0<=j<12) for i,j in rect) or occupied & rect:
            continue
        item = {'w':m['w'],'h':m['h']}
        if m['rarity'] in list(GRADES):
            item['q'] = m['rarity']
        if m.get('category') in CATS:
            item['cat'] = m['category']
        if m.get('full_info') and m.get('exact_value'):
            item['price'] = m['exact_value']
        if not any(all(it[k]==v for k,v in item.items()) for it in DATA['items']):
            continue
        item.update(x=m['c']+1,y=m['r']+1)
        items.append(item)
        occupied.update(rect)
    if occupied:
        known['min_cells'] = max(r*12+c+1 for r,c in occupied)
    complete = [c for c in CATS if any(f'已揭示{c}品类下全部藏品的品质和轮廓' in line for line in lines)
                and any(it.get('cat')==c for it in items)]
    partial = [dict(x=m['c']+1,y=m['r']+1,q=m.get('rarity'),cat=m.get('category'))
               for m in s['board']['items'] if m.get('dashed')]
    return dict(agent='叶瞬光',room=100000,round=5,known=known,items=items,partial=partial,
                complete_cats=complete,spent=s.get('spent') or 0)


def first_final():
    logs = REF/'zzz-auction/backtest_data'
    for f in sorted(logs.rglob('*_log.json')):
        g = json.loads(f.read_bytes())
        frame = next((x for x in g['valuation_trace'] if x['state']['stage']=='final_bid'),None)
        if not frame:
            continue
        s = frame['state']
        # Resolve venue metadata from the final auction step. In eight
        # games the first frame missed it. Later bids never enter features.
        steps = {x['state'].get('bid_step') for x in g['valuation_trace']
                 if x['state']['stage']=='final_bid'} - {None}
        if steps!={500000} or s['agent_mode']!='ye_shunguang':
            continue
        yield (g['match_id'],parse_frame(frame),g['settle']['box_value'],
               frame['observed_at'],frame['prediction']['ev_total'],(s['est_low']+s['est_high'])/2)


def evaluate(state):
    # OCR fallback is determined solely by feasibility, before seeing the label.
    for mode in ('full','no_complete','board','prior'):
        try:
            return state,predict(state,use_ai=False),mode
        except ValueError:
            if mode=='full':
                state = dict(state,complete_cats=[])
            elif mode=='no_complete':
                state = dict(state,known={k:v for k,v in state['known'].items() if k=='min_cells'})
            elif mode=='board':
                state = dict(state,known={},items=[])
            else:
                raise


def summary(rows):
    y = np.array([r['actual'] for r in rows])
    out = {'matches':len(rows), 'fallback':dict(Counter(r['mode'] for r in rows)),
           'warnings':sum(bool(r['warnings']) for r in rows),
           'interval_hits':sum(r['low']<=r['actual']<=r['high'] for r in rows)}
    if 'predict_ms' in rows[0]:
        out['predict_ms'] = dict(zip(('p50','p95','max'),map(float,np.round(
            np.percentile([r['predict_ms'] for r in rows],[50,95,100]),1))))
        layouts = [r['packing'] for r in rows if r.get('packing')]
        out['layouts'] = dict(witness=sum(r['layout'] for r in rows),
                              reweighted=sum(p.get('blend',0)>0 for p in layouts),
                              no_verified_sample=sum(p.get('feasible')==0 for p in layouts))
    for key in ['prior','game_midpoint','upstream','v1','v2','v2_median','mean','median','hybrid']:
        if not all(key in r for r in rows):
            continue
        err = np.abs(y-[r[key] for r in rows])
        out[key] = {'mae':round(float(err.mean())), 'medae':round(float(np.median(err))),
                    'within10':int((err<=y*.1).sum())}
    for left,right in [('upstream','mean'), ('mean','hybrid'),('v1','mean'),
                       ('v2','mean'),('v2_median','median')]:
        if left in out and right in out:
            diff = np.array([abs(r[left]-r['actual'])-abs(r[right]-r['actual']) for r in rows])
            boot = np.random.default_rng(55).choice(diff,(5000,len(diff))).mean(1)
            out[f'{left}_minus_{right}_ci95'] = [round(v) for v in np.quantile(boot,[.025,.975])]
    return out


def run(external=False,network=False):
    target = ROOT/'reports'
    target.mkdir(exist_ok=True)
    model = target/'replay-model.json'
    name = 'external' if external else 'replay'
    old = target/'v1'/f'{name}.json'
    baseline = {r['match_id']:r for r in json.loads(old.read_bytes())['rows']} if old.exists() else {}
    old2 = target/'v2'/f'{name}.json'
    v2 = {r['match_id']:r for r in json.loads(old2.read_bytes())['rows']} if old2.exists() else {}
    events, rows = [], []
    if external:
        from tools.external import games
        if network and not model.exists():
            raise ValueError('先运行 python -m tools.replay 生成回放模型')
        stream = ((mid,state,actual,None,None,None) for mid,state,actual in games())
    else:
        stream = first_final()
    for mid,state,actual,ts,prev,reference in stream:
        start = perf_counter()
        state,res,mode = evaluate(state)
        elapsed = (perf_counter()-start)*1000
        row = {k:res[k] for k in ['mean','median','low','high','warnings','effective_samples']}
        row.update(predict_ms=round(elapsed,2),engine=res['engine'],layout=bool(res['layout']),
                   packing=res['packing'])
        row.update(match_id=mid,actual=actual,mode=mode,prior=prior(state['room'])[2])
        if mid in baseline:
            row['v1'] = baseline[mid]['mean']
        if mid in v2:
            if v2[mid]['actual']!=actual:
                raise ValueError(f'对照局 {mid} 的结算标签变化，请先核实')
            row.update(v2=v2[mid]['mean'],v2_median=v2[mid]['median'])
        if external and network:
            # Explicitly measure transfer outside the training round, even
            # though the desktop panel suppresses out-of-stage predictions.
            row['hybrid'] = estimate(state,res,model,cross_stage=True) or res['mean']
        elif not external:
            row.update(upstream=prev,game_midpoint=reference)
            base = dict(match_id=mid,ts=ts,state=state,result=res,source='replay')
            # Pair by append order; a settlement row carries no features.
            events.extend([base,dict(match_id=mid,ts=ts,actual=actual,source='replay')])
        rows.append(row)
    if not rows:
        raise ValueError('没有可用回放')
    report = summary(rows)
    if not external and network:
        report['neural'] = train(events,model)
        report['neural']['path'] = model.name
        report['test'] = summary(rows[-report['neural']['test_matches']:])
    print(json.dumps(report,ensure_ascii=False,indent=2))
    (target/f'{name}.json').write_text(json.dumps(dict(summary=report,rows=rows),ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--external',action='store_true')
    parser.add_argument('--network',action='store_true',help='额外训练或验证实验网络，默认只测数学模型')
    args = parser.parse_args()
    run(args.external,args.network)
