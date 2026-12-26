"""Offline same-frame card audit. Never write receipt labels to a live game."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean

from auction import predict
from auction.metadata import LOG, DATA, GRADES, CATS
from auction.review_labels import recover
from auction.redundancy import OUTLINES
from auction.card_order import reveal


def dataset(folder, name):
    for line in (folder/(name+'.jsonl')).read_bytes().splitlines():
        row=json.loads(line)
        if row['version']==DATA['version'] and row['room']==50000 and row['agent']=='叶瞬光':
            yield row


def inject(state,key,answer):
    """Add exactly the fields the hypothetical card would display."""
    st=deepcopy(state)
    st.update(options=[],costs={})
    if 8000<=key<9000:
        if str(key) in st.get('known',{}):
            raise ValueError('已有相同数字线索')
        st.setdefault('known',{})[str(key)]=answer
        return st
    items=st.setdefault('items',[])
    partial=st.setdefault('partial',[])
    for piece in answer:
        point=(piece['x'],piece['y'])
        location=lambda m:(m.get('x'),m.get('y'))
        old=next((m for m in items if location(m)==point),None)
        dashed=next((m for m in partial if location(m)==point),None)
        if old is None and 'w' in piece:
            old={}
            items.append(old)
        if old is not None and dashed is not None:
            partial.remove(dashed)
        if old is None:
            if dashed is None:
                dashed={}
                partial.append(dashed)
            old=dashed
        for update in (dashed or {},piece):
            for k,v in update.items():
                if k in old and old[k]!=v:
                    raise ValueError('与已有读数冲突')
                old[k]=v
        if key in (15001,15003,15004,15006,15007,16001,16002,16004,16006,16007):
            st.setdefault('extremes',[]).append(dict(kind='area' if key<16000 else 'price',
                                                    clue=key,**{k:piece[k] for k in ('x','y','w','h')}))
    if key in OUTLINES:
        group=OUTLINES[key]
        field='complete_grades' if group in GRADES else 'complete_cats'
        if group not in st.setdefault(field,[]):
            st[field].append(group)
    if key==1001:
        st.setdefault('known',{}).update({'8201':len(answer),'cells':sum(i['w']*i['h'] for i in answer)})
    return st


def displays(labels,key,draws,seed):
    """Only deterministic displays are called exact. Random alternatives are simulations."""
    if key in labels['values']:
        v=labels['values'][key]
        if len(v)==1:
            return 'exact',list(v)
        return 'ambiguous',[]
    if 8000<=key<9000:
        return 'ambiguous',[]
    items=labels['items']
    shape={'w','h'}
    if key in OUTLINES or key in (1001,1002):
        fields=shape if key!=1002 else {'q'}
        if key in OUTLINES:
            group=OUTLINES[key]
            attr='q' if group in GRADES else 'cat'
            if any(attr not in m for m in items):
                return 'ambiguous',[]
            items=[m for m in items if m[attr]==group]
            fields=fields|{attr}
        if any(not fields<=m.keys() for m in items):
            return 'ambiguous',[]
        return 'exact',[[{k:m[k] for k in fields|{'x','y'}} for m in items]]
    family,count,what=reveal(key)
    fields=set()
    for f,keys in [('品质',{'q'}),('品类',{'cat'}),('单价',{'price'}),('轮廓',shape)]:
        if f in what:
            fields.update(keys)
    if family=='category':
        fields={'q','cat'} if key!=5004 else {'q','cat','w','h','price'}
    if not fields or not family:
        return 'unknown',[]
    if family in (14,15,16):
        if any((family==14 and 'q' not in m) or (family==16 and 'price' not in m) for m in items):
            return 'ambiguous',[]
        score={14:lambda m:GRADES.index(m['q']),15:lambda m:m['w']*m['h'],16:lambda m:m['price']}[family]
        best=max(map(score,items))
        items=[m for m in items if score(m)==best]
    if any(not fields<=m.keys() for m in items):
        return 'ambiguous',[]
    show=lambda m:{k:m[k] for k in fields|{'x','y'}}
    if family in (14,15,16) and len(items)==1:
        return 'exact',[[show(items[0])]]
    from random import Random
    rng=Random(seed)
    out=[]
    for _ in range(draws):
        if family=='category':
            cats=rng.sample(CATS,count)
            selected=[m for m in items if m['cat'] in cats]
        else:
            selected=rng.sample(items,min(count,len(items)))
        out.append([show(m) for m in selected])
    return 'simulated',out


def case(task):
    i,st,actual,answers,seed,samples=task
    def forecast(state):
        return predict(state,seed=seed,samples=samples)
    try:
        before=forecast(st)
    except ValueError:
        return i,{}
    result={}
    for card in before['ranking']:
        k=card['id']
        row=dict(gain=card['gain'],score=card['score'],cost=card['cost'],redundant=card['redundant'],
                 ev=card.get('decision_net'),before=before['median'],warn=bool(before['warnings']))
        result[k]=row
        errors=[]
        alternate=[]
        for ans in answers.get(k,[]):
            try:
                after=forecast(inject(st,k,ans))
            except ValueError:
                row['failed']=True
                break
            errors.append(abs(actual-after['median']))
            alternate.append(abs(actual-after.get('refined',{}).get('median',after['median'])))
            if after['warnings']:
                row['after_warn']=True
        else:
            if errors:
                row['delta']=round(abs(actual-before['median'])-mean(errors))
                before_alt=before.get('refined',{}).get('median',before['median'])
                row['alt_delta']=round(abs(actual-before_alt)-mean(alternate))
    return i,result


def prepare(folder,draws,seed_for_draws=0):
    games={r['match_id']:r for r in dataset(folder,'boards')}
    labels={}
    inventory=[]
    from auction.review_labels import supplement
    observations={r['match_id']:r['observation']['state'].get('known',{})
                  for r in dataset(folder,'samples') if r['round']==5}
    for mid,r in games.items():
        b=r['label']
        lab=recover(b['settlement_board'],b['box_value'],limit=6000)
        if lab:
            extra=supplement(lab,b['settlement_board'],b['box_value'],observations.get(mid,{}))
            labels[mid]=lab,extra
            inventory.append(dict(game=r['settled_at'][:16],possibilities=lab['possibilities'],
                                  augmented=[k for k,v in extra['values'].items() if v!=lab['values'][k]],
                                  answers={k:sorted(v) for k,v in extra['values'].items()}))
    checks=Counter()
    seen=set()
    menus=[]
    decisions=list(dataset(folder,'decisions'))
    confirmed=defaultdict(set)
    for d in decisions:
        confirmed[d['match_id'],d['round'],d['observation']['stage']].update(d['label']['confirmed_clues'] or ())
    checked=set()
    for d in sorted(decisions,key=lambda r:(r['settled_at'],r['observation']['seq'])):
        mid=d['match_id']
        if mid not in labels or d['label']['box_value']!=games[mid]['label']['box_value']:
            continue
        lab,extra=labels[mid]
        obs=d['observation']
        for raw,v in d['label']['new_facts'].items():
            if not raw.isdigit() or int(raw) not in lab['values'] or int(raw) not in (d['label']['confirmed_clues'] or []):
                continue
            check_key=mid,d['round'],obs['stage'],raw,v
            if check_key in checked:
                continue
            checked.add(check_key)
            possible=lab['values'][int(raw)]
            checks['known']+=1
            checks['unique']+=int(len(possible)==1)
            checks['conflicts']+=int(v not in possible)
        token=(mid,d['round'],obs['stage'])
        if token in seen:
            continue
        seen.add(token)
        st=obs['state']
        menu=dict(game=d['settled_at'][:16],round=d['round'],stage=obs['stage'],
                  actual=d['label']['box_value'],cards={})
        options={}
        for k in st['options']:
            trial_seed=seed_for_draws+len(menus)*100000+k
            kind,vals=displays(lab,k,draws,trial_seed)
            augmented=False
            if kind=='ambiguous' and extra is not lab:
                kind,vals=displays(extra,k,draws,trial_seed)
                augmented=kind!='ambiguous'
            options[k]=vals
            menu['cards'][k]=dict(kind=kind,augmented=augmented,confirmed=k in confirmed[token],
                                  answer=vals[0] if kind=='exact' else None)
        menus.append((menu,st,options))
    return dict(boards=len(games),usable=len(labels),checks=dict(checks),inventory=inventory),menus


def summary(menus):
    groups=defaultdict(list)
    for menu in menus:
        for key,r in menu['cards'].items():
            if 'delta' in r and not r['redundant']:
                groups[str(key)].append(r)
    return {k:dict(n=len(rows),forecast=round(mean(r['gain'] for r in rows)),
                   realized=round(mean(r['delta'] for r in rows)),
                   positive=sum(r['delta']>0 for r in rows),
                   no_confirmation=sum(not r['confirmed'] for r in rows))
            for k,rows in groups.items()}


def main():
    p=argparse.ArgumentParser(description='从本机结算盘反推可核实答案，逐张重估同一拍前画面')
    p.add_argument('--folder',type=Path,default=LOG.parent/'dataset')
    p.add_argument('--output',type=Path,default=LOG.parent/'clue-replay.json')
    p.add_argument('--samples',type=int,default=4096)
    p.add_argument('--seed',type=int,default=341)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--draws',type=int,default=0,help='每张可模拟随机卡的重复次数，默认不猜测随机结果')
    args=p.parse_args()
    data,menus=prepare(args.folder,args.draws,args.seed)
    print('boards',data['usable'],'menus',len(menus),data['checks'],flush=True)
    tasks=[(i,s,m['actual'],v,args.seed,args.samples) for i,(m,s,v) in enumerate(menus)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i,result in ex.map(case,tasks):
            for key,stats in result.items():
                menus[i][0]['cards'][key].update(stats)
            if i%50==0:
                print(i,flush=True)
    data['menus']=[m for m,s,v in menus]
    data.update(seed=args.seed,draws=args.draws,samples=args.samples,summary=summary(data['menus']))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    print('wrote',args.output)


if __name__=='__main__':
    main()
