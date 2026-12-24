"""Offline only. Settlement-derived answers must never enter a live prediction."""
from collections import defaultdict
from functools import lru_cache

from .boards import CATALOG, training_board
from .metadata import GRADES, GROUPS


@lru_cache(None)
def domain(w, h, grade=None):
    return sorted({(m['q'], m['cat'], m['price']) for m in CATALOG.values()
                   if (w, h)==(m['w'],m['h']) and (not grade or m['q']==grade)})


def solutions(board, actual, limit=3000):
    """Solve unknown identities jointly using exact price support in 50-coin units.

    Return only complete enumerations. Different IDs with identical observables
    collapse. Never choose a convenient identity when several are consistent.
    """
    if type(actual)!=int or not 0 < actual < 100_000_000 or actual%50 or not isinstance(board,dict):
        return None
    clean = training_board(board, {}, actual)
    if not clean or board.get('identity_issue'):
        return None
    missing, items = [], []
    for i,m in enumerate(clean['items']):
        items.append({k:m[k] for k in ('x','y','w','h','q','cat','price') if k in m})
        if 'price' in m:
            actual -= m['price']
        else:
            missing.append((i,domain(m['w'],m['h'],m.get('q'))))
    if actual < 0 or actual%50:
        return None
    missing.sort(key=lambda t:len(t[1]))
    target=actual//50
    mask=(1 << (target+1))-1
    suffix=[1]*(len(missing)+1)
    for i in reversed(range(len(missing))):
        value=0
        for shift in {p//50 for q,c,p in missing[i][1] if p<=actual}:
            value |= suffix[i+1]<<shift
        suffix[i]=value & mask
    if not suffix[0]>>target:
        return None
    paths=[]
    def visit(i, left, assignment):
        if i==len(missing):
            paths.append(tuple(assignment))
            return len(paths)<=limit
        for triple in missing[i][1]:
            rest=left-triple[2]//50
            if rest>=0 and (suffix[i+1]>>rest)&1:
                if not visit(i+1,rest,assignment+[triple]):
                    return False
        return True
    if not visit(0,target,[]):
        # Existence was established by the exact bitset. Discard the partial
        # enumeration and use only attributes observed on the complete board.
        return items,[],[]
    return items,[j for j,_ in missing],paths


def completions(solved):
    items,slots,paths=solved
    for path in paths:
        full=items.copy()
        for j,(grade,cat,price) in zip(slots,path):
            full[j]=dict(items[j],q=grade,cat=cat,price=price)
        yield full


def means(total,n):
    if not n:
        return {0}
    whole,r=divmod(100*total,n)
    rounded=whole+int(2*r>=n)
    values={rounded/100}
    if r*2==n and whole%2==0:
        values.add(whole/100)
    return values


def numeric_answers(items, actual):
    """All numeric cards. Tied random maxima give sets, never an arbitrary winner."""
    data=defaultdict(lambda:[0,0,0])
    for m in items:
        area=m['w']*m['h']
        for scope in (m['q'],m['cat'],area):
            g=data[scope]
            g[0]+=1
            g[1]+=m['price']
            g[2]+=area
    top=max((m['q'] for m in items),key=GRADES.index)
    biggest=max(m['w']*m['h'] for m in items)
    cells=sum(m['w']*m['h'] for m in items)
    answers={8001:{top},8002:means(actual,cells),8201:{len(items)},
             8106:{m['w']*m['h'] for m in items if m['q']==top},
             8401:{m['price'] for m in items if m['q']==top},
             8402:{m['price'] for m in items if m['w']*m['h']==biggest}}
    for key,(scope,kind) in GROUPS.items():
        n,value,area=data[scope]
        answers[key]=means(value,n) if kind=='avg' else {dict(count=n,total=value,area=area)[kind]}
    return answers


def recover(board,actual,limit=3000,*,evidence=None):
    """Optional equations are offline-only. Never certify an input with itself."""
    solved=solutions(board,actual,limit)
    if not solved:
        return None
    if not solved[2]:
        items=solved[0]
        areas=[i['w']*i['h'] for i in items]
        values={8002:means(actual,sum(areas)),8201:{len(items)}}
        if all('q' in i for i in items):
            top=max((i['q'] for i in items),key=GRADES.index)
            values[8001]={top}
            values[8106]={a for a,m in zip(areas,items) if m['q']==top}
            for code,(scope,metric) in GROUPS.items():
                if scope in tuple(GRADES) and metric in ('count','area'):
                    values[code]={sum((1 if metric=='count' else a) for a,m in zip(areas,items) if m['q']==scope)}
        return dict(items=items,values=values,possibilities=None)
    values=defaultdict(set)
    merged=None
    for items in completions(solved):
        answers=numeric_answers(items,actual)
        if evidence and any(v not in answers[k] for k,v in evidence.items() if k in answers):
            continue
        for key,x in answers.items():
            values[key].update(x)
        if merged is None:
            merged=[m.copy() for m in items]
        else:
            for m,other in zip(merged,items):
                for k in tuple(m):
                    if m[k]!=other[k]:
                        del m[k]
    if merged is None:
        return None
    return dict(items=merged,values=dict(values),possibilities=len(solved[2]))


def supplement(lab,board,actual,known):
    """Use independently observed numeric constraints to resolve other answers.

    For every equation used, restore its own unconditioned answer set. Do not
    present the recorded answer as a successful independent prediction.
    """
    if not lab or not lab['possibilities'] or lab['possibilities']==1:
        return lab
    facts={int(k):v for k,v in known.items() if str(k).isdigit() and int(k) in lab['values']}
    if not facts or any(v not in lab['values'][k] for k,v in facts.items()):
        return lab
    if not any(len(lab['values'][k])>1 for k in facts):
        return lab
    extra=recover(board,actual,limit=6000,evidence=facts)
    if not extra:
        return lab
    for k in facts:
        extra['values'][k]=lab['values'][k]
    return extra



@lru_cache(6)
def _receipt(encoded, actual, facts):
    import json
    board=json.loads(encoded)
    raw=recover(board,actual,limit=6000)
    return supplement(raw,board,actual,json.loads(facts))


def review_lines(end,options,known=None):
    """Post-settlement panel only. Returned strings never modify recorded snapshots."""
    import json
    from .metadata import DATA, CLUES
    from .redundancy import OUTLINES
    from .card_order import reveal
    if (not options or not end or end.get('receipt_issue') or end.get('event')!='settlement'
            or end.get('version')!=DATA['version'] or not end.get('settlement_board')):
        return []
    try:
        lab=_receipt(json.dumps(end['settlement_board'],sort_keys=True),end.get('actual'),
                     json.dumps(known if isinstance(known,dict) else {}))
    except (ValueError,TypeError,KeyError,IndexError):
        return []
    if not lab:
        return []
    items=lab['items']
    def show(x):
        return f'{x:,}' if type(x) in (int,float) else str(x)
    def describe(k):
        answers=lab['values'].get(k,set())
        if answers:
            if len(answers)==1:
                return show(next(iter(answers)))
            if len(answers)<=5:
                return '可能为 '+' / '.join(map(show,sorted(answers)))
            return f'{len(answers)} 种可能，范围 {show(min(answers))}–{show(max(answers))}'
        if k in OUTLINES or k==1001:
            group=OUTLINES.get(k)
            attr='q' if group in tuple(GRADES) else 'cat'
            if group and any(attr not in i for i in items):
                return '部分身份未确定'
            shapes=[f"{i['w']}×{i['h']}" for i in items if not group or i[attr]==group]
            return f"{len(shapes)} 件 " + '、'.join(shapes)
        if k==1002:
            return '  '.join(f"{g} {sum(i['q']==g for i in items)} 件" for g in GRADES) if all(
                'q' in i for i in items) else '部分品质未确定'
        family,_,fields=reveal(k)
        if family in (14,15,16):
            attr={14:'q',15:'w',16:'price'}[family]
            if any(attr not in i for i in items):
                return '部分身份未确定'
            score={14:lambda i:GRADES.index(i['q']),15:lambda i:i['w']*i['h'],16:lambda i:i['price']}[family]
            high=max(map(score,items))
            best=[i for i in items if score(i)==high]
            if len(best)!=1:
                return f'有 {len(best)} 件并列，无法确定抽中哪件'
            i=best[0]
            attrs={'品质':i.get('q'),'品类':i.get('cat'),'轮廓':f"{i['w']}×{i['h']}",'单价':i.get('price')}
            return '  '.join(show(v) if v is not None else '待核' for name,v in attrs.items() if name in fields)
        return '随机抽取，无法还原具体结果' if family else '无法唯一确定'
    return [(k,describe(k)) for k in options if type(k) is int and k in CLUES]
