"""Validate input against the item catalogue, using an LP relaxation for joint bounds."""
import math
import numpy as np
from scipy.optimize import linprog
from .catalog import A,Q,V,MASK,ITEMS,GROUPS,CATS,GRADES,normalize_cat
from .geometry import Grid
from . import red, domains, extremes, price_support
from .averages import describe, price_step, rounded_total as lattice


def number(v, integral=True):
    try:
        x = float(v)
    except (ValueError, TypeError):
        raise ValueError('请输入游戏显示的数值')
    if not math.isfinite(x) or x < 0 or x > 1e9 or (integral and x%1):
        raise ValueError(f'数值或单位错误：{v}')
    return int(x) if integral else x


def reconcile(scope, facts, high):
    """Intersect totals from rounded unit and cell prices within one scope."""
    possible = None
    domains_by_unit = {}
    for key,denom in [('avg','count'),('per_cell','area')]:
        if key not in facts:
            continue
        mean = facts[key]
        if mean==0:
            if any(facts.values()):
                raise ValueError(f'{scope} 均价为零，与其他条件冲突')
            facts.update(count=0,area=0,total=0)
            continue
        candidates = {n:lattice(mean,n,price_step(scope)) for n in range(1,high+1)
                      if n==facts.get(denom,n)}
        candidates = {n:v for n,v in candidates.items() if v and v==facts.get('total',v)}
        domains_by_unit[denom] = candidates
        values = set(candidates.values())
        possible = values if possible is None else possible & values
    if possible is None:
        return
    if not possible:
        raise ValueError(f'{scope} 均价与件数、格数或总价不相容，请核对单位及小数')
    for denom,candidates in domains_by_unit.items():
        compatible = [n for n,v in candidates.items() if v in possible]
        if len(compatible)==1:
            facts[denom] = compatible[0]
    if len(possible)==1 and 'total' not in facts:
        facts['total'] = possible.pop()


def check_small_group(scope, facts, pool, mandatory):
    """Exact catalogue support for a small known group, independent of LP."""
    count = facts.get('count')
    if not count or count>4 or not ('total' in facts or 'area' in facts):
        return
    sets = mandatory + [pool]*(count-len(mandatory))
    if len(sets)!=count:
        raise ValueError(f'{scope} 件数小于已见数量')
    def choices(mask):
        return {(int(v) if 'total' in facts else 0, int(a) if 'area' in facts else 0)
                for v,a in zip(V[mask],A[mask])}
    def combine(parts):
        sums = {(0,0)}
        for mask in parts:
            opts = choices(mask)
            sums = {(v+price,n+area) for v,n in sums for price,area in opts}
        return sums
    mid = count//2
    left, right = combine(sets[:mid]), combine(sets[mid:])
    goal = facts.get('total',0),facts.get('area',0)
    if not any((goal[0]-v,goal[1]-n) in right for v,n in left):
        raise ValueError(f'{scope} 件数与总价或格数无法由图鉴组合得到')


class Evidence:
    def __init__(self, state, *, refine=True):
        self.state = state
        self.refine = refine  # The offline audit also needs the pre-pruning masks.
        self.layout = self.packing = self.prefixes = None
        self.groups = {}
        self.deductions = []
        self.known = {}
        self.complete = set(map(normalize_cat, state.get('complete_cats', [])))
        self.full_grades = set(state.get('complete_grades',[]))
        if not self.full_grades.issubset(GRADES):
            raise ValueError('完整品质名称有误')
        if not self.complete.issubset(CATS):
            raise ValueError('完整品类名称有误')
        for cat,raw_count in state.get('category_counts',{}).items():
            cat = normalize_cat(cat)
            if cat not in CATS:
                raise ValueError('品类件数名称有误')
            count = number(raw_count)
            if count>120 or self.groups.setdefault(cat,{}).get('count',count)!=count:
                raise ValueError(f'{cat} 件数有误')
            self.groups[cat]['count'] = count
        for k,v in state.get('known',{}).items():
            k = int(k) if str(k).isdigit() else k
            if k == 8001:
                if v not in list(GRADES):
                    raise ValueError('最高品质应为 C、B、A、S 或 Z')
            elif k in GROUPS:
                scope, kind = GROUPS[k]
                v = number(v, kind!='avg')
                self.groups.setdefault(scope,{})[kind] = v
            elif k in [8002,8106,8201,8401,8402,'cells','min_cells']:
                v = number(v, k!=8002)
            else:
                raise ValueError(f'未知线索：{k}')
            self.known[k] = v
        for raw,entries in state.get('group_facts',{}).items():
            scope = normalize_cat(raw)
            if scope not in (*GRADES,*CATS,'全箱') or not isinstance(entries,dict):
                raise ValueError('补充分组有误')
            facts = self.groups.setdefault(scope,{})
            for key,value in entries.items():
                if key not in ('avg','per_cell','area','count','total'):
                    raise ValueError(f'{scope} 未知的补充条件 {key}')
                value = number(value,key not in ('avg','per_cell'))
                if value!=facts.get(key,value):
                    raise ValueError(f'{scope} 补充条件与已知线索冲突')
                facts[key] = value
        if 8002 in self.known:
            self.groups.setdefault('全箱',{})
        if '全箱' in self.groups:
            whole = self.groups['全箱']
            for kind,key in [('count',8201),('area','cells'),('per_cell',8002)]:
                if key in self.known and self.known[key]!=whole.get(kind,self.known[key]):
                    raise ValueError('全箱补充条件与已知线索冲突')
                if key in self.known:
                    whole[kind] = self.known[key]
                elif kind in whole:
                    self.known[key] = whole[kind]
        self.lo = max(1, self.known.get('min_cells', 1))
        self.hi = 120
        if 'cells' in self.known:
            self.hi = self.known['cells']
            if self.lo > self.hi or self.hi > 120:
                raise ValueError('确认格数超出可能范围')
            self.lo = self.hi
        self.pools = []
        for raw in state.get('items', []):
            m = {k:v for k,v in raw.items() if k in ('q','cat','w','h','price','id') and v}
            if 'cat' in m:
                m['cat'] = normalize_cat(m['cat'])
            ok = [all(it[k] == v for k,v in m.items()) for it in ITEMS]
            if not m or not any(ok):
                raise ValueError(f'图鉴没有匹配藏品：{m}')
            self.pools.append(np.array(ok+[False]))
        if len(self.pools)>120:
            raise ValueError('藏品数量超过盘面容量')
        self.grid = Grid(state,self.pools,self.deductions)
        self.max_area_at, self.max_price_at = extremes.locations(self)
        self.lo = max(self.lo,self.grid.end,sum(int(A[p].min()) for p in self.pools))
        if self.lo > self.hi:
            raise ValueError('已见物品超过可用格数')
        if 8002 in self.known:
            # Keep the existing room range; an explicit size or a farther
            # visible cell takes precedence over the usual endpoints.
            self.lo = max(self.lo,min(90,self.hi))
            self.hi = max(self.lo,min(118,self.hi))
        self.domains = {}
        self.cell_domains = {}
        self.floor, self.ceiling = self.bounds()
        self.targets = {}
        for mapping,kind,key in ((self.domains,'count',8201),(self.cell_domains,'area','cells')):
            if '全箱' in mapping:
                support = {n:v for n,v in mapping['全箱'].items() if self.floor<=v<=self.ceiling}
                if not support:
                    raise ValueError('全箱均价与已知件数、占格或总价不相容，请检查小数')
                mapping['全箱'] = support
                if len(support)==1:
                    n,total = next(iter(support.items()))
                    self.groups['全箱'].update({kind:n,'total':total})
                    self.known[key] = n
                    self.floor = self.ceiling = total
                    if kind=='area':
                        self.lo = self.hi = n
        if 8002 in self.known:
            self.targets = self.cell_domains['全箱'].copy()
        if self.refine:
            price_support.reserve(self)
            from .joint import propagate
            propagate(self)
        self.price_plans = list(price_support.plans(self)) if self.refine else []
        self.grid.finish(self)
        self.deductions.extend(describe(self))

    def bounds(self):
        # Variables for undisclosed items plus disjoint assignments for each
        # revealed object. Fractional assignments only relax the price bounds.
        parts = [np.arange(len(ITEMS))] + [np.flatnonzero(p) for p in self.pools]
        idx = np.concatenate(parts)
        rows, rhs = [], []
        def between(row, lo, hi):
            rows.extend([-row, row])
            rhs.extend([-lo, hi])
        between(A[idx], self.lo, self.hi)
        n = len(ITEMS)
        for part in parts[1:]:
            row = np.zeros(len(idx))
            row[n:n+len(part)] = 1
            between(row,1,1)
            n += len(part)
        k = self.known
        allowed = A>0
        # A random top-tier witness does not identify the most expensive
        # item. Intersect grades, not identities: different clues can pick
        # different members of a tie.
        if 8401 in k or 8106 in k:
            top = set(GRADES)
            if 8001 in k:
                top &= {k[8001]}
            for j,q in enumerate(GRADES):
                facts = self.groups.get(q,{})
                if any(facts.get(kind)==0 for kind in ('count','area','total','avg')):
                    top.discard(q)
                if any(facts.get(kind,0)>0 for kind in ('count','area','total','avg')):
                    top -= set(GRADES[:j])
            for pool in self.pools:
                top -= set(GRADES[:int(Q[pool].min())])
            for key,attr in [(8401,V),(8106,A)]:
                if key in k:
                    top &= {GRADES[j] for j in Q[(attr==k[key]) & (A>0)]}
            if not top:
                raise ValueError('最高品质单件线索与品质、件数或图鉴冲突')
            if len(top)==1:
                q = next(iter(top))
                if 8001 not in k:
                    self.deductions.append(f'按最高品质单件线索反推，最高品质为 {q}')
                    k[8001] = q
                facts = self.groups.get(q,{})
                if facts.get('count')==1:
                    for key,kind in [(8401,'total'),(8106,'area')]:
                        if key not in k:
                            continue
                        if kind in facts and facts[kind]!=k[key]:
                            raise ValueError(f'仅有一件 {q} 级藏品，单件线索与合计冲突')
                        facts[kind] = k[key]
                        unit = '总价' if key==8401 else '占格'
                        self.deductions.append(f'最高品质仅一件，{q} 级{unit}为 {k[key]:,}')
        if 8001 in k:
            g = GRADES.index(k[8001])
            allowed &= Q<=g
            between((Q[idx]==g).astype(int), 1, 120)
        if 8201 in k:
            between(np.ones(len(idx)),k[8201],k[8201])
        for key in [8106,8401,8402]:
            if key not in k:
                continue
            ok = (A if key==8106 else V)==k[key]
            ok &= allowed
            if not ok.any():
                raise ValueError(f'{key} 对应的单件数据与图鉴不符')
            if key in (8106,8401):
                allowed &= Q<=Q[ok].max()
                if 8001 in k:
                    ok &= Q==GRADES.index(k[8001])
            else:
                # Even a locked box total needs a price witness at the
                # largest area. A cheaper/larger observed item can rule out
                # the only occurrence of a price on a small rectangle.
                largest_min = max((int(A[p & allowed].min()) for p in self.pools
                                   if (p & allowed).any()), default=1)
                if k.get(8201):
                    largest_min = max(largest_min, (self.lo + k[8201] - 1) // k[8201])
                ok &= A >= largest_min
                if not ok.any():
                    raise ValueError('最大占格单价与已见轮廓或全箱占格冲突')
                allowed &= A<=A[ok].max()
            between(ok[idx].astype(int),1,120)
        for cat in sorted(self.complete | self.full_grades):
            count = sum(bool(np.all(MASK[cat][p])) for p in self.pools)
            facts = self.groups.setdefault(cat,{})
            if facts.get('count',count)!=count:
                raise ValueError(f'{cat} 完整录入件数与数值线索冲突')
            facts['count'] = count
            if cat in self.full_grades or 'per_cell' in facts:
                group = [p for p in self.pools if np.all(MASK[cat][p])]
                if all(np.ptp(A[p])==0 for p in group):
                    area = sum(int(A[p][0]) for p in group)
                    if facts.get('area',area)!=area:
                        raise ValueError(f'{cat} 完整录入占格与数值线索冲突')
                    facts['area'] = area
                    self.deductions.append(f'{cat} 全部 {count} 件合计占 {area} 格')
            self.deductions.append(f'{cat} 已完整录入，暗区不再生成该类')
        for scope,facts in self.groups.items():
            if 'per_cell' in facts or 'avg' in facts:
                if 'per_cell' in facts and 'count' in facts and 'area' not in facts:
                    fixed = [p for p in self.pools if np.all(MASK[scope][p])]
                    if len(fixed)==facts['count'] and all(np.ptp(A[p])==0 for p in fixed):
                        facts['area'] = sum(int(A[p][0]) for p in fixed)
                reconcile(scope,facts,self.hi)
            if any(facts.get(key)==0 for key in ('count','total','area','avg')):
                allowed &= ~MASK[scope]
        self.allowed = allowed
        self.hidden = self.grid.hidden & allowed
        for cat in sorted(self.complete | self.full_grades):
            self.hidden &= ~MASK[cat]
            for i,pool in enumerate(self.pools):
                if (pool & ~MASK[cat]).any():
                    self.pools[i] = pool & ~MASK[cat]
        extremes.apply(self)
        self.red = red.prepare(self)
        self.counts = domains.tighten(self)
        whole = self.groups.get('全箱',{})
        if 'count' in whole:
            k[8201] = whole['count']
        if 'area' in whole:
            self.lo = self.hi = k['cells'] = whole['area']
        if self.red is not None:
            self.red.counts = self.counts['Z']
        self.grid.constrain(self,parts,idx,rows,rhs)
        for scope, facts in self.groups.items():
            mask = MASK[scope]
            if facts.get('per_cell'):
                reconcile(scope,facts,self.hi)
                mean = facts['per_cell']
                possible = domains.possible_areas(self.areas_by_count[scope])
                support = {n:lattice(mean,n,price_step(scope)) for n in possible if n==facts.get('area',n)}
                support = {n:v for n,v in support.items() if v and v==facts.get('total',v)}
                if not support:
                    raise ValueError(f'{scope} 每格均价与占格或总价不相容')
                self.cell_domains[scope] = support
                group_area = A[idx]*mask[idx]
                between(group_area,min(support),max(support))
                group_price = V[idx]*mask[idx]
                rows.extend([group_price-(mean+.005001)*group_area,
                             (mean-.005001)*group_area-group_price])
                rhs.extend([0,0])
            if scope in self.counts:
                choices = self.counts[scope]
                between(mask[idx].astype(int),min(choices),max(choices))
            if facts.get('total')==0 or facts.get('area')==0 or facts.get('avg')==0:
                if facts.get('count',0)!=0:
                    raise ValueError(f'{scope} 件数与零值冲突')
                facts['count'] = 0
            if facts.get('count')==0:
                allowed &= ~mask
            if 'avg' in facts and facts['avg']:
                dom = {n:lattice(facts['avg'],n,price_step(scope)) for n in self.counts[scope]}
                dom = {n:v for n,v in dom.items() if v and n==facts.get('count',n) and v==facts.get('total',v)}
                if not dom:
                    raise ValueError(f'{scope} 均价与件数或 {price_step(scope):,} 币步长冲突')
                self.domains[scope] = dom
                between(mask[idx].astype(int),min(dom),max(dom))
                if len(dom)==1:
                    facts.update(count=min(dom),total=dom[min(dom)])
                else:
                    between((V[idx]-facts['avg'])*mask[idx],-.61,.61)
            for kind, col in [('area', A[idx]),('total',V[idx]),('count',np.ones(len(idx)))]:
                if kind in facts:
                    val = facts[kind]
                    if kind=='total' and val%50:
                        raise ValueError('总价须为 50 的倍数')
                    between(mask[idx]*col,val,val)
        if self.refine and self.groups:
            price_support.apply(self, parts, idx, between)
            extremes.apply(self)
        for scope,facts in self.groups.items():
            pool = MASK[scope] & allowed
            mandatory = [p & pool for p in self.pools if np.all(MASK[scope][p])]
            check_small_group(scope,facts,pool,mandatory)
        self.allowed = allowed
        if not self.pools and not self.known and not self.groups:
            return 0, int(V.max()*120)
        # Full categories cannot generate additional (unseen) objects.
        keep = allowed[idx].copy()
        keep[:len(ITEMS)] &= self.hidden[:-1]
        cursor = len(ITEMS)
        for part,mask in zip(parts[1:],self.pools):
            keep[cursor:cursor+len(part)] &= mask[part]
            cursor += len(part)
        if not keep.any():
            raise ValueError('所有藏品都已被排除')
        mat = np.array(rows)[:,keep]
        obj = V[idx][keep]/50
        bounds = []
        for sign in (1,-1):
            r = linprog(sign*obj, A_ub=mat, b_ub=rhs, method='highs')
            if not r.success:
                raise ValueError('已知线索与藏品、件数或占格冲突，请核对识别结果')
            bounds.append(int(round(sign*r.fun*50)))
        return bounds
