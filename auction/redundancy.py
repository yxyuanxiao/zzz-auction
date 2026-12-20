"""Deduplicate only from verified clues, catalogue support and complete groups.

No Monte Carlo board or packing witness is evidence here. In particular an
unlabelled outline need not belong to the group of a purchased reveal card.
"""
import numpy as np

from .catalog import (A, AGENTS, C, CATS, CLUES, GRADES, GROUPS, MASK, Q, SHAPE,
                      SIZES, V, normalize_cat)


CAT_ORDER = tuple(CATS[i] for i in (1,0,3,2,5,4))
OUTLINES = {**{3001+i:q for i,q in enumerate(GRADES)},
            **{7001+i:c for i,c in enumerate(CAT_ORDER)}}
NAMES = {'area':'总占格', 'count':'件数', 'total':'总价', 'avg':'单件均价', 'per_cell':'每格均价'}
REVEAL_FIELDS = {'品质':'quality', '品类':'category', '轮廓':'shape'}
ALL = '全箱'


def label(scope):
    if isinstance(scope,int):
        return f'{scope} 格藏品'
    return f'{scope} 级' if scope in GRADES else scope


def only(values):
    return int(values[0]) if len(values) and np.ptp(values)==0 else None


def confirmed_skill_categories(state):
    """Only a verified 1P skill can consume a draw, at most one per opening."""
    names = state.get('skill_categories')
    if state.get('agent', '叶瞬光') != '叶瞬光' or not isinstance(names, (tuple, list)):
        return set()
    cats = {cat for cat in CATS if cat in names}
    return cats if len(cats) <= min(state.get('round', 1), 3) else set()


class Redundancy:
    """A reason describes what the player can derive, not a guessed value."""
    def __init__(self,state,e):
        self.known = e.known
        self.data = {scope:{} for scope in (*GRADES,*CATS,*SIZES,ALL)}
        self.uniform = {}
        whole = self.data[ALL]
        if 8201 in e.known:
            whole['count'] = '全箱件数已知'
        if 8002 in e.known:
            whole['per_cell'] = '全箱每格均价已知'
        if e.lo==e.hi or len(e.targets)==1 or (e.prefixes and len(e.prefixes)==1):
            whole['area'] = '全箱总占格已确定'
        if e.floor==e.ceiling or len(e.targets)==1:
            whole['total'] = '箱值已确定'
        pools = [p & e.allowed for p in e.pools]
        # Each row is one distinct item. Dashed cells are deliberately absent.
        fields = [(only(A[p]),only(V[p]),only(SHAPE[p]),only(Q[p]),only(C[p]),p.sum()==1)
                  for p in pools]
        sizes = [int(A[p].min()) for p in pools]
        count = e.known.get(8201,e.groups.get(ALL,{}).get('count'))
        full_box = (count==len(pools) or sum(sizes)==e.hi
                    or not (e.hidden & e.allowed).any())
        reveals = {int(k) for k in state.get('revealed_ids',()) if str(k).isdigit()}
        skill = AGENTS[state.get('agent','叶瞬光')]
        turn = state.get('round',1)
        if skill==2:  # 雅 reveals both membership and outline, in order.
            for q in GRADES[:min(turn,3)]:
                self.data[q].update(dict.fromkeys(('shape','area','count'),
                                                   f'技能已揭示全部 {q} 级品质和轮廓'))
        if skill==3:
            self.data['收藏纪念']['count'] = '技能已告知收藏纪念件数'
            if turn>=2:
                reveals.add(7003)
        for cat in confirmed_skill_categories(state):
            # The receipt rules out buying the same outline again. OCR
            # still needs independent support for membership and counts.
            self.data[cat].update(dict.fromkeys(('shape','quality'),
                                                f'叶瞬光技能已揭示{cat}轮廓和品质'))
        if skill==8 and turn>=4:
            reveals.add(1002)
        if skill==10:
            self.data['Z']['count'] = '技能已告知 Z 级件数'
        if skill==12:
            reveals.update((7001,7003))
        if 1001 in reveals:
            whole.update(dict.fromkeys(('shape','count','area'),'全箱轮廓已揭示'))
        if 1002 in reveals:
            whole['quality'] = '全箱品质已揭示'
        for key in reveals.intersection(OUTLINES):
            scope = OUTLINES[key]
            self.data[scope]['shape'] = f'{label(scope)}轮廓已揭示'
        # Receipts establish which attributes the player already has. They
        # do not certify that OCR recovered every item or its numerical price.
        for name, attrs in state.get('category_reveals',{}).items():
            cat = normalize_cat(name)
            if cat not in CATS or not isinstance(attrs,(tuple,list,set,frozenset)):
                continue
            info = self.data[cat]
            if '完整信息' in attrs:
                info.update(dict.fromkeys((*REVEAL_FIELDS.values(),'full',*NAMES),
                                          f'{cat}全部藏品的完整信息已揭示'))
            else:
                for field, key in REVEAL_FIELDS.items():
                    if field in attrs:
                        info[key] = f'{cat}全部{field}已揭示'

        confirmed = e.complete | e.full_grades
        absent = set()
        for scope, info in self.data.items():
            title = label(scope)
            facts = e.groups.get(scope,{})
            for k in facts:
                info.setdefault(k,f'{title}{NAMES[k]}已确定')
            if scope==ALL:
                members = list(range(len(pools)))
                complete = full_box
            else:
                mask = MASK[scope]
                members = [i for i,p in enumerate(pools) if not (p & ~mask).any()]
                ambiguous = any((p & mask).any() and (p & ~mask).any() for p in pools)
                # A known count or area can prove completeness even when no
                # explicit reveal was recorded. All items have positive area.
                complete = (facts.get('count')==len(members)
                            or facts.get('area')==sum(sizes[i] for i in members)
                            or (not ambiguous and (scope in confirmed or full_box
                                or not (mask & e.hidden & e.allowed).any())))
            if not complete:
                continue
            if not members:
                absent.add(scope)
                info.update(dict.fromkeys((*NAMES,'shape','quality','category','full'),
                                          f'{title}为 0 件'))
                continue
            rows = [fields[i] for i in members]
            info.setdefault('count',f'{title}已录齐 {len(rows)} 件')
            for col,metric in enumerate(('area','total')):
                values = [r[col] for r in rows]
                if None not in values:
                    reason = (f'{title} {len(rows)} 件轮廓共 {sum(values)} 格' if col==0
                              else f'{title} {len(rows)} 件单价已知')
                    info[metric] = reason
                    if len(set(values))==1:
                        self.uniform[scope,metric] = reason
                elif len(rows)==1 and metric in info:
                    self.uniform[scope,metric] = info[metric]
            # A manually entered subtotal or size need not identify a position.
            if e.grid.placed.issuperset(members):
                for col,k in enumerate(('shape','quality','category'),2):
                    if all(r[col] is not None for r in rows):
                        info[k] = f'{title}各件已定位且相应信息完整'
                if all(r[5] for r in rows):
                    info['full'] = f'{title}所有藏品已确定'
            if scope in confirmed and all(r[2] is not None for r in rows):
                info['shape'] = f'{title}全部轮廓已录齐'

        self.top = e.known.get(8001)
        if self.top is None:
            for q in reversed(GRADES):
                if q in absent:
                    continue
                if (any(e.groups.get(q,{}).values()) or
                        any(r[3]==GRADES.index(q) for r in fields)):
                    self.top = q
                break
        self.close()
        for scope,facts in e.groups.items():
            if facts.get('count')==1:
                for k in ('area','total'):
                    if k in self.data[scope]:
                        self.uniform[scope,k] = f'{label(scope)}仅一件且{NAMES[k]}已确定'

    def close(self):
        """Propagate determinacy, never add across overlapping partitions."""
        whole = self.data[ALL]
        while True:
            before = sum(map(len,self.data.values()))
            for scope,info in self.data.items():
                for base,rate in (('count','avg'),('area','per_cell')):
                    # Rounded to cents. A fixed denominator allows <0.61
                    # coin error on either side, far below the 50-coin step.
                    # Conversely the smallest positive total is 300 and
                    # 300/(119*120) > .01, so no two denominators tie.
                    if base in info and 'total' in info:
                        info.setdefault(rate,f'{label(scope)}{NAMES[base]}和总价可推{NAMES[rate]}')
                    if base in info and rate in info:
                        info.setdefault('total',f'{label(scope)}{NAMES[base]}和{NAMES[rate]}可推总价')
                    if 'total' in info and rate in info:
                        info.setdefault(base,f'{label(scope)}总价和{NAMES[rate]}可推{NAMES[base]}')
            for family in (GRADES,CATS):
                # An outline by itself need not name the item it belongs to.
                # With all labels exposed we can pair the two on screen.
                membership = 'quality' if family==GRADES else 'category'
                for s in family:
                    info = self.data[s]
                    if membership in whole or membership in info:
                        if 'shape' in whole:
                            info.setdefault('shape',f'全箱轮廓及{label(s)}归属已知')
                        if 'shape' in info:
                            for k in ('area','count'):
                                info.setdefault(k,f'{label(s)}轮廓和归属已全显')
                for k in ('area','total','count','shape','quality','category','full'):
                    missing = [s for s in family if k not in self.data[s]]
                    if not missing:
                        whole.setdefault(k,'各组信息已齐全')
                    elif k in NAMES and k in whole and len(missing)==1:
                        self.data[missing[0]][k] = f'全箱减其他组可推{NAMES[k]}'
            if before==sum(map(len,self.data.values())):
                break

    def reason(self,key):
        whole = self.data[ALL]
        if 'full' in whole:
            return '全箱藏品的完整信息已确定'
        if key in self.known and key not in (8106,8401,8402):
            return '该数值线索已知'
        if key in GROUPS:
            scope,metric = GROUPS[key]
            return self.data[scope].get(metric,'')
        if key in OUTLINES:
            scope = OUTLINES[key]
            return self.data[scope].get('shape','')
        if key in (5001,5002,5004):
            # The next random card may select any of the six categories,
            # regardless of which category a previous draw disclosed.
            if key!=5004 and 'quality' in whole and 'category' in whole:
                return '六个品类的品质和品类均已揭示'
            return ''
        if key in (1001,1002,8201):
            return whole.get({1001:'shape',1002:'quality',8201:'count'}[key],'')
        if key==8001:
            return '最高品质已确定' if self.top or 'quality' in whole else ''
        if key==8002:
            return whole.get('per_cell','')
        if key in (8106,8401):
            # Repeated random witnesses can differ when the top grade ties.
            return self.uniform.get((self.top,'area' if key==8106 else 'total'),'')
        if key in (14001,14002):
            group = self.data.get(self.top,{})
            k = 'shape' if key==14001 else 'full'
            if k in group:
                return group[k]
            return whole.get(k,'') if 'quality' in whole else ''
        # Revealing the highest-price item can identify *which* outline
        # holds it. An all-outline card alone does not answer that question.
        if key==8402 or key>=16000:
            return ''
        if key>=15000 and 'shape' not in whole:
            return ''
        text = CLUES[key]['text']
        if '完整信息' in text:
            return whole.get('full','')
        required = {k for term,k in (('轮廓','shape'),('品质','quality'),('品类','category'))
                    if term in text}
        return '全箱相应信息已知' if required and required<=whole.keys() else ''
