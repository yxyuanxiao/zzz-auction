"""Price only the portion of structural clues that 叶瞬光 may not get for free."""
from collections import defaultdict
from itertools import combinations

import numpy as np

from .catalog import C, CATS, GRADES, GROUPS, MASK, V
from .redundancy import OUTLINES, confirmed_skill_categories


def _tentative(e):
    """Require the same visible support as a skill cluster, never infer a count."""
    state = e.state
    names = state.get('likely_complete_cats')
    if not isinstance(names, (tuple, list)):
        return
    for cat in CATS:
        if cat not in names or cat in e.complete:
            continue
        if any(m.get('cat') == cat for m in state.get('partial', ()) if isinstance(m, dict)):
            continue
        members = [m for m in state.get('items', ()) if m.get('cat') == cat]
        if len(members) < 2 or not all(m.get('q') in tuple(GRADES) and
                                       all(m.get(k) for k in ('x', 'y', 'w', 'h')) for m in members):
            continue
        if cat in e.counts and len(members) not in e.counts[cat]:
            continue
        yield cat


class SkillPlan:
    """Scoring scenarios only. No evidence, grade or price is added to a board."""

    def __init__(self, e):
        state = e.state
        turn = int(state.get('round', 1))
        self.future = max(0, 3 - turn)
        # A bought category card or a fully entered group is not a skill draw.
        known = confirmed_skill_categories(state)
        likely = sorted(set(_tentative(e)) - known)
        if len(known) + len(likely) > min(turn, 3):
            likely = []
        self.likely = set(likely)
        self.known = known
        self.scenarios = defaultdict(float)
        # Give a tentative cluster half credit, independent of other clusters.
        # Unknown past draws are marginalised out by symmetry. The remaining
        # free skills sample without replacement among non-attributed classes.
        mass = 1. / (1 << len(likely))
        for n in range(len(likely) + 1):
            for subset in combinations(likely, n):
                now = frozenset(known.union(subset))
                rest = [c for c in CATS if c not in now]
                later = list(combinations(rest, self.future))
                # Half the utility is immediate, half after remaining skills
                # if those rounds are reached. No opponent signals or labels.
                self.scenarios[now] += .5 * mass
                for group in later:
                    self.scenarios[now.union(group)] += .5 * mass / len(later)
        self.overlap = {cat: min(1., sum(p for covered, p in self.scenarios.items() if cat in covered))
                        for cat in CATS}
        self.risk = np.array([self.overlap[c] for c in CATS] + [0.])

    def explain(self, key, proof):
        """A short live hint and a longer explanation for the tooltip/history."""
        cat = OUTLINES.get(key)
        if cat in CATS and self.overlap[cat]:
            if cat in self.likely:
                return '疑似重叠', f'叶瞬光技能疑似已揭示{cat}，保留漏读可能'
            return '后续可能免费', f'若后续技能都触发，按不重复抽取估算，{cat}约有 {2*self.overlap[cat]:.0%} 机会免费揭示'
        if key in (5001, 5002) and self.risk.any():
            return '可能重叠', '逐组估算与叶瞬光技能的重叠，只计算尚能补充的品类'
        if 2101 <= key <= 2706 and self.risk.any():
            return '可能重叠', '已按随机抽中物品与叶瞬光技能的预计重叠比例折算'
        scope, metric = GROUPS.get(key, (None, None))
        if scope in CATS and metric == 'avg' and 'total' not in proof.data[scope]:
            if scope in self.known and 'count' in proof.data[scope]:
                return '均价可锁小计', ''
            if scope in self.likely or scope in self.known:
                return '需核实件数', '核实该类总件数后，均价可反推小计'
            if self.future and 'count' not in proof.data[scope]:
                return '可配合技能', '若后续技能补齐该类件数，均价可反推小计'
        return '', ''

    def item_overlap(self, board, useful, mass, sizes):
        """Expected share of informative random hits repeated by the skill.

        Each item has the same marginal inclusion probability in a uniform
        subset. Do not count identified slots, zero signals, or padding.
        """
        if not self.risk.any():
            return 0.
        per_slot = mass / np.maximum(1, sizes)
        hits = per_slot @ useful.sum(1)
        if not hits:
            return 0.
        repeated = (self.risk[C[board]] * useful).sum(1)
        return float(np.clip(per_slot @ repeated / hits, 0., 1.))


def describe(e):
    """Show a safe subtotal range only for confirmed, fully located categories."""
    if e.state.get('agent', '叶瞬光') != '叶瞬光':
        return
    for cat in sorted(e.complete):
        pools = [p & e.allowed for i, p in enumerate(e.pools)
                 if i in e.grid.placed and not (p & e.allowed & ~MASK[cat]).any()]
        if not pools or len(pools) != e.groups[cat].get('count') or not all(p.any() for p in pools):
            continue
        lo = sum(int(V[p].min()) for p in pools)
        hi = sum(int(V[p].max()) for p in pools)
        total = e.groups[cat].get('total', lo if lo == hi else None)
        if total is not None:
            text = f'小计 {total:,} 币'
        else:
            text = f'图鉴小计范围 {lo:,}–{hi:,} 币，同类均价可确定小计'
        e.deductions.append(f'{cat}已核实 {len(pools)} 件，{text}')
