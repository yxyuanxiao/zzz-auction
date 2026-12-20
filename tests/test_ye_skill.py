"""Skill planning uses only the cards, receipts and catalogued pre-bid board."""
import unittest
from unittest.mock import patch

import numpy as np

from auction import predict
from auction.catalog import CATS, MASK, PAD
from auction.collection import Collector, snapshot
from auction.evidence import Evidence
from auction.information import category_gain
from auction.redundancy import Redundancy
from auction.ye_skill import SkillPlan


def cards(result):
    return {r['id']: r for r in result['ranking']}


class YeSkillTests(unittest.TestCase):
    def test_receipt_alone_rules_out_outline_but_never_infers_count(self):
        state = dict(round=2, skill_categories=['收藏纪念'])
        evidence = Redundancy(state, Evidence(state))
        self.assertIn('叶瞬光', evidence.reason(7003))
        self.assertFalse({'count', 'area', 'category'} & evidence.data['收藏纪念'].keys())
        for change in (dict(agent='薇薇安'), dict(round=1, skill_categories=CATS[:4])):
            invalid = dict(state, **change)
            self.assertFalse(Redundancy(invalid, Evidence(invalid)).reason(7003))

    def test_without_replacement_and_missing_history(self):
        for turn, names, probability in [(1, [], 2/6), (1, CATS[:1], 2/5),
                                         (2, CATS[:1], 1/5), (2, CATS[:2], 1/4),
                                         (3, CATS[:3], 0.), (4, CATS[:3], 0.)]:
            with self.subTest(turn=turn, names=names):
                e = Evidence(dict(round=turn, skill_categories=names))
                plan = SkillPlan(e)
                self.assertAlmostEqual(sum(plan.scenarios.values()), 1.)
                for cat in CATS:
                    expected = 1 if cat in names else .5 * probability
                    self.assertAlmostEqual(plan.overlap[cat], expected)
                self.assertTrue(all(names == [] or set(names) <= k for k in plan.scenarios))
                self.assertNotIn('count', e.groups.get(CATS[0], {}))

    def test_paid_knowledge_cannot_consume_a_skill_draw(self):
        state = dict(round=1, complete_cats=[CATS[0]],
                     category_reveals={CATS[1]: ['完整信息']}, revealed_ids=[7003])
        plan = SkillPlan(Evidence(state))
        self.assertAlmostEqual(plan.overlap[CATS[0]], 1/6)
        self.assertAlmostEqual(plan.overlap[CATS[1]], 1/6)
        bad = SkillPlan(Evidence(dict(round=1, skill_categories=CATS[:2])))
        self.assertFalse(bad.known)

    def test_no_discount_for_other_agents_late_turns_or_prices(self):
        state = dict(agent='叶瞬光', round=1, options=[7002, 5001, 5002, 2303],
                     skill_categories=['珠宝饰品'])
        first = predict(state, samples=1024)
        no_skill = predict(dict(state, agent='薇薇安'), samples=1024)
        later = predict(dict(state, round=3, skill_categories=[]), samples=1024)
        self.assertEqual(no_skill['ranking'], later['ranking'])
        for key, row in cards(first).items():
            before = cards(no_skill)[key]
            self.assertLess(row['gain'], before['gain'])
            self.assertFalse(row['redundant'])
            self.assertIn('技能', row['basis'])
        self.assertIn('40%', cards(first)[7002]['basis'])
        for remaining in ([2002, 5004, 8206], [8509, 8306, 8104]):
            a = predict(dict(state, options=remaining), samples=512)
            b = predict(dict(state, options=remaining, agent='薇薇安'), samples=512)
            self.assertEqual([x['score'] for x in a['ranking']], [x['score'] for x in b['ranking']])
        self.assertEqual({k: v for k, v in first.items() if k != 'ranking'},
                         {k: v for k, v in no_skill.items() if k != 'ranking'})

    def test_partial_skill_preserves_credit_for_uncovered_half_of_pair(self):
        # When only one category is unknown, a 2-category card has a 1/3
        # chance to hit it. Future skill overlap for it is 2/5, discounted
        # by half. A full-price reveal is always evaluated immediately.
        state = dict(round=1, skill_categories=CATS[:1],
                     category_reveals={c: ['完整信息'] for c in CATS[:-1]})
        e = Evidence(state)
        plan = SkillPlan(e)
        proof = Redundancy(state, e)
        with patch('auction.information.gain', return_value=60000):
            for key, expected in ((5001, 8000), (5002, 16000), (5004, 10000)):
                self.assertEqual(category_gain(key, 50000, np.array([[0], [1]]),
                                               [1, 2], proof, plan), expected)

    def test_informative_random_hits_only(self):
        plan = SkillPlan(Evidence(dict(round=3, skill_categories=CATS[:1])))
        known, other = (int(np.flatnonzero(MASK[c])[0]) for c in CATS[:2])
        board = np.array([[known, other, PAD], [known, known, other]])
        useful = np.array([[0, 1, 0], [1, 1, 1]], dtype=bool)
        self.assertAlmostEqual(plan.item_overlap(board, useful, np.array([.5, .5]),
                                                np.array([2, 3])), (1/3)/.75)

    def test_suspected_category_is_not_a_lock(self):
        cat = '收藏纪念'
        items = [dict(cat=cat, q='S', x=x, y=1, w=1, h=2) for x in (1, 2)]
        state = dict(round=3, items=items, likely_complete_cats=[cat], options=[7003, 8513])
        e = Evidence(state)
        self.assertAlmostEqual(SkillPlan(e).overlap[cat], .5)
        self.assertNotIn(cat, e.counts)
        rows = cards(predict(state, samples=512))
        self.assertFalse(rows[7003]['redundant'])
        self.assertGreater(rows[7003]['gain'], 0)
        self.assertIn('疑似', rows[7003]['basis'])
        self.assertIn('核实', rows[8513]['basis'])
        for update in (dict(partial=[dict(x=5,y=1,cat=cat)]), dict(category_counts={cat: 3}),
                       dict(items=items[:1]), dict(items=[items[0], dict(items[1], q=None)])):
            self.assertNotIn(cat, SkillPlan(Evidence(dict(state, **update))).likely)

    def test_confirmed_count_promotes_complementary_mean_and_persists_source(self):
        cat = '收藏纪念'
        state = dict(room=50000, agent='叶瞬光', round=2, skill_categories=[cat],
                     complete_cats=[cat], options=[7003, 8309, 8513],
                     items=[dict(x=x, y=1, w=1, h=2, cat=cat, q='S') for x in (1, 2)])
        r = predict(state, samples=1024)
        rows = cards(r)
        self.assertTrue(rows[7003]['redundant'])
        self.assertEqual(rows[8309]['gain'], rows[8513]['gain'])
        self.assertEqual(rows[8513]['skill'], '均价可锁小计')
        self.assertTrue(any('已核实 2 件' in text and '小计' in text for text in r['deductions']))
        event = Collector(persist=False)('fake', state, r, stage='线索购买')
        self.assertEqual(snapshot(event)['state']['skill_categories'], [cat])
        self.assertEqual(cards(snapshot(event)['result']), rows)
