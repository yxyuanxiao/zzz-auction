import unittest

from auction import predict
from auction.catalog import CLUES
from auction.evidence import Evidence
from auction.redundancy import Redundancy


S_ITEMS = [dict(q='S',x=1,y=1,w=1,h=2),dict(q='S',x=2,y=1,w=2,h=2)]
# The three card families use different category orders in the catalogue.
CATEGORY_CARDS = {
    '战术装备': (7002,8306,8509),
    '珠宝饰品': (7001,8307,8511),
    '音像文件': (7004,8308,8512),
    '收藏纪念': (7003,8309,8513),
    '日用服饰': (7006,8310,8514),
    '工业物资': (7005,8311,8510),
}


def proofs(**state):
    check = Redundancy(state,Evidence(state))
    return {code:check.reason(code) for code in CLUES if check.reason(code)}


class ClueDependencies(unittest.TestCase):
    def test_confirmed_outlines_imply_area_and_count_even_when_free(self):
        state = dict(items=S_ITEMS,complete_grades=['S'],options=[8104,8205,3004,8304],
                     costs={'8104':0})
        result = predict(state,samples=256)
        rows = {r['id']:r for r in result['ranking']}
        for code in (8104,8205,3004):
            self.assertTrue(rows[code]['redundant'])
            self.assertTrue(rows[code]['reason'])
            self.assertEqual(rows[code]['gain'],0)
            self.assertLessEqual(rows[code]['score'],0)
        self.assertIn('6 格',rows[8104]['reason'])
        self.assertFalse(rows[8304]['redundant'])

    def test_identified_count_proves_full_set(self):
        self.assertIn(8104,proofs(items=S_ITEMS,known={8205:2}))
        self.assertNotIn(8104,proofs(items=S_ITEMS,known={8205:3}))
        self.assertNotIn(8104,proofs(items=[S_ITEMS[0]],known={8205:2},
                                    partial=[dict(q='S',x=2,y=1)]))

    def test_unnamed_and_partial_outlines_are_not_members(self):
        state = dict(items=[S_ITEMS[0],dict(x=2,y=1,w=2,h=2)],revealed_ids=['3004'])
        blocked = proofs(**state)
        self.assertIn(3004,blocked)
        self.assertNotIn(8104,blocked)
        self.assertNotIn(8205,blocked)
        self.assertNotIn(8104,proofs(items=S_ITEMS))
        self.assertNotIn(8205,proofs(partial=[dict(q='S',x=1,y=1)]))

    def test_grade_outlines_and_all_grades_together(self):
        known = proofs(revealed_ids=[3004,1002])
        self.assertTrue({8104,8205,2101,2106}<=known.keys())
        self.assertFalse({8105,8206,8304,1001,2001}&known.keys())
        all_grades = proofs(revealed_ids=[1001,1002])
        self.assertTrue({3004,8104,8205,8201,2306,15004}<=all_grades.keys())
        # The highest-price clue may still identify which item has that price.
        self.assertFalse({2506,5001,7001,16002}&all_grades.keys())

    def test_skill_and_complement(self):
        self.assertIn(8102,proofs(agent='雅',round=2))
        self.assertNotIn(8103,proofs(agent='雅',round=2))
        self.assertIn(8206,proofs(agent='卡芙卡'))
        self.assertNotIn(8206,proofs(agent='叶瞬光',round=4))
        self.assertIn(8201,proofs(known={8202:3,8203:7,8204:10,8205:6,8206:2}))
        self.assertIn(8206,proofs(known={8201:28,8202:3,8203:7,8204:10,8205:6}))

    def test_complete_category_prices_and_average(self):
        state = dict(items=[dict(m,cat='收藏纪念') for m in S_ITEMS],complete_cats=['收藏纪念'])
        self.assertIn(7003,proofs(**state))
        self.assertNotIn(8309,proofs(**state))
        self.assertIn(8309,proofs(**state,known={8513:155000}))
        self.assertIn(8513,proofs(**state,known={8309:310000}))
        self.assertIn(8309,proofs(agent='艾莲',known={8513:155000}))

    def test_random_tied_highest_still_has_information(self):
        single = proofs(known={8206:1,8401:1100000})
        tied = proofs(known={8206:2,8401:1100000})
        self.assertIn(8401,single)
        self.assertNotIn(8401,tied)
        self.assertNotIn(14002,tied)
        self.assertNotIn(8402,tied)

    def test_empty_groups_and_new_game(self):
        self.assertTrue({3005,8105,8206,8305,8504}<=proofs(known={8001:'S'}).keys())
        self.assertEqual(proofs(),{})

    def test_category_effects_are_specific_to_the_named_group(self):
        group_cards = set().union(*CATEGORY_CARDS.values())
        for cat,(outline,total,average) in CATEGORY_CARDS.items():
            with self.subTest(category=cat):
                full = proofs(category_reveals={cat:['完整信息']})
                self.assertEqual(group_cards & full.keys(),{outline,total,average})
                self.assertIn(cat,full[total])
                self.assertFalse({5001,5002,5004}&full.keys())
                visible = proofs(category_reveals={cat:['品质','品类']})
                self.assertFalse(group_cards & visible.keys())
                shape = proofs(category_reveals={cat:['轮廓']})
                self.assertEqual(group_cards & shape.keys(),{outline})

    def test_joint_reveals_for_industrial_and_audio_categories(self):
        state = dict(category_reveals={'音像文件':['品质','品类'],'工业物资':['轮廓']},
                     revealed_ids=[7004],known={8308:300000,8311:300000})
        blocked = proofs(**state)
        self.assertTrue({7004,7005,8512}<=blocked.keys())
        self.assertNotIn(8510,blocked)
        self.assertFalse({5001,5002,5004}&blocked.keys())
        rows = predict(dict(state,options=[8510,8512,7004,7005]),samples=256)['ranking']
        self.assertEqual({r['id'] for r in rows if r['redundant']},{7004,7005,8512})
        self.assertTrue(all(r['reason'] and r['gain']==0 for r in rows if r['redundant']))

    def test_random_category_clues_require_all_possible_groups(self):
        reveals = {cat:['完整信息'] for cat in CATEGORY_CARDS if cat!='工业物资'}
        five = proofs(category_reveals=reveals)
        self.assertFalse({5001,5002,5004,7005,8311,8510}&five.keys())
        reveals['工业物资'] = ['品质','品类']
        six = proofs(category_reveals=reveals)
        self.assertTrue({5001,5002}<=six.keys())
        self.assertFalse({5004,7005,8311,8510}&six.keys())
        reveals['工业物资'].append('轮廓')
        self.assertNotIn(5004,proofs(category_reveals=reveals))
        reveals['工业物资'].append('完整信息')
        self.assertEqual(set(proofs(category_reveals=reveals)),set(CLUES))

    def test_category_specific_labels_and_global_outlines(self):
        known = proofs(revealed_ids=[1001],category_reveals={'音像文件':['品质','品类']})
        self.assertIn(7004,known)
        self.assertNotIn(7005,known)
        self.assertNotIn(8308,known)

    def test_category_aliases_match_real_clue_ids(self):
        blocked = proofs(category_reveals={'音像制品':['完整信息'],'工业制品':['轮廓'],
                                           '服饰日用':['品质','品类']})
        self.assertTrue({7004,8308,8512,7005}<=blocked.keys())
        self.assertFalse({7006,8310,8514,8311,8510,5001,5002,5004}&blocked.keys())

    def test_average_per_item_and_per_cell_do_not_mix(self):
        # Inject directly at the evidence boundary to exercise the proof
        # logic independently of any numerical solver deductions.
        e = Evidence({})
        e.groups = {'工业物资':dict(per_cell=25000,count=2),
                    '音像文件':dict(avg=50000,area=4)}
        proof = Redundancy({},e)
        self.assertFalse(proof.reason(8311))
        self.assertFalse(proof.reason(8308))
        e.groups['工业物资']['area'] = 4
        e.groups['音像文件']['count'] = 2
        proof = Redundancy({},e)
        self.assertIn('每格均价',proof.reason(8311))
        self.assertIn('单件均价',proof.reason(8308))
        self.assertTrue(proof.reason(8510))
        self.assertIn('per_cell',proof.data['音像文件'])

    def test_whole_box_and_inverse_rate(self):
        e = Evidence({})
        e.groups = {'全箱':dict(count=34,avg=150000,area=102),
                    'S':dict(per_cell=25000,total=100000)}
        proof = Redundancy({},e)
        self.assertTrue(proof.reason(8002))
        self.assertTrue(proof.reason(8104))
        self.assertFalse(proof.reason(8205))
        e.groups = {'全箱':dict(avg=150000,per_cell=50000)}
        self.assertTrue(Redundancy({},e).reason(8002))
        self.assertFalse(Redundancy({},e).reason(8201))

    def test_confirmed_rates_from_group_facts(self):
        # Two real two-cell catalogue examples: 藤纸 and 最终谢幕剧本.
        for cat,price,expected in [('工业制品',18000,{8311,8510}),
                                   ('音像制品',95000,{8308,8512})]:
            state = dict(group_facts={cat:dict(per_cell=price//2,area=2,count=1)},
                         options=[8311,8510,8308,8512])
            ranking = predict(state,samples=256)['ranking']
            self.assertEqual({r['id'] for r in ranking if r['redundant']},expected)
        box = dict(group_facts={'全箱':dict(count=34,avg=150000,area=102)},options=[8002])
        row, = predict(box,samples=256)['ranking']
        self.assertTrue(row['redundant'])
        self.assertEqual(row['gain'],0)
