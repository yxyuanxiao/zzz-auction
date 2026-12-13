"""Synthetic stable frames and a read-only regression case from auction play."""
from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

from auction.item_memory import ItemMemory, screen_state
from .session import Match
from .test_final_rebid import frame as bid_frame
from .test_public_bids import auction
from .test_session import final, purchase, stable


BOX = dict(x=7, y=5, w=1, h=2)
FULL = dict(BOX, q="A", cat="收藏纪念", id=4360001, price=340000)
OTHER = dict(x=12, y=7, w=1, h=2, q="A", cat="日用服饰", id=412011119, price=25000)


def estimate(state):
    return dict(median=2_000_000, bid_cap=1_750_000, warnings=[], ranking=[])


class ItemMemoryTests(unittest.TestCase):
    def test_legacy_state_and_bad_provenance_on_export(self):
        legacy = dict(items=[dict(price=340000)])
        self.assertIs(screen_state(legacy), legacy)
        for patch in (None, "bad", [dict(price=340000)], [dict(BOX, price=1000)],
                      [OTHER], [FULL, FULL]):
            with self.assertRaises(ValueError):
                screen_state(dict(items=[FULL], item_memory=patch))
        with self.assertRaises(ValueError):
            screen_state(dict(legacy, item_memory=[FULL]))

    def test_only_the_same_solid_rectangle_and_compatible_fields(self):
        memory = ItemMemory()
        memory.observe([FULL, OTHER], 1, "公共线索")
        for item in (dict(BOX, x=6), dict(BOX, h=1)):
            state = dict(items=[item])
            self.assertIs(memory.apply(state), state)
        self.assertEqual(memory.apply(dict(items=[])), dict(items=[]))
        for conflicting in (dict(BOX, q="S"), dict(BOX, cat="工业物资"),
                            dict(BOX, id=OTHER["id"]), dict(BOX, price=25000)):
            memory = ItemMemory()
            memory.observe([FULL], 1, "公共线索")
            state = dict(items=[conflicting])
            self.assertIs(memory.apply(state), state)
            # A disagreement remains a disagreement even after OCR loses it.
            self.assertNotIn("item_memory", memory.apply(dict(items=[BOX])))

    def test_pair_requires_catalogue_and_same_read(self):
        for marks in ([dict(FULL, price=50000)], [dict(FULL, q="Z")],
                      [dict(BOX, id=FULL["id"]), dict(BOX, price=FULL["price"])]):
            memory = ItemMemory()
            for turn, mark in enumerate(marks, 1):
                memory.observe([mark], turn, "线索购买")
            self.assertNotIn("item_memory", memory.apply(dict(items=[BOX])))

    def test_clock_rechecks_and_cached_boards_are_not_new_observations(self):
        m = Match(estimate, Mock())
        mark = dict(BOX, q="A", cat="收藏纪念")
        f = dict(purchase(), marks=[mark])
        stable(m, f)
        stable(m, dict(f, shop_seconds=15))
        stable(m, dict(stage="表格"))
        stable(m, dict(purchase(2), marks=[BOX]))
        self.assertNotIn("item_memory", m.state)
        stable(m, dict(purchase(2), marks=[mark]))
        stable(m, dict(purchase(3), marks=[BOX]))
        self.assertEqual(m.state["items"], [mark])
        self.assertEqual(m.items, [BOX])

    def test_unstable_or_banner_read_never_seeds_a_pair(self):
        for flags in ({}, dict(own_category_banner=True), dict(unobscured=False)):
            m = Match(estimate, Mock())
            f = dict(purchase(), marks=[FULL], **flags)
            m.observe(f)
            if flags:
                m.observe(f)
            stable(m, dict(purchase(2), marks=[BOX]))
            self.assertNotIn("item_memory", m.state)

    def test_occluded_or_shrunken_board_never_gets_supplemented(self):
        m = Match(estimate, Mock())
        stable(m, dict(purchase(), marks=[FULL, OTHER]))
        stable(m, dict(purchase(2), marks=[BOX, OTHER], unobscured=False))
        self.assertNotIn("item_memory", m.state)
        stable(m, dict(purchase(2), marks=[BOX]))
        self.assertNotIn("item_memory", m.state)

    def test_two_prices_recovered_without_changing_raw_or_settlement(self):
        m = Match(estimate, Mock())
        stable(m, dict(purchase(), marks=[FULL, OTHER]))
        first = deepcopy(m.state)
        marks = [dict(BOX, q="A"), dict(BOX, x=12, y=7, q="A")]
        stable(m, dict(final(), marks=marks))
        self.assertEqual(m.state["items"], [FULL, OTHER])
        self.assertEqual(m.items, marks)
        self.assertEqual(screen_state(m.state)["items"], marks)
        self.assertNotIn("q", m.state["item_memory"][0])
        self.assertEqual(m.writer.call_args_list[0].args[1], first)
        with patch("automation.session.consensus", return_value=dict(
                status="partial", issues=["未核实"])) as check:
            stable(m, dict(stage="结算", final_ready=True, total=4232800,
                           own_won=False, settlement_board={}))
            self.assertEqual(check.call_args.args[2]["items"], marks)
        self.assertTrue(m.settled)
        next_match = Match(estimate, Mock())
        stable(next_match, dict(purchase(), marks=marks))
        self.assertNotIn("item_memory", next_match.state)

    def test_skill_maximum_and_grade_evidence_only_see_current_marks(self):
        m = Match(estimate, Mock())
        stable(m, dict(purchase(), marks=[FULL]))
        m.skill.receipts.add(FULL["cat"])
        m.skill.counts[FULL["cat"]] = 1
        stable(m, dict(purchase(2), marks=[BOX], unobscured=True, revealed_ids=[3003]))
        self.assertEqual(m.state["items"], [FULL])
        self.assertFalse(m.state["complete_cats"])
        self.assertNotIn("complete_grades", m.state)
        self.assertEqual(list(m.extremes.before[1][0].values()), [BOX])
        for lock, value in (("complete_cats", FULL["cat"]), ("complete_grades", "A")):
            self.assertNotIn("item_memory", m.memory.apply({"items": [BOX], lock: [value]}))

    def test_conflicting_join_is_removed_before_a_valid_maximum(self):
        def predict(state):
            if state.get("item_memory"):
                raise ValueError("冲突")
            return estimate(state)
        m = Match(Mock(side_effect=predict), Mock())
        stable(m, dict(purchase(), marks=[FULL]))
        m.extremes.located["price", (7, 5, 1, 2)] = dict(BOX, kind="price", clue=16006)
        stable(m, dict(purchase(2), marks=[BOX]))
        self.assertFalse(m.extremes.rejected)
        self.assertIn("extremes", m.state)
        self.assertEqual(m.state["items"], [BOX])
        self.assertNotIn("item_memory", m.state)
        stable(m, dict(purchase(2), marks=[BOX]))
        self.assertEqual(m.predict.call_count, 3)


class PaymentTests(unittest.TestCase):
    def test_manual_estimate_and_automatic_cap_recheck_cache(self):
        for play in (False, True):
            def predict(state):
                return dict(estimate(state), bid_cap=1_750_000 if state.get("item_memory") else 1_000_000)
            m = Match(Mock(side_effect=predict), Mock(), play=play, max_bid=2_000_000)
            stable(m, dict(purchase(), marks=[FULL]))
            f = dict(final(), marks=[BOX])
            action = stable(m, f)
            self.assertEqual(action is None, play)
            self.assertEqual(m.state["items"], [FULL])
            self.assertEqual(m.observe(f), action)
            self.assertEqual(m.predict.call_count, 3 if play else 2)

    def test_recheck_preserves_minimum_bid_headroom(self):
        for cap, name in ((2_750_000, "确认出价"), (3_000_000, "最低出价")):
            def predict(state):
                return dict(estimate(state), bid_cap=4_000_000 if state.get("item_memory") else cap)
            m = Match(predict, Mock(), play=True, max_bid=4_000_000, final_bid_mode="minimum")
            stable(m, dict(purchase(), marks=[FULL]))
            f = bid_frame(1750000, 2000000, 1500000, 4, seconds=8, minimum_enabled=True)
            action = stable(m, dict(f, marks=[BOX]))
            self.assertEqual(action.name, name)
            if name == "最低出价":
                self.assertEqual(action.bid_limit, cap)

    def test_clue_must_also_be_positive_and_nonredundant_on_screen(self):
        for target in (purchase(2), dict(auction(), turn=2)):
            for redundant, score in ((True, 5000), (False, 0), (False, 5000)):
                def predict(state):
                    enriched = bool(state.get("item_memory"))
                    row = dict(id=8205, cost=state["costs"]["8205"],
                               redundant=not enriched and redundant, score=5000 if enriched else score)
                    return dict(estimate(state), ranking=[row])
                m = Match(predict, Mock(), play=True, public_bid_cap=5000)
                stable(m, dict(purchase(), marks=[FULL]))
                action = stable(m, dict(target, marks=[BOX]))
                self.assertEqual(bool(action), not redundant and score > 0)

    def test_soft_category_alone_cannot_enable_payment(self):
        def predict(state):
            row = dict(id=8205, cost=3000, score=5000 if state.get("likely_complete_cats") else 0)
            return dict(estimate(state), ranking=[row])
        m = Match(predict, Mock(), play=True)
        f = dict(purchase(), marks=[FULL, dict(FULL, x=2)], shop_seconds=23, unobscured=True)
        self.assertIsNone(stable(m, f))
        self.assertEqual(m.state["likely_complete_cats"], ["收藏纪念"])
        self.assertFalse(m.state["complete_cats"])
        self.assertNotIn("likely_complete_cats", screen_state(m.state))

    def test_invalid_soft_scenario_does_not_keep_resampling(self):
        def predict(state):
            if state.get("likely_complete_cats"):
                raise ValueError("冲突")
            return estimate(state)
        m = Match(Mock(side_effect=predict), Mock())
        f = dict(purchase(), marks=[FULL, dict(FULL, x=2)], shop_seconds=23, unobscured=True)
        stable(m, f)
        stable(m, f)
        self.assertNotIn("likely_complete_cats", m.state)
        self.assertEqual(m.predict.call_count, 2)
        self.assertFalse(m.skill.rejected)
