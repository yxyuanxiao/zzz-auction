"""Synthetic stable frames and a read-only regression case from auction play."""
from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

from auction.item_memory import ItemMemory, screen_state
from .session import Match
from .test_clue_costs import shop
from .test_final_rebid import frame as bid_frame
from .test_public_bids import auction, listing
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


def ranked(state):
    # First choice depends on the additional evidence. The next two cards
    # pass both checks with different positive scores.
    enriched = state.get("item_memory") or state.get("likely_complete_cats")
    scores = [9000 if enriched or state["items"] == [FULL] else 0, 5000, 1000]
    rows = [dict(id=clue, cost=state["costs"][str(clue)], score=score)
            for clue, score in zip(state["options"], scores)]
    return dict(estimate(state), ranking=rows)


class ClueRecheckTests(unittest.TestCase):
    def opening(self, predict=ranked, *, play=True, cap=5000):
        m = Match(Mock(side_effect=predict), Mock(), play=play, public_bid_cap=cap if play else 0)
        stable(m, dict(purchase(), marks=[FULL]))
        return m

    def test_next_shared_card_with_no_duplicate_estimate_or_snapshot(self):
        for target in (purchase(2), dict(auction(), turn=2)):
            for play in (True, False):
                m = self.opening(play=play)
                frame = dict(target, marks=[BOX])
                action = stable(m, frame)
                self.assertEqual(action.slot, 2 if play else 1)
                self.assertEqual(m.observe(frame), action)
                self.assertEqual(m.predict.call_count, 3 if play else 2)
                self.assertEqual(m.writer.call_count, 2)
                self.assertEqual(m.result["ranking"][0]["id"], 8205)
                if play:
                    self.assertIn("改选", m.decision_note)
                    m.acknowledge(action)
                    self.assertEqual(m.writer.call_args.kwargs["selected_clue"], action.clue)

    def test_unverified_second_choice_cannot_authorize_purchase(self):
        for issue in ("reason", "redundant", "cost", "score", "warning"):
            def predict(state):
                result = ranked(state)
                if state["items"] == [BOX]:
                    if issue == "warning":
                        result["warnings"] = ["请复核"]
                    else:
                        result["ranking"][1][issue] = dict(reason="已知", redundant=True,
                                                           cost=2000, score=0)[issue]
                return result
            for target in (purchase(2), dict(auction(), turn=2)):
                m = self.opening(predict)
                pick = stable(m, dict(target, marks=[BOX]))
                if issue == "warning":
                    self.assertIsNone(pick)
                else:
                    self.assertEqual(pick.slot, 3)

    def test_public_recheck_still_needs_confirmed_outbid_and_exceeded_limit(self):
        def predict(state):
            result = ranked(state)
            if state["items"] == [BOX]:
                result["ranking"][1]["score"] = 0
            return result
        m = self.opening(predict, cap=8000)
        m.public.acknowledge(2, 1, 8205, 2600)
        f = dict(auction(), turn=2, marks=[BOX])
        for current in (2600, 5200):
            # A tied amount is ambiguous. At 5200 the next bid is in budget,
            # so a failed independent check still cannot permit switching.
            f["offers"][0].update(bid=current, cost=current+2600)
            self.assertIsNone(stable(m, f))
        f["offers"][0].update(bid=7800, cost=10400)
        f["offers"][2]["quote_verified"] = False
        self.assertIsNone(stable(m, f))
        f["offers"][2]["quote_verified"] = True
        self.assertIsNone(stable(m, dict(f, shop_seconds=2)))
        self.assertIsNone(stable(m, dict(f, wallet=1399)))
        candidate = stable(m, f)
        self.assertEqual((candidate.slot, candidate.cost), (3, 1400))
        self.assertNotIn("改拍 2 号", m.status)
        self.assertEqual(m.public.attempts[2], (1, 8205, 2600))
        self.assertFalse(m.public.retired)

    def test_retry_cannot_switch_cards_after_recheck(self):
        m = Match(ranked, Mock(), play=True)
        f = dict(shop(1, 0), marks=[FULL])
        with patch("automation.clue_costs.monotonic", return_value=0) as clock:
            first = stable(m, f)
            self.assertEqual(first.slot, 1)
            m.acknowledge(first)
            obscured = dict(f, shop_seconds=17, marks=[BOX])
            self.assertIsNone(stable(m, obscured))
            clock.return_value = 3
            self.assertIsNone(stable(m, dict(obscured, shop_seconds=14)))
            self.assertIn("原卡未通过", m.decision_note)

    def test_soft_skill_can_fall_back_to_shared_positive_option(self):
        m = Match(ranked, Mock(), play=True)
        frame = dict(purchase(), marks=[FULL, dict(FULL, x=2)], shop_seconds=23, unobscured=True)
        self.assertEqual(stable(m, frame).slot, 2)
        self.assertTrue(m.state["likely_complete_cats"])

    def test_ambiguous_slots_and_unverified_manual_bid_skip_to_next_offer(self):
        m = self.opening(play=False)
        frame = dict(auction(), marks=[FULL])
        frame["offers"][0]["quote_verified"] = False
        self.assertEqual(stable(m, frame).slot, 2)
        frame = dict(purchase(2), spent=3000, marks=[FULL])
        frame["offers"][2]["id"] = frame["offers"][0]["id"]
        self.assertEqual(stable(m, frame).slot, 2)

    def test_equal_scores_match_panel_price_information_and_id_order(self):
        def equal(state):
            result = ranked(state)
            for row in result["ranking"]:
                row["score"] = 1000
            return result
        for play in (True, False):
            m = Match(equal, Mock(), play=play, public_bid_cap=5000 if play else 0)
            self.assertEqual(stable(m, purchase()).slot, 2)  # 8002 before 8205 and 8206
            frame = dict(auction(), offers=[listing(1,7006,1800), listing(2,2404,1800),
                                            listing(3,8205,2600)])
            self.assertEqual(stable(m, frame).slot, 2)
            same_price = [listing(i,clue,3000) for i,clue in enumerate((2004,2006,2005), 1)]
            frame = dict(auction(), offers=same_price)
            self.assertEqual(stable(m, frame).slot, 2)  # Six full items before five or four.
            f = purchase(2)
            f["spent"] = frame["spent"]
            for offer, clue in zip(f["offers"], (2004,2006,2005)):
                offer["id"] = clue
            self.assertEqual(stable(m, f).slot, 2)
