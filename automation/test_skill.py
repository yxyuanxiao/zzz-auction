"""Skill safety rules and opt-in local screenshot integration."""
import unittest
from zipfile import is_zipfile

from .session import Match, board
from .skill import partial_cells
from .test_session import purchase, stable
from .vision import ROOT


def opening(seconds=23, banner=False):
    frame = purchase()
    frame.update(shop_seconds=seconds, own_category_banner=banner, unobscured=not banner)
    frame["marks"].append(dict(x=5, y=1, w=2, h=2, q="A", cat="工业物资"))
    return frame


def dummy(state):
    return {"median": 2_000_000, "bid_cap": 1_500_000, "ranking": [], "warnings": []}


class SkillTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.m = Match(dummy, lambda *a, **kw: self.events.append((a, kw)))

    def test_waits_for_clear_board_new_clock_and_role(self):
        stable(self.m, opening(26, True))
        stable(self.m, opening(26))
        stable(self.m, dict(opening(25), unobscured=False))
        stable(self.m, dict(opening(24), roles=[""]))
        self.assertEqual(self.m.state["complete_cats"], [])
        self.assertNotIn("skill_categories", self.m.state)
        stable(self.m, opening())
        self.assertEqual(self.m.state["complete_cats"], ["工业物资"])
        self.assertEqual(self.m.state["skill_categories"], ["工业物资"])
        self.assertEqual(self.events[0][0][1]["complete_cats"], [])

    def test_unverified_icons_or_purchases_do_not_lock(self):
        for source, second in (
            (opening(26), opening()),
            (opening(26, True), dict(opening(), spent=3000)),
            (opening(26, True), dict(opening(), marks=purchase()["marks"])),
            (opening(26, True), dict(opening(), turn=2)),
        ):
            m = Match(dummy, lambda *args, **kw: None)
            stable(m, source)
            stable(m, second)
            self.assertEqual(m.state["complete_cats"], [])

    def test_later_round_requires_count_and_own_skill_receipt(self):
        stable(self.m, dict(opening(), turn=2))
        stable(self.m, dict(stage="线索记录", skill_categories=["工业物资"]))
        self.assertFalse(self.m.state["complete_cats"])
        self.assertEqual(self.m.state["skill_categories"], ["工业物资"])
        count = dict(kind="件数", scope="工业物资", value="2")
        stable(self.m, dict(stage="表格", stats=[dict(count, upper=3)]))
        self.assertFalse(self.m.state["complete_cats"])
        stable(self.m, dict(stage="表格", stats=[count]))
        self.assertEqual(self.m.state["complete_cats"], ["工业物资"])
        stable(self.m, dict(stage="表格", stats=[dict(count, value="3")]))
        self.assertFalse(self.m.state["complete_cats"])
        self.assertNotIn("skill_categories", self.m.state)
        self.assertTrue(self.m.result["warnings"])

    def test_conflict_falls_back_without_erasing_observations(self):
        def predict(state):
            if state["complete_cats"]:
                raise ValueError("与数值约束冲突")
            return dummy(state)
        self.m.predict = predict
        stable(self.m, opening(26, True))
        stable(self.m, opening())
        self.assertEqual(self.m.state["complete_cats"], [])
        self.assertNotIn("skill_categories", self.m.state)
        self.assertEqual(len(self.m.state["items"]), 2)
        self.assertEqual(self.m.result["bid_cap"], 0)
        self.assertIn("解除", self.events[-1][0][2]["warnings"][0])

    def test_extra_member_invalidates_previous_lock(self):
        stable(self.m, opening(26, True))
        stable(self.m, opening())
        more = opening()
        more["marks"].append(dict(x=9, y=5, w=2, h=2, q="B", cat="工业物资"))
        stable(self.m, more)
        self.assertFalse(self.m.state["complete_cats"])
        self.assertTrue(self.m.result["warnings"])

    def test_dashed_anchor_is_not_a_count(self):
        f = purchase()
        anchor = dict(x=11, y=9, w=0, h=0, q="S", confirmed_dashed=True)
        f["marks"].extend([anchor, anchor.copy(), dict(anchor, x=1, y=3),
                           dict(anchor, y=5, confirmed_dashed=False)])
        stable(self.m, f)
        self.assertEqual(self.m.state["partial"], [dict(x=11, y=9, q="S")])
        self.assertEqual(len(self.m.state["items"]), 1)
        self.assertEqual(self.m.state["known"]["min_cells"], 38)
        self.assertFalse(partial_cells([anchor, dict(anchor, q="Z")], []))


REPLAYS = ROOT.parent / "ZenlessZoneZero-Auction" / "data" / "replays"
POSITIVE = REPLAYS / "f5aa6e7eab47896cecfdda63.zip"
AMBIGUOUS = REPLAYS / "2ddce6fc86814a402eb0817c.zip"


@unittest.skipUnless(is_zipfile(POSITIVE) and is_zipfile(AMBIGUOUS), "需要本地回放 ZIP")
class RealScreenTests(unittest.TestCase):
    def test_two_openings_and_partial_cells(self):
        from .check_replays import frames
        from .vision import ScreenReader
        reader = ScreenReader()
        for path, expected in ((POSITIVE, ["收藏纪念"]), (AMBIGUOUS, [])):
            m = Match(dummy, lambda *a, **kw: None, room="富豪场")
            reader.reset_match()
            replay = frames(path)
            for im, phase, _ in replay:
                if phase == "purchase":
                    break
                stable(m, reader.read(im))
            self.assertEqual(m.state["complete_cats"], expected)
            if path == POSITIVE:
                self.assertEqual(len(m.state["items"]), 5)
                self.assertNotIn("likely_complete_cats", m.state)
                # The first round-2 frame still shows three sold cards
                # from the prior turn over a partially obscured board.
                for im, _, _ in replay:
                    stable(m, reader.read(im))
                    if m.turn == 2 and m.state.get("likely_complete_cats"):
                        break
                    if m.turn > 2:
                        break
                self.assertEqual(m.state["complete_cats"], expected)
                self.assertEqual(m.state.get("likely_complete_cats"), ["音像文件"])
            else:
                self.assertEqual(m.state.get("likely_complete_cats"), ["日用服饰"])
        for i, (im, _, _) in enumerate(frames(AMBIGUOUS)):
            if i == 25:
                marks = reader.read(im)["marks"]
                partial = partial_cells(marks, board(marks)[0])
                self.assertIn(dict(x=6, y=6, cat="珠宝饰品"), partial)
                break
        else:
            self.fail("回放缺少虚线样本帧")
