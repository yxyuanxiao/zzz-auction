"""A likely skill reveal can change a prior, never certify a category."""
import unittest

from .session import board
from .skill import SkillEvidence, partial_cells
from .test_skill import opening


def pair(cat="收藏纪念", y=6):
    return [dict(x=x, y=y, w=1, h=1, q="B", cat=cat) for x in (2, 4)]


class SoftSkillTests(unittest.TestCase):
    def setUp(self):
        self.skill = SkillEvidence()

    def read(self, frame, fresh=True):
        marks = frame.get("marks", [])
        items = board(marks)[0]
        partial = partial_cells(marks, items)
        hard = self.skill.observe(frame, items, partial)
        return self.skill.soft_categories(frame, frame["turn"], items, partial, fresh, hard)

    def test_no_receipt_is_weak_and_preserves_unnamed_solids(self):
        frame = opening()
        frame["marks"].append(dict(x=1, y=1, w=1, h=1, q="B"))
        self.assertEqual(self.read(frame), ["工业物资"])
        self.assertFalse(self.skill.locks)
        self.assertFalse(self.skill.counts)
        self.assertNotIn("cat", frame["marks"][-1])
        self.assertEqual(self.read(dict(frame, stage="最终拍卖", turn=5)), ["工业物资"])

    def test_compare_to_previous_turn_not_to_obscured_frame(self):
        first = opening()
        self.read(first)
        second = dict(first, turn=2, spent=6000, marks=first["marks"] + pair())
        self.assertEqual(self.read(dict(second, own_category_banner=True)), ["工业物资"])
        self.assertEqual(self.read(dict(second, unobscured=False)), ["工业物资"])
        second["marks"].append(dict(x=1, y=1, w=1, h=1, q="B", cat="收藏纪念"))
        self.assertEqual(self.read(second), ["工业物资", "收藏纪念"])
        third = dict(second, turn=3, marks=second["marks"] + pair("珠宝饰品", 7))
        self.assertEqual(self.read(third), sorted(["工业物资", "收藏纪念", "珠宝饰品"]))
        fourth = dict(third, turn=4, marks=third["marks"] + pair("音像文件", 8))
        self.assertNotIn("音像文件", self.read(fourth))
        self.assertFalse(self.skill.locks)

    def test_no_reused_cluster_or_midgame_start(self):
        first = opening()
        self.assertFalse(self.read(dict(first, turn=2)))
        self.assertFalse(self.read(dict(first, turn=3)))
        self.assertFalse(self.read(dict(first, turn=3, marks=first["marks"] + pair()[:1])))

    def test_untouched_early_shop_only(self):
        first = opening()
        for change in (dict(shop_seconds=21), dict(roles=[""]), dict(spent=3000),
                       dict(offers=first["offers"][:2]), dict(stage="公共线索"),
                       dict(marks=[dict(m, q="?") for m in first["marks"]]),
                       dict(marks=first["marks"] + pair()), dict(own_category_banner=True),
                       dict(marks=first["marks"] + [dict(x=1, y=1, w=1, h=1, cat="工业物资")])):
            with self.subTest(change=change):
                self.skill = SkillEvidence()
                self.assertFalse(self.read(dict(first, **change)))
        self.assertFalse(self.read(first, fresh=False))

    def test_receipt_invalidates_trigger_for_entire_turn(self):
        first = opening()
        for change in (dict(revealed_ids=[3001]), dict(category_reveals={"工业物资": ["q"]}),
                       dict(offers=[dict(o, remaining_purchases=0) for o in first["offers"]])):
            self.skill = SkillEvidence()
            self.assertFalse(self.read(dict(first, **change)))
            self.assertFalse(self.read(first))

    def test_conflicts_drop_signal_without_hard_rejection(self):
        first = opening()
        dashed = dict(x=1, y=1, confirmed_dashed=True, cat="工业物资")
        self.assertFalse(self.read(dict(first, marks=first["marks"] + [dashed])))
        for change in (dict(marks=first["marks"] + [dashed]),
                       dict(marks=first["marks"] + pair("工业物资")),
                       dict(stage="表格", stats=[dict(scope="工业物资", kind="件数", value=3)])):
            self.skill = SkillEvidence()
            self.assertEqual(self.read(first), ["工业物资"])
            self.assertFalse(self.read(dict(first, **change), fresh="stats" not in change))
            self.assertFalse(self.read(first))
            self.assertFalse(self.skill.rejected)

    def test_stale_board_cannot_hide_a_new_member_or_revive_rejected_class(self):
        first = opening()
        self.assertEqual(self.read(first), ["工业物资"])
        later = dict(first, turn=2, marks=pair("工业物资")[:1])
        self.assertFalse(self.read(later, fresh=False))
        self.skill.reject("工业物资")
        self.assertFalse(self.read(dict(later, marks=first["marks"] + pair("工业物资"))))

    def test_hard_confirmation_supersedes_soft_signal(self):
        self.read(opening(27, True))
        self.assertEqual(self.read(opening(26)), ["工业物资"])
        self.assertFalse(self.read(opening(25)))
        self.assertIn("工业物资", self.skill.locks)
