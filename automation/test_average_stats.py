"""Synthetic receipt/table rows only. No game window or live log is used."""
from unittest import TestCase

from .session import Match, facts
from .test_session import purchase, stable


def stat(scope, kind, value, **extra):
    return dict(scope=scope, kind=kind, value=value, **extra)


class AverageStatsTests(TestCase):
    def setUp(self):
        self.log = []
        self.match = Match(
            lambda _: dict(median=2000000, bid_cap=1000000, ranking=[]),
            lambda mid, state, result, **extra: self.log.append(dict(state=state, **extra)),
        )

    def test_numbered_clues_stay_in_known_and_extras_go_to_their_scope(self):
        rows = [
            stat("全部", "件数", 36), stat("全箱", "每格均价", "22222.22"),
            stat("全部", "单件均价", "66666.67"), stat("全部", "总价", "2400000"),
            stat("B", "单件均价", "2500.00"), stat("B", "占格", 8),
            stat("C", "占格", 15), stat("C", "每格均价", "333.33"),
            stat("S", "单件均价", "48333.33"), stat("S", "每格均价", "9062.50"),
            stat("音像制品", "单件均价", "40500"), stat("服饰日用", "总价", "150000"),
            stat("工业制品", "每格均价", "2666.67", owner="公共"),
            stat("6格", "单件均价", "60010"),
        ]
        numbered = {"8201": 36, "8002": 22222.22, "8102": 8, "8503": 48333.33,
                    "8512": 40500, "8310": 150000, "8519": 60010}
        self.assertEqual(dict(facts(rows)), numbered)
        stable(self.match, dict(purchase(), stats=rows, marks=[]))
        self.assertEqual(self.match.state["known"], numbered)
        self.assertEqual(self.match.state["group_facts"], {
            "全箱": {"avg": 66666.67, "total": 2400000},
            "B": {"avg": 2500}, "C": {"area": 15, "per_cell": 333.33},
            "S": {"per_cell": 9062.5}, "工业物资": {"per_cell": 2666.67},
        })

    def test_two_reads_cross_round_snapshot_and_real_math(self):
        from auction.evidence import Evidence
        from auction.redundancy import Redundancy

        frame = dict(purchase(), marks=[], stats=[
            stat("工业制品", "每格均价", "2666.67", owner="1P", source="线索记录")])
        self.match.observe(frame)
        self.assertFalse(self.match.group_facts)
        self.match.observe(frame)
        first = self.log[-1]["state"]
        table = dict(stage="表格", stats=[
            stat("工业物资", "件数", "1", owner="1P"),
            stat("工业物资", "占格", "9", owner="1P")])
        self.match.observe(table)
        self.assertNotIn("area", self.match.group_facts["工业物资"])
        self.match.observe(table)
        stable(self.match, dict(purchase(2), marks=[]))
        second = self.log[-1]["state"]
        self.assertEqual(first["group_facts"], {"工业物资": {"per_cell": 2666.67}})
        self.assertEqual(second["group_facts"], {
            "工业物资": {"per_cell": 2666.67, "area": 9, "count": 1}})
        self.assertEqual(second["category_counts"], {"工业物资": 1})
        e = Evidence(second)
        self.assertEqual(e.groups["工业物资"]["total"], 24000)
        self.assertTrue(Redundancy(second, e).reason(8311))
        self.assertTrue(Redundancy(second, e).reason(8510))
        stable(self.match, dict(stage="结算", final_ready=True, total=1500000))
        self.assertTrue(self.match.settled)
        self.assertEqual(self.log[-1]["state"], second)

    def test_invalid_rows_opponents_and_ranges_do_not_enter_math_or_skill(self):
        stable(self.match, dict(purchase(), marks=[]))
        interval = stat("B", "单件均价", "2400", upper=2550)
        rows = [
            interval, stat("工业物资", "件数", "1", owner="2P"),
            stat("工业物资", "件数", "3", actor="雅"),
            stat("全部", "每格均价", "7111.11", owner="3P"),
            stat("B", "单件均价", "22.333"), stat("B", "单件均价", "2.2K"),
            stat("C", "占格", 121), stat("工业物资", "件数", 1.5),
            stat("A", "总价", "111"), stat("工业物资", "每格均价", "0"),
            stat("9格", "占格", "9"), stat("", "件数", "3"), stat("X", "每格均价", 123),
            stat("Z", "每格均价", float("inf")), stat("C", "未知", 3),
            stat("工业物资", "件数", True), stat("C", "占格", None), None, {},
        ]
        stable(self.match, dict(stage="表格", stats=rows))
        self.assertFalse(self.match.known)
        self.assertFalse(self.match.skill.counts)
        self.assertNotIn("group_facts", self.match.state)
        self.assertEqual(self.log[-1]["stats"], [interval])

    def test_conflicting_rate_stops_without_replacing_earlier_measurement(self):
        stable(self.match, dict(purchase(), stats=[stat("音像文件", "每格均价", "41000")]))
        stable(self.match, dict(stage="线索记录", stats=[stat("音像制品", "每格均价", "41001")]))
        self.assertTrue(self.match.done)
        self.assertIn("冲突", self.match.status)
        self.assertEqual(len(self.log), 1)
        self.assertEqual(self.log[0]["state"]["group_facts"]["音像文件"]["per_cell"], 41000)

    def test_rejected_table_count_cannot_survive_via_duplicate_fields(self):
        stable(self.match, dict(purchase(), marks=[]))
        for count in ("2", "3", "3"):
            stable(self.match, dict(stage="表格", stats=[stat("工业制品", "件数", count)]))
        self.assertNotIn("category_counts", self.match.state)
        self.assertNotIn("group_facts", self.match.state)
        self.assertEqual(self.match.result["bid_cap"], 0)
        self.assertTrue(self.match.result["warnings"])
