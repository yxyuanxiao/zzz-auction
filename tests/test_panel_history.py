import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from panel_history import auto_events, recent_matches, summarize


def event(mid, minute, *, turn=1, stage="线索购买", median=1700, actual=None, **kw):
    row = dict(match_id=mid, source="screen", state={"round": turn},
               result={"median": median, "mean": 12345}, stage=stage, actual=actual,
               event="settlement" if actual is not None else "snapshot",
               ts=f"2026-12-12T19:{minute:02d}:02+08:00")
    row.update(kw)
    return row


class PanelHistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "matches.jsonl"

    def write(self, *events):
        with self.log.open("wb") as f:
            for row in events:
                f.write(row if isinstance(row, bytes)
                        else json.dumps(row, ensure_ascii=False).encode() + b"\n")

    def test_empty_unreadable_rows_and_manual_entries(self):
        self.assertEqual(recent_matches(self.log), [])
        self.assertFalse(self.log.exists())
        self.write(event("real", 1), b"bad json\n", b"\xff\n", b"[]\n",
                   event("manual", 2, source="panel"), event("vendor", 3, source="import"),
                   event("legacy", 4, source=None, event=None), event("stopped", 5, event="stop"),
                   event("invalid", 6, state=[]), event("missing", 7, match_id=None),
                   event("clicked", 8, event="action"), b"{" + b"x" * 1_100_000 + b"\n",
                   b'{"match_id":"unfinished"')
        before = self.log.read_bytes()
        game, = recent_matches(self.log)
        self.assertEqual(game["match_id"], "real")
        self.assertIsNone(game["settlement"])
        self.assertEqual([x["match_id"] for x in auto_events(self.log)],
                         ["clicked", None, "legacy", "real"])
        self.assertEqual(recent_matches(self.log, limit=0), [])
        self.assertEqual(self.log.read_bytes(), before)

    def test_order_and_last_pre_auction_snapshot(self):
        first = event("a", 1, note="跨分块" * 10000)
        last = event("a", 2, turn=5, stage="最终拍卖", median=1350)
        receipt = event("a", 4, actual=1500, median=1500, won=True, net=0)
        self.write(first, last, event("b", 3), event("a", 3, event="action"),
                   receipt, receipt, event("b", 4, source="panel", actual=2000), event("c", 5))
        c, a, b = recent_matches(self.log)
        self.assertEqual([c["match_id"], a["match_id"], b["match_id"]], ["c", "a", "b"])
        self.assertEqual(a["snapshots"], [first, last])
        self.assertIs(a["last"], a["snapshots"][-1])
        self.assertEqual(a["settlement"], receipt)
        self.assertEqual(a["ts"], receipt["ts"])
        self.assertIsNone(b["settlement"])
        self.assertEqual(summarize([a, b])["mae"], 150)

    def test_long_game_keeps_last_observation_of_earlier_stages(self):
        self.write(event("older", 0), event("long", 1), event("long", 2),
                   event("long", 3, stage="公共线索"), event("long", 4, turn=2),
                   *(event("long", 5, turn=5, stage="最终拍卖", seq=n) for n in range(90)),
                   event("long", 6, actual=2000), event("orphan", 7, actual=2500))
        game, = recent_matches(self.log, limit=1)
        self.assertEqual(game["settlement"]["actual"], 2000)
        rows = game["snapshots"]
        self.assertEqual(len(rows), 60)
        self.assertEqual(rows[:3], [event("long", 2), event("long", 3, stage="公共线索"),
                                    event("long", 4, turn=2)])
        self.assertEqual([r["seq"] for r in rows[3:]], list(range(33, 90)))

    def test_independent_counts_and_missing_values(self):
        self.write(event("a", 1), event("a", 2, actual=2000, won=False, net=200),
                   event("b", 3, median=None), event("b", 4, actual=1800, won=True, expense=900),
                   event("c", 5), event("c", 6, actual=1600, won=1, net=-250),
                   event("d", 7), event("d", 8, actual=0, net=100),
                   event("e", 9), event("e", 10, actual=1700, net=0),
                   event("f", 11), event("f", 12, actual=1700, net=False), event("g", 13))
        self.assertEqual(summarize(recent_matches(self.log)), dict(
            finished=5, won=1, known=2, profit=-50, profit_count=3, mae=100, mae_count=4,
            trend=[("19:02", 200), ("19:04", None), ("19:06", -250),
                   ("19:10", 0), ("19:12", None)]))
        empty = summarize([])
        self.assertIsNone(empty["profit"])
        self.assertIsNone(empty["mae"])
        self.assertEqual(empty["trend"], [])

    def test_latest_seven_settlements_have_chronological_order(self):
        self.write(*(row for i in range(11)
                     for row in (event(str(i), i), event(str(i), i, actual=1800, net=i))),
                   event("live", 13))
        stats = summarize(recent_matches(self.log))
        self.assertEqual(stats["finished"], 11)
        self.assertEqual(stats["trend"], [(f"19:{i:02d}", i) for i in range(4, 11)])


if __name__ == "__main__":
    unittest.main()
