"""Late auction scenarios. All clicks target a mock and all frames are local."""
from unittest import TestCase
from unittest.mock import Mock

from PIL import Image

from .__main__ import live
from .large_raise import LARGE_RAISE_POINT
from .status import Monitor
from .test_final_options import END, minimum, timed
from .test_final_rebid import frame, match
from .test_session import stable
from .vision import ROOT, ScreenReader


def play_frames(m, frames):
    desk = Mock()
    desk.abort.is_set.return_value = desk.abort.wait.return_value = False
    desk.click.return_value = True
    desk.foreground.return_value = (1, 1, (0, 0, 1280, 720))
    desk.capture.side_effect = frames + [END]*3
    monitor = Monitor(True, False)
    monitor.emit = Mock()
    live(None, m, True, desk=desk, monitor=monitor)
    return [(c.args[1].name, c.args[1].cost) for c in desk.click.call_args_list]


class BidSpeedTests(TestCase):
    def test_stop_is_inclusive_for_both_modes_and_all_clicks_recheck(self):
        for mode, name in (("step","确认出价"), ("minimum","最低出价")):
            def create():
                return match(4000000,4000000,play=True,final_bid_mode=mode,final_stop_seconds=2)
            good = timed(preview=2000000,seconds=2)
            self.assertEqual(play_frames(create(), [good]*3), [(name,2000000)])
            for sec in (1, 0, -1, None, True):
                late = timed(preview=2000000,seconds=sec)
                self.assertEqual(play_frames(create(), [good]*2+[late]), [])
                self.assertIsNone(stable(create(),late))
        for stop in (0, 61, None, True, 1.2):
            with self.assertRaises(ValueError):
                match(final_stop_seconds=stop)
        with self.assertRaises(ValueError):
            minimum(minimum_bid_seconds=5,final_stop_seconds=6)

    def test_auction_at_2750k_reaches_3000k_with_two_seconds_left(self):
        # 1P has one attempt left and needs two preview adjustments.
        sequence = [timed(2750000, price, 2500000, 1, seconds)
                    for price, seconds in ((2500000,4),(2750000,3),(3000000,2))]
        frames = [f for f in sequence for _ in range(3)]
        expected = [("上调一档", 2750000), ("上调一档", 3000000)]
        for cutoff in (3,2):
            m = minimum(5000000, 3750000, minimum_bid_seconds=5, final_stop_seconds=cutoff)
            clicks = play_frames(m, frames)
            self.assertEqual(clicks, expected + ([("确认出价", 3000000)] if cutoff == 2 else []))

    def test_prepare_large_raise_before_window_then_verify_amount(self):
        # Close to cap, a single free +100万 reaches the next price.
        def quote(price, sec):
            return timed(3250000,price,2500000,1,sec,large_raise_enabled=True)
        m = minimum(minimum_bid_seconds=5)
        a = stable(m,quote(2500000,8))
        self.assertEqual((a.name, a.cost, (a.x,a.y)), ("上调大档",3500000,LARGE_RAISE_POINT))
        self.assertIsNone(stable(m,quote(3500000,6)))
        self.assertEqual(stable(m,quote(3500000,5)).name, "确认出价")
        inputs = [quote(2500000,8)]*3 + [quote(3500000,6)]*3 + [quote(3500000,5)]*3
        self.assertEqual(play_frames(minimum(minimum_bid_seconds=5), inputs),
                         [("上调大档",3500000),("确认出价",3500000)])

    def test_large_raise_never_overshoots_and_rechecks_button(self):
        big = frame(3250000,2500000,2500000,1,large_raise_enabled=True)
        dim = frame(3250000,2500000,2500000,1,large_raise_enabled=False)
        m = match(4000000,4000000,play=True)
        self.assertEqual(stable(m, dim).cost, 2750000)
        self.assertEqual(play_frames(m,[big]*2+[dim]), [])
        self.assertIsNone(stable(minimum(3499999), big))
        one = frame(3000000,2500000,2500000,1,large_raise_enabled=True)
        self.assertEqual(stable(match(4000000,4000000),one).name, "上调一档")
        rich = frame(2100000,600000,600000,4,500000,large_raise_enabled=True)
        self.assertEqual(stable(match(room="富豪场"),rich).cost,2600000)
        self.assertIsNone(stable(match(),dict(rich, wallet=2599999)))

    def test_fast_path_uses_only_unchanged_board_and_fresh_prices(self):
        path = ROOT.parent/"ZenlessZoneZero-Auction-Advisor/docs/screenshots/auto/final-outbid.png"
        if not (path.is_file() and (ROOT/"reader.onnx").is_file()):
            self.skipTest("可选终拍截图或视觉库缺失")
        reader = ScreenReader()
        self.addCleanup(reader.close)
        with Image.open(path) as window:
            image = window.crop((1,31,1921,1111)).convert("RGB")
        reader.reader.inspect = Mock(wraps=reader.reader.inspect)
        reader.reader.read_final_bid = Mock(wraps=reader.reader.read_final_bid)
        a, b, c = [reader.read(image) for _ in range(3)]
        self.assertEqual(reader.reader.read_final_bid.call_count,3)
        self.assertTrue(reader.reader.inspect.call_args.kwargs["saved_board"])
        self.assertEqual(a["marks"],c["marks"])
        self.assertEqual(a["final"],c["final"])
        self.assertEqual(a["roles"][0],c["roles"][0])
        self.assertEqual(a["wallet"],c["wallet"])
        self.assertEqual(a["spent"],c["spent"])
        c["marks"].clear()
        self.assertEqual(reader.read(image)["marks"],b["marks"])
        image.paste((255,255,255),(300,300,320,320))
        reader.read(image)
        self.assertFalse(reader.reader.inspect.call_args.kwargs.get("saved_board"))
        reader.reset_match()
        self.assertIsNone(reader._final_board)
