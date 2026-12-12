"""Reader lifecycle and input parity without loading ONNX or capturing a window."""
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from .vision import ScreenReader


class ReaderMemoryTests(TestCase):
    def setUp(self):
        self.module, self.vision = Mock(), Mock()
        with patch("automation.vision.load_reader", return_value=(self.module, self.vision)):
            self.reader = ScreenReader()

    def test_crop_requires_recording_and_confirmed_receipt(self):
        import cv2
        im = np.zeros((800,1280,3),dtype=np.uint8)
        im[231:579,589:1005] = (32,95,200)
        self.module.normalize.return_value = im
        receipt = dict(stage="结算",final_ready=True,total=2100000)
        self.vision.inspect.return_value = receipt
        with patch("automation.settlement_board.read_settlement_board",return_value={"status":"partial"}) as read:
            self.assertNotIn("_board_png",self.reader.read_bgr(im))
            self.reader.collect_boards = True
            self.vision.inspect.return_value = dict(receipt,final_ready=False)
            self.assertNotIn("_board_png",self.reader.read_bgr(im))
            self.vision.inspect.return_value = dict(receipt,stage="选场")
            self.assertNotIn("_board_png",self.reader.read_bgr(im))
            read.assert_not_called()
            self.vision.inspect.return_value = receipt
            out = self.reader.read_bgr(im)
            data = np.frombuffer(out["_board_png"],dtype=np.uint8)
            np.testing.assert_array_equal(cv2.imdecode(data,cv2.IMREAD_COLOR),im[231:579,589:1005])
            self.assertIs(read.call_args.kwargs["sprites"],self.vision.gold_art.refs)
            self.assertEqual(out["settlement_board"]["status"],"partial")
            read.side_effect = MemoryError
            with patch("cv2.imencode",side_effect=MemoryError):
                out = self.reader.read_bgr(im)
            self.assertEqual(out["total"],2100000)
            self.assertEqual(out["settlement_board"]["status"],"unavailable")
            self.assertNotIn("_board_png",out)

    def test_reset_keeps_session_and_templates_but_forgets_last_match(self):
        v = self.vision
        session, assets, sprites = v.reader.session, v.assets, v.gold_art.refs
        v.own_only = True
        self.reader.receipts = 3
        v.manual_roles = ["叶瞬光"]
        v.receipt_board = v.board_pixels = object()
        v.receipt_candidate = (2200000, 50000, True, 2150000)
        v.board_marks = [{"x": 1}]
        v.evidence.faces = {0: "叶瞬光"}
        v.reader.cache = {1: "下一步"}
        v.gold_art.cache = {1: "珠宝饰品"}
        with patch("automation.vision.load_reader") as load:
            self.reader.reset_match()
        load.assert_not_called()
        self.assertIs(self.reader.reader, v)
        self.assertIs(v.reader.session, session)
        self.assertIs(v.assets, assets)
        self.assertIs(v.gold_art.refs, sprites)
        self.assertTrue(v.own_only)
        self.assertEqual(self.reader.receipts, 0)
        self.assertIsNone(v.manual_roles)
        self.assertIsNone(v.receipt_board)
        self.assertIsNone(v.receipt_candidate)
        self.assertIsNone(v.board_pixels)
        self.assertEqual(v.board_marks, [])
        self.assertFalse(v.evidence.faces or v.reader.cache or v.gold_art.cache)
        v.evidence.clue.cache_clear.assert_called_once_with()
        v.gold_art.red_icon_category.cache_clear.assert_called_once_with()

    def test_bgr_and_pil_share_normalization_and_receipt_tracking(self):
        image = Image.new("RGBA", (16, 9), (13, 55, 78, 255))
        bgr = np.full((9, 16, 3), (78, 55, 13), dtype=np.uint8)
        normalized = object()
        self.module.normalize.return_value = normalized
        self.vision.inspect.side_effect = lambda frame: {"stage": "结算", "text": ["raw"]}
        expected = {"stage": "结算", "revealed_ids": [], "category_reveals": {}}
        self.assertEqual(self.reader.read(image), expected)
        np.testing.assert_array_equal(self.module.normalize.call_args.args[0], bgr)
        self.assertEqual(self.reader.read_bgr(bgr), expected)
        self.assertIs(self.module.normalize.call_args.args[0], bgr)
        self.assertEqual(self.module.normalize.call_count, 2)
        self.assertEqual(self.vision.inspect.call_count, 2)
        self.assertTrue(all(call.args[0] is normalized for call in self.vision.inspect.call_args_list))
        self.assertEqual(self.reader.receipts, 2)
