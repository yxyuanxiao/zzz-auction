"""Current-frame amount recovery on normalized, synthetic clue screens."""
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from .vision import ScreenReader, _retry_clue_amounts


class AmountTests(TestCase):
    def setUp(self):
        self.im = np.zeros((800,1280,3),dtype=np.uint8)
        self.im[155:171,978:997] = (210,140,20)  # currency icon
        self.im[155:171,1009:1070] = 232
        self.im[69:83,1051:1125] = 232
        self.ocr = Mock()

    def test_missing_spent_at_five_digits(self):
        for value in (10000,13000):
            with self.subTest(value=value):
                result = dict(wallet=170500)
                self.ocr.read.side_effect = [
                    (f"{value:,}",.98), ("",0), (str(value),.95)]
                _retry_clue_amounts(self.im, self.ocr, result)
                self.assertEqual(result, dict(wallet=170500,spent=value))
                self.assertEqual(len({c.args[0].shape for c in self.ocr.read.call_args_list}),3)

    def test_wallet_requires_consensus_and_never_uses_previous_frame(self):
        result = dict(wallet=None, spent=0)
        self.ocr.read.side_effect = [("1，423，120",.99),("1423120",.90),("",0)]
        _retry_clue_amounts(self.im,self.ocr,result)
        self.assertEqual(result,dict(wallet=1423120, spent=0))
        self.ocr.read.reset_mock()
        _retry_clue_amounts(self.im,self.ocr,result)
        self.ocr.read.assert_not_called()
        for last in (("1423120",.85),("1,423,121",.98),("1423,120",.93),("1.42M",.99)):
            self.ocr.read.side_effect = [("1423120",.99),("",0),last]
            other = dict(wallet=None,spent=0)
            _retry_clue_amounts(self.im,self.ocr,other)
            self.assertIsNone(other["wallet"])

    def test_conflicting_invalid_and_off_grid_amounts_are_rejected(self):
        for reads in [
            [("10,000",.99),("10000",.93),("18,000",.85)],
            [("13,100",.99)]*3, [("10.000",.97)]*3, [("00,000",.97)]*3,
            [("1,000",.99),("1,000",.80),("1,000",.77)],
        ]:
            self.ocr.read.side_effect = reads
            result = dict(wallet=20000,spent=None)
            _retry_clue_amounts(self.im,self.ocr,result)
            self.assertIsNone(result["spent"])

    def test_missing_coin_or_clipped_digits_abstain(self):
        self.im[155:171,978:997] = 0
        self.im[70:75,1040:1051] = 255
        result = dict(wallet=None,spent=None)
        _retry_clue_amounts(self.im,self.ocr,result)
        self.ocr.read.assert_not_called()
        self.assertEqual(result,dict(wallet=None,spent=None))

    def test_recovery_is_limited_to_clue_phases(self):
        module, vision = Mock(), Mock()
        module.normalize.return_value = self.im
        with patch("automation.vision.load_reader", return_value=(module,vision)):
            screen = ScreenReader()
        vision.reader.read.return_value = ("13,000",.99)
        vision.evidence.clock_seconds.return_value = 12
        for stage in ("线索购买","公共线索","线索拍卖"):
            vision.inspect.return_value = dict(stage=stage,spent=None,wallet=40000)
            self.assertEqual(screen.read_bgr(self.im)["spent"],13000)
        vision.inspect.return_value = dict(stage="最终拍卖",spent=None,wallet=None)
        vision.read_records.return_value = False
        vision.reader.read.reset_mock()
        self.assertEqual(screen.read_bgr(self.im),{})
        vision.reader.read.assert_not_called()
