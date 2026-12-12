"""Only synthetic controls and archived screenshots, no live window or input."""
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from auction.metadata import REF
from . import navigation as nav
from .vision import ROOT, ScreenReader

ARCHIVE = REF / "ZenlessZoneZero-Auction-Advisor" / "docs" / "screenshots"


class NavigationTests(TestCase):
    def setUp(self):
        self.im = np.zeros((800, 1280, 3), np.uint8)
        self.reader = SimpleNamespace(evidence=SimpleNamespace(extra={}))
        self.words = {}
        ocr = patch.object(nav, "_text", side_effect=lambda im, reader, box, *args: self.words.get(box, ""))
        ocr.start()
        self.addCleanup(ocr.stop)

    def result(self, stage=None):
        return nav.navigation(self.im, self.reader, stage)

    def check(self, x, y, green=True):
        cv2.circle(self.im, (x,y), 11, (0,210,0) if green else (0,0,210), -1)

    def lobby(self, room):
        self.words.update({
            (119,56,218,90): "拍卖大亨", (1109,708,1205,746): "匹配",
            (600,423,680,451): "新贵场", (614,503,690,527): "50,000",
            (912,423,992,451): "富豪场", (926,503,1022,527): "100,000",
            (917,711,1064,740): "9898989/"+str(nav._ROOMS[room][1]),
            (1150,536,1230,564): "品类揭示",
        })
        x = nav._ROOMS[room][0]
        cv2.rectangle(self.im, (x-140,235), (x+140,457), (10,213,185), 5)

    def test_ticket_matches_highlight_and_unlocked_card(self):
        self.lobby("富豪场")
        out = self.result("选场")
        self.assertEqual(out["selected_room"], "富豪场")
        self.assertEqual(out["selected"], "叶瞬光")
        self.assertIn("match_button", out)
        self.assertNotIn("9898989", str(out))
        self.words[917,711,1064,740] = "9898989/50000"
        self.assertNotIn("match_button", self.result())
        self.words[926,503,1022,527] = "LOCKED"
        self.assertNotIn("富豪场", self.result()["room_buttons"])
        self.words[1109,708,1205,746] = "取消匹配"
        self.assertEqual(self.result(), {"stage":"匹配中", "queue_active":True})

    def test_portrait_conflict_unreadable_role_and_occupied_stage(self):
        self.lobby("新贵场")
        with patch.object(nav, "_portrait", return_value="妮可"):
            self.assertNotIn("match_button", self.result())
        self.words[1150,536,1230,564] = "轮廓透视"
        self.assertIn("role_button", self.result())
        self.assertNotIn("match_button", self.result())
        self.words[1150,536,1230,564] = ""
        self.assertNotIn("match_button", self.result())
        for stage in ("角色选择", "线索购买", "最终拍卖", "查看盘面"):
            self.assertFalse(self.result(stage))
        self.assertFalse(nav.navigation(self.im[40:-40], self.reader, None))

    def test_ready_over_lobby_requires_self_badge_and_distinct_button_labels(self):
        self.lobby("新贵场")
        self.im[260:345,80:380] = (90,220,240)
        self.words.update({(540,251,743,303):"匹配成功", (579,332,704,366):"新贵场",
                           (509,550,587,590):"拒绝", (698,550,807,590):"准备"})
        self.check(467,567,False)
        self.check(670,567)
        with patch.object(nav, "_portrait", return_value="叶瞬光"):
            self.assertNotIn("ready_button", self.result("选场"))
            self.check(365,435,False)
            match = self.result("选场")
            self.assertEqual(match["stage"], "匹配成功")
            self.assertEqual(match["ready_button"], (751,567))
            self.assertNotIn("match_button", match)
            for label in ("已准备", "取消准备", "确认"):
                self.words[698,550,807,590] = label
                self.assertNotIn("ready_button", self.result())
            self.words[540,251,743,303] = ""
            self.assertEqual(self.result("选场"), {"stage":"匹配中"})

    def test_settlement_and_conversion_are_distinct_actions(self):
        self.words[605,615,675,644] = "下一步"
        self.assertFalse(self.result())
        self.assertIn("next_button", self.result("结算"))
        self.words[605,615,675,644] = "返回大厅"
        self.assertIn("return_button", self.result("结算"))
        self.words[605,615,675,644] = "确认"
        self.assertFalse(self.result("结算"))
        self.check(670,594)
        self.words.update({(328,281,530,313):"选择物品，放入研究站仓库",
                           (666,240,949,269):"未选择的物品也转化为竞拍硬币",
                           (497,578,602,609):"前往仓库",(716,576,796,610):"下一步"})
        self.assertNotIn("loot_button", self.result())
        cv2.circle(self.im, (405,344), 11, (0,218,206), 3)
        self.assertEqual(self.result(), {"stage":"战利品选择", "loot_button":(752,594)})
        self.words[716,576,796,610] = "放入仓库"
        self.assertNotIn("loot_button", self.result())
        self.words[716,576,796,610] = "下一步"
        self.im[341:347,402:408] = 255
        self.assertNotIn("loot_button", self.result())

    def test_conversion_needs_only_specific_message_and_two_aligned_controls(self):
        self.check(467,460,False)
        self.check(670,460)
        self.im[380:398,440:840] = 255
        self.words.update({(504,444,604,476):"取消", (704,444,805,476):"确认",
                           (436,375,845,403):"未选择任何物品将转化为竞拍硬币"})
        self.assertEqual(self.result(), {"stage":"转化确认","convert_button":(753,460)})
        for bad in ("放弃购买线索", "确认支付", "未选择物品，出售后转化为竞拍硬币", "未选择物品"):
            self.words[436,375,845,403] = bad
            self.assertNotIn("convert_button", self.result())
        self.words[436,375,845,403] = "未选择任何物品将转化为竞拍硬币"
        del self.words[504,444,604,476]
        self.assertNotIn("convert_button", self.result())

    def test_coin_receipt_rejects_other_reward_popups(self):
        self.check(568,527)
        self.words.update({(590,301,690,343):"获得", (598,445,682,473):"竞拍硬币",
                           (606,510,707,545):"确认"})
        self.assertEqual(self.result(), {"stage":"硬币领取","claim_button":(651,527)})
        for bad in ("其他奖励", "竞拍硬币不足", "确认消耗竞拍硬币"):
            self.words[598,445,682,473] = bad
            self.assertFalse(self.result())


@skipUnless((ARCHIVE/"00-d-lobby-elite.png").exists() and (ROOT/"reader.onnx").exists(),
            "未安装独立回放及视觉库")
class ArchivedNavigation(TestCase):
    def test_normalized_1440p_lobby_popup_and_loot(self):
        reader = ScreenReader()

        def frame(name, stage):
            with Image.open(ARCHIVE/(name+".png")) as src:
                game = np.asarray(src.crop((1,31,1921,1111)).convert("RGB"))[:,:,::-1]
            bgr = cv2.resize(game,(2560,1440),interpolation=cv2.INTER_LINEAR)
            im = reader.module.normalize(bgr)
            return nav.navigation(im,reader.reader,stage)

        lobby = frame("00-d-lobby-elite","选场")
        self.assertEqual((lobby["selected_room"],lobby["selected"]),("新贵场","叶瞬光"))
        self.assertEqual(lobby["room_buttons"],{"新贵场":(640,435)})
        self.assertEqual(lobby["match_button"],(1153,726))
        other = frame("00-a-lobby","选场")
        self.assertEqual(other["selected_room"],"大众场")
        self.assertNotIn("match_button",other)
        self.assertEqual(frame("00-b-match-ready","选场"),
                         {"stage":"匹配成功","selected":"叶瞬光","selected_room":"大众场"})
        self.assertFalse(frame("00-e-venue-locked",None))
        self.assertIn("next_button",frame("07-result-won","结算"))
        self.assertIn("next_button",frame("08-result-lost","结算"))
        self.assertIn("loot_button",frame("auto/loot-diamonds",None))
