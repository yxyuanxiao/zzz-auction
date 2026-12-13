"""No desktop or live matches. Quote rescans must not move the next card."""
import os
from unittest import TestCase
from unittest.mock import patch

from PySide6.QtWidgets import QApplication, QLabel

from panel_live_rush import LiveRush
from panel_views import Views
from panel_widgets import LIGHT, box, style


class LiveRushTests(TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"):
            cls.app = QApplication.instance() or QApplication([])

    def test_refresh_reuses_widgets_and_clears_hidden_calculations(self):
        ui = Views()
        ui.c = LIGHT
        hint = dict(decision="consider", reason="抢拍优势通过复核", fee=100000,
                    delta=56987, cap=2250000, rate=.21, rival_bid=1512000,
                    rush_net=351200, wait_net=294213, rush_dividend=18461,
                    recovery_rate=.53, response_threshold=.16)
        for compact, expanded in ((True,False), (False,False), (False,True)):
            with self.subTest(compact=compact, expanded=expanded):
                root, stack = box()
                self.addCleanup(root.close)
                root.setStyleSheet(style(LIGHT))
                root.resize(300 if compact else 385, 650)
                card = LiveRush(ui, compact=compact)
                below = QLabel("估价依据")
                stack.addWidget(card)
                stack.addWidget(below)
                stack.addStretch()
                root.show()
                if expanded:
                    card.toggle.click()
                self.app.processEvents()
                labels = card.findChildren(QLabel)
                y = below.y()
                for value in (hint, None, hint, dict(decision="pending", reason="核实中"),
                              hint, dict(decision="closed", reason="已出现抢拍公示")):
                    card.refresh(value)
                    self.app.processEvents()
                    self.assertEqual(card.findChildren(QLabel), labels)
                    self.assertEqual(below.y(), y)
                    if not compact:
                        self.assertEqual(card.details.isVisible(), expanded)
                    text = " ".join(w.text()+w.toolTip()+w.accessibleName() for w in labels)
                    self.assertEqual("可考虑抢拍" in text, value is hint)
                    self.assertEqual("+56,987" in text, value is hint)
                    if value is not hint:
                        for stale in ("AI 抢拍建议","抢拍优势通过复核","100,000","2,250,000",
                                      "21%","1,512,000","351,200","18,461","16%"):
                            self.assertNotIn(stale, text)
