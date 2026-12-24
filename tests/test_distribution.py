"""Distribution uses precisely the simulated values displayed on the panel."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QPoint
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from auction import _distribution, predict
from auction.collection import Collector, snapshot
from panel_distribution import ValueDistribution
from panel_history import recent_matches
from panel_views import Views
from panel_widgets import DARK, LIGHT, Page, style


STATE = dict(room=50000, agent="叶瞬光", round=1)
BINS = dict(start=1_000_000, step=500_000, counts=[2, 6, 0, 2])
QUANTILES = dict(low=1_100_000, median=1_870_000, high=2_600_000)


class DistributionTests(TestCase):
    def test_fixed_edges_preserve_gaps_tails_and_repeated_draws(self):
        values = np.array([1000000, 1099999.9, 1100000, 1100000, 4000000])
        bins = _distribution(values)
        self.assertEqual(bins, dict(start=1000000, step=100000, counts=[2, 2] + [0]*28 + [1]))
        for span in (1, 30, 301, 3000, 3001, 8100050, 99999999):
            values = np.array([137, 137 + span/2, 137 + span])
            data = _distribution(values)
            self.assertLessEqual(len(data["counts"]), 31)
            self.assertEqual(sum(data["counts"]), 3)
            for v in values:
                self.assertGreater(data["counts"][int((v-data["start"])//data["step"])], 0)

    def test_distribution_is_from_final_attempt_and_survives_both_collection_modes(self):
        first = np.array([4000000, 5000000])
        final = np.array([1000000, 1100000, 1100000, 1100000, 3000000])
        with patch("auction.sampling.sample", side_effect=[(None, first, 3), (None, final, 75)]):
            result = predict(STATE)
        self.assertEqual(result["distribution"], _distribution(final))
        self.assertEqual(result["median"], 1100000)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.jsonl"
            for persist in (False, True):
                writer = Collector(path=path, persist=persist)
                event = writer("one", STATE, result, stage="线索购买")
                self.assertEqual(path.exists(), persist)
                self.assertEqual(snapshot(event)["result"]["distribution"], _distribution(final))
            saved = recent_matches(path)[0]["snapshots"][0]
            self.assertEqual(saved["result"]["distribution"], _distribution(final))
            self.assertNotIn("distribution", saved["state"])

    def test_identical_samples_do_not_imply_arithmetic_certainty(self):
        with patch("auction.sampling.sample", return_value=(None, np.full(100, 1234000.), 80)):
            flat = predict(STATE)
        self.assertEqual(flat["distribution"], dict(start=1234000, step=0, counts=[100]))
        self.assertTrue(flat["warnings"])
        self.assertEqual(flat["bid_cap"], 0)
        exact = predict(dict(STATE, known={"8002":50000.49, "cells":103}))
        self.assertEqual(exact["mode"], "算术锁价")
        self.assertNotIn("distribution", exact)


class ChartTests(TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"):
            cls.app = QApplication.instance() or QApplication([])

    def page(self, result, colors=LIGHT, width=414):
        ui = Views()
        ui.c = colors
        page = Page()
        self.addCleanup(page.close)
        page.setStyleSheet(style(colors))
        page.resize(width, 630)
        ui.estimate_details(page, dict(state=STATE, result=result))
        page.show()
        self.app.processEvents()
        self.assertFalse(page.grab().isNull())
        return page, page.findChild(ValueDistribution)

    def test_hover_shows_bucket_and_inclusive_tail(self):
        for colors, width in ((LIGHT,414), (DARK,620)):
            page, graph = self.page(dict(QUANTILES, distribution=BINS), colors, width)
            self.assertEqual(graph.peak, 1)
            self.assertEqual(graph.readout(1), ("150–200 万  60.0%", "≥ 150 万  80.0%"))
            self.assertTrue(graph.parent().rect().contains(graph.geometry()))
            area = graph._plot()
            for index in (0, 2, 3):
                pos = QPoint(int(area.left() + (index + .5)*area.width()/4), 62)
                QTest.mouseMove(graph, pos)
                self.app.processEvents()
                self.assertEqual(graph.hover, index)
            self.assertEqual(graph.readout(2), ("200–250 万  0.0%", "≥ 200 万  20.0%"))
            QTest.mouseMove(graph, QPoint(1, 1))
            self.assertIsNone(graph.hover)
            self.assertEqual(page.horizontalScrollBar().maximum(), 0)
            page.close()

    def test_only_draw_saved_data(self):
        for data in (None, {}, [], dict(BINS, step=0), dict(BINS, counts=[1, -1, 2]),
                     dict(BINS, counts=[True]), dict(BINS, counts=[4]*32)):
            _, chart = self.page(dict(QUANTILES, distribution=data))
            self.assertEqual(chart.counts, [])
            self.assertIn("分位数", chart.toolTip())
        point = dict(low=1000000, median=1000000, high=1000000)
        for result, expected in ((dict(point, mode="算术锁价"), "已锁定唯一箱值"),
                                 (dict(point, distribution=dict(start=1000000, step=0, counts=[75])),
                                  "仍需核实线索"), (point, "仅保存分位数"), ({}, "暂无分布数据")):
            page, chart = self.page(result)
            self.assertIsNone(chart)
            self.assertIn(expected, " ".join(label.text() for label in page.findChildren(QLabel)))
