"""Only confirmed, delivered full-group disclosures are exhaustive."""
import io
import json
import unittest
from unittest.mock import patch
from zipfile import ZipFile, is_zipfile

from PIL import Image

from .vision import ROOT, ScreenReader, confirmed_effects, revealed_ids


class RevealTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = ScreenReader()
        cls.addClassCleanup(delattr, cls, "reader")
        data = json.loads((ROOT / "auction-data-3.4.json").read_bytes())
        cls.cards = {row["id"]: row["text"] for row in data["clues"]}

    def effects(self, stage, *lines, **extra):
        frame = dict(stage=stage, confirmed_reveals=lines, **extra)
        return revealed_ids(self.reader.module, frame)

    def test_exact_catalogue_whitelist(self):
        allowed = {1001, 1002, *range(3001, 3006), *range(7001, 7007)}
        for key, text in self.cards.items():
            with self.subTest(key=key):
                self.assertEqual(self.effects("公共线索", text), [key] if key in allowed else [])

    def test_confirmed_receipt_required_per_offer(self):
        line = self.cards[3005]
        offer = dict(text=line, id=3005)
        self.assertFalse(self.effects("线索购买", line, offers=[offer]))
        self.assertFalse(self.effects("线索购买", offers=[dict(offer, obtained=True)]))
        self.assertFalse(self.effects("线索购买", line, offers=[offer, dict(
            text=self.cards[3001], id=3001, obtained=True)]))
        self.assertFalse(self.effects("线索购买", line, offers=[
            dict(offer, obtained=True, buy_enabled=True)]))
        self.assertEqual(self.effects("线索购买", line, offers=[dict(offer, obtained=True)]), [3005])
        for who, won in [(1, False), (2, True), (1, True)]:
            self.assertEqual(self.effects("线索拍卖", line, offers=[dict(offer, who=who, won=won)]),
                             [3005] if who == 1 and won else [])

    def test_only_full_category_information_implies_outline(self):
        full = self.cards[5004].format("工业物资")
        quality = self.cards[5002].format("收藏纪念", "日用服饰")
        self.assertEqual(self.effects("公共线索", full, quality), [7005])
        self.assertEqual(self.effects("线索购买", full, offers=[
            dict(text=full, id=5004, obtained=True)]), [7005])
        self.assertFalse(self.effects("公共线索", "已揭示所有A级藏品的品质。"))
        self.assertEqual(self.effects("公共线索", "已揭示所有藏品的轮廓与品质。"), [1001, 1002])

    def test_distinct_category_attributes_and_normalization(self):
        quality = self.cards[5001].format("音像文件")
        pair = self.cards[5002].format("工业物资", "服饰日用")
        full = self.cards[5004].format("战术装备")
        outline = self.cards[7005]
        result = dict(stage="公共线索", confirmed_reveals=[
            quality, pair, full, outline, outline, self.cards[7006],
            self.cards[2001], self.cards[5004], self.cards[1002]])
        ids, categories = confirmed_effects(self.reader.module, result)
        self.assertEqual(ids, [1002, 7002, 7005, 7006])
        self.assertEqual(categories, {
            "音像文件": sorted(["品质", "品类"]),
            "工业物资": sorted(["品类", "品质", "轮廓"]),
            "日用服饰": sorted(["品类", "品质", "轮廓"]),
            "战术装备": sorted(["品质", "品类", "轮廓", "完整信息"]),
        })
        self.assertEqual(list(categories), sorted(categories))
        self.assertEqual(confirmed_effects(self.reader.module, dict(
            stage="线索拍卖", offers=[dict(text=quality, won=True, who=2)],
            confirmed_reveals=[quality])), ([], {}))

    def test_record_source_identity_and_no_ocr_payload(self):
        role = "已揭示收藏纪念品类下全部藏品的品质和轮廓。"
        public, personal, auction = (self.cards[k] for k in (7001, 3002, 1002))
        other = self.cards[3005]
        result = dict(stage="线索记录", text=["不保存的内容"], offers=[dict(text=other, id=3005)],
                      confirmed_reveals=[role, public, public, personal, auction, other],
                      clue_sources={role: "角色", public: "公共", personal: "个人", auction: "竞拍"})
        with patch.object(self.reader.reader, "inspect", return_value=result):
            frame = self.reader.read(Image.new("RGB", (1280, 720)))
        self.assertEqual(frame["revealed_ids"], [1002, 3002, 7001, 7003])
        self.assertEqual(frame["skill_categories"], ["收藏纪念"])
        self.assertEqual(frame["category_reveals"], {
            "收藏纪念": sorted(["品质", "轮廓"]), "珠宝饰品": ["轮廓"]})
        self.assertNotIn("text", frame["offers"][0])
        self.assertNotIn("confirmed_reveals", frame)
        self.assertNotIn("clue_sources", frame)
        self.assertNotIn("text", frame)
        self.assertFalse(self.effects("结算", role))

    def test_delivered_cards_on_public_archive_frames(self):
        folder = ROOT.parent / "ZenlessZoneZero-Auction" / "data" / "replays"
        samples = [
            ("9978ea87eb9b835d1a820dfb", 12, "线索购买", 7004),
            ("333de9b19e02b9b6f71ed406", 43, "线索拍卖", 7005),
            ("4c05275725b19c7038571ba6", 5, "公共线索", 7004),
        ]
        for key, index, stage, clue in samples:
            path = folder / (key + ".zip")
            if not is_zipfile(path):
                self.skipTest("需要本地公开回放 ZIP")
            with self.subTest(stage=stage), ZipFile(path) as archive:
                replay = json.loads(archive.read("record.json"))["payload"]["replay"]
                image_id = replay["frames"][index]["image"]["$jpeg"]
                with Image.open(io.BytesIO(archive.read(f"images/{image_id}.jpg"))) as image:
                    frame = self.reader.read(image)
                self.assertEqual(frame.get("stage"), stage)
                self.assertEqual(frame.get("revealed_ids"), [clue])
                category = {7004: "音像文件", 7005: "工业物资"}[clue]
                self.assertEqual(frame.get("category_reveals"), {category: ["轮廓"]})

    def test_exact_maximum_receipts_on_public_archive_frames(self):
        folder = ROOT.parent / "ZenlessZoneZero-Auction" / "data" / "replays"
        samples = [("9fec938011723565a00ac120", 36, 16007),
                   ("9fec938011723565a00ac120", 40, None),  # leading bid only
                   ("9fec938011723565a00ac120", 41, 15007),
                   ("e80a99a9051ad0fd7c30755d", 11, 16006)]
        for key, index, clue in samples:
            path = folder / (key + ".zip")
            if not is_zipfile(path):
                self.skipTest("需要本地公开回放 ZIP")
            with self.subTest(index=index), ZipFile(path) as archive:
                replay = json.loads(archive.read("record.json"))["payload"]["replay"]
                image_id = replay["frames"][index]["image"]["$jpeg"]
                with Image.open(io.BytesIO(archive.read(f"images/{image_id}.jpg"))) as image:
                    frame = self.reader.read(image)
                self.assertEqual(frame.get("extreme_card"), clue)
                self.assertNotIn("confirmed_text", frame)
                self.assertFalse(any("text" in o for o in frame["offers"]))


if __name__ == "__main__":
    unittest.main()
