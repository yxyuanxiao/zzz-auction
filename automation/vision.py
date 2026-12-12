"""Bridge to the separate checkout of Nerou2/auction-price-solver @ 06f729c."""
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "references" / "auction-price-solver"
# Pin only the parts of the external reader used below. Do not run its launcher.
HASHES = {
    "auction-data-3.4.json": "ad53852f2cca334bf37338c036ff4feb18ae8447b063573729fa5c4e1c535816",
    "calculator_space.py": "63d27b80343bad0719a5fccd9ad5b7272bfefcc538132f0ef12149be616f0521",
    "category_evidence.py": "5426ba4cb6989ef1f78b176bbba34fce366c4daf702942d403757eb7dba9b67b",
    "clue_rules.py": "9be7e370bc71d2b32ef04463739a1f1a3a9578e3f78822d67c692fe393213811",
    "evidence.npz": "49d9d14e6623d42140f6769d5c70fd289bfae3e8818881832e9e717faa0b6da4",
    "evidence.py": "a0d431aabf5b454d53ddcee1ab1c819c6802a6fd8f7ac29dc8d73d74b80b56d5",
    "gold-icons.npz": "7e39c78e90f408ae8edeebb7887ecc9d54ffcfd931d756717f9589be6eeb806b",
    "gold_art.py": "553f316684284b17a6102e92d9ac6ab9e0be52750017ecf5aff491c90b151fcc",
    "reader.onnx": "897a3ededb38fee0dae2c1ccee38241f37df202c9509e3abca02e9217c5ee615",
    "templates.npz": "dd8b15ff5777a81691e72829801112e23203ef72c85ce604b314d534cf2ccdf5",
    "vision.py": "d712015a12b9f6cd2db908f70cf9ed03b15f3087da63bfde5d2c76339dcd75d7",
}

# Catalogue order differs from the category order used for numeric clues.
OUTLINE_IDS = {
    "珠宝饰品": 7001, "战术装备": 7002, "收藏纪念": 7003,
    "音像文件": 7004, "工业物资": 7005, "日用服饰": 7006,
}
CATEGORY_FIELDS = frozenset(("品类", "品质", "轮廓", "完整信息"))


def confirmed_effects(module, result):
    """Map confirmed deliveries to catalogue IDs and per-category attributes.

    This establishes what was revealed, not that all corresponding icons have
    been read. In particular an outline need not identify an item's grade.
    """
    stage = result.get("stage")
    if stage not in ("线索记录", "公共线索", "线索购买", "线索拍卖"):
        return [], {}
    delivered = set()
    if stage in ("线索购买", "线索拍卖"):
        for offer in result.get("offers", ()):
            own = (offer.get("obtained") and not offer.get("buy_enabled")
                   if stage == "线索购买" else offer.get("won") and offer.get("who") == 1)
            if own and offer.get("text"):
                # The offer ID alone is a fuzzy match against the *preview*.
                delivered.add(offer["text"])
    effects, categories = set(), {}
    for line in result.get("confirmed_reveals", ()):
        if stage in ("线索购买", "线索拍卖") and line not in delivered:
            continue
        if stage == "线索记录" and result.get("clue_sources", {}).get(line) not in (
                "角色", "个人", "公共", "竞拍"):
            continue
        grade = module.grade_reveal(line)
        if grade:
            scope, fields = grade
            if scope == "全部":
                if "轮廓" in fields:
                    effects.add(1001)
                if "品质" in fields:
                    effects.add(1002)
            elif scope in tuple("CBASZ") and "轮廓" in fields:
                effects.add(3001 + "CBASZ".index(scope))
        # A resolved 5004 names its category and grants full information.
        # The random 5001/5002 receipts grant no outlines.
        for cat, fields in module.reveal_message(line).items():
            if cat == "服饰日用":
                cat = "日用服饰"
            fields = CATEGORY_FIELDS.intersection(fields)
            if cat not in OUTLINE_IDS or not fields:
                continue
            categories.setdefault(cat, set()).update(fields)
            if "轮廓" in fields:
                effects.add(OUTLINE_IDS[cat])
    return sorted(effects), {cat: sorted(categories[cat]) for cat in sorted(categories)}


def revealed_ids(module, result):
    return confirmed_effects(module, result)[0]


def load_reader():
    for name, expected in HASHES.items():
        data = (ROOT / name).read_bytes()
        if name.endswith((".py", ".json")):
            data = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"视觉库版本不匹配（{name}），需要 Nerou2 的 06f729c。")
    # The external modules import their siblings by top-level name.
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.append(str(ROOT))
    try:
        for name in HASHES:
            if name.endswith(".py"):
                spec = importlib.util.find_spec(name[:-3])
                if not spec or Path(spec.origin).resolve() != (ROOT / name).resolve():
                    raise RuntimeError(f"视觉模块路径冲突 {name}")
        module = importlib.import_module("vision")
        reader = module.Vision(ROOT)
        reader.own_only = True
        return module, reader
    finally:
        sys.path.remove(str(ROOT))
        sys.dont_write_bytecode = old


def unobscured(module, image, rows, marks):
    """Check every unaccounted-for cell against the game's dark slot texture.

    Some JPEG replays have slightly brighter empty slots (mean ~22); relying
    on the number of parsed items alone would miss occluded or dim icons.
    """
    import numpy as np
    if rows != 10 or not marks:
        return False
    empty = np.ones((10, 12), dtype=bool)
    for m in marks:
        x, y, w, h = m["x"]-1, m["y"]-1, m["w"] or 1, m["h"] or 1
        if not (0 <= x <= 12-w and 0 <= y <= 10-h and empty[y:y+h, x:x+w].all()):
            return False
        empty[y:y+h, x:x+w] = False
    y, x = np.nonzero(empty)
    if not len(x):
        return False
    yy = np.rint(module.Y0 + y * module.DY).astype(int)
    xx = np.rint(module.X0 + x * module.DX).astype(int)
    offsets = np.arange(6, 38, 2)
    cells = image[yy[:, None, None] + offsets[None, :, None],
                  xx[:, None, None] + offsets[None, None, :]].reshape(len(x), -1)
    means = cells.mean(axis=1)
    return bool(cells.max() <= 32 and means.min() >= 4 and means.max() <= 24
                and cells.std(axis=1).min() >= .6)


class ScreenReader:
    """Return a compact, JSON-serializable snapshot. No screenshots are retained."""

    def __init__(self):
        self.module, self.reader = load_reader()
        data = json.loads((ROOT / "auction-data-3.4.json").read_bytes())
        self.prices = {row["id"]: row["price"] for row in data["items"]}
        self.receipts = 0

    def reset_match(self):
        """Drop match observations while keeping the OCR session and templates."""
        self.receipts = 0
        vision = self.reader
        vision.manual_roles = None
        vision.receipt_board = vision.receipt_candidate = None
        vision.board_pixels = None
        vision.board_marks = []
        vision.evidence.faces.clear()
        vision.reader.cache.clear()
        vision.gold_art.cache.clear()
        # The pinned reader memoizes these methods at class scope. Their
        # keys include recognized text or raw icon pixels from the last game.
        vision.evidence.clue.cache_clear()
        vision.gold_art.red_icon_category.cache_clear()

    def read(self, image):
        import numpy as np
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        return self.read_bgr(np.asarray(rgb)[:, :, ::-1])

    def read_bgr(self, bgr):
        """Accept OpenCV frames directly, including pre-scaled 1280×720 frames."""
        import cv2
        im = self.module.normalize(bgr)
        del bgr
        r = self.reader.inspect(im) or {}
        stage = r.get("stage")
        self.receipts = self.receipts + 1 if stage == "结算" else 0
        if (stage == "结算" and not r.get("final_ready")
                and self.receipts >= 3 and r.get("warehouse_visible")):
            # A return to another seat can be unreadable. The winner's invoice
            # can still establish value without guessing our own win or profit.
            from evidence import receipt_signed
            text, confidence = self.reader.reader.read(im[615:644, 605:675])
            value = self.module.receipt_amount(self.reader.reader, 255 - im[363:383, 296:394])
            expense = self.module.receipt_amount(self.reader.reader, 255 - im[363:383, 441:541])
            pnl = receipt_signed(self.reader.reader, im[425:452, 350:482])
            if (text == "下一步" and confidence >= .85 and value and expense
                    and value % 50 == 0 and value - expense == pnl):
                r.update(total=value, final_ready=True)
        if stage == "角色选择":
            # The name labels move with the scrollbar. A portrait can still be
            # visible when its name has scrolled outside the list's viewport.
            template = self.reader.evidence.extra["face_叶瞬光_select"]
            gray = cv2.cvtColor(im[254:612, 230:695], cv2.COLOR_BGR2GRAY)
            scores = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score >= .90:
                r["available"]["叶瞬光"] = (230+x+47, 254+y+36)
        if stage == "线索购买" and r.get("own_category_banner"):
            r["roles"][0] = "叶瞬光"
        if stage == "最终拍卖" and r.get("wallet") is None:
            # The drawer can leave the final-auction title visible. Never
            # replace the saved pre-bid board with a partially occluded one.
            out = {"stats": [], "text": []}
            if self.reader.read_records(im, out, read_tiles=False):
                r, stage = out, "线索记录"
                r["stage"] = stage
            else:
                return {}
        if stage == "最终拍卖":
            # Only the actual confirm button can submit a bid. Never click a blind
            # minimum-price button whose effect might race a concurrent bidder.
            label, confidence = self.reader.reader.read(im[682:726, 1000:1198])
            r["confirm_bid"] = label == "确认出价" and confidence >= .90
            f = r["final"]
            if f.get("highest") is None:
                # Tighter crop excludes the rank badge; only accept complete
                # monetary-format strings on the expected price grid.
                values = []
                for a, b in ((1036, 1136), (1038, 1139)):
                    text, cf = self.reader.reader.read(im[220:248, a:b])
                    if cf >= .89 and re.fullmatch(r"\d{1,3}(,\d{3})+", text):
                        values.append(int(text.replace(",", "")))
                if len(values) == 2 and len(set(values)) == 1:
                    f["highest"] = values[0]
            text, confidence = self.reader.reader.read(im[546:589, 931:1048])
            f["raise_enabled"] = confidence >= .90 and text == f"+{f.get('step', 0):,}"
        if stage == "线索购买":
            label, confidence = self.reader.reader.read(im[682:726, 1000:1198])
            r["can_continue"] = label == "继续" and confidence >= .90
            for offer, top in zip(r.get("offers", []), (201, 346, 493)):
                roi = im[top+106:top+132, 1096:1153]
                label, confidence = self.reader.reader.read(roi)
                check, quality = self.reader.reader.read(
                    cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
                offer["buy_enabled"] = (label == check == "购买" and confidence >= .78
                                        and max(confidence, quality) >= .90)
        if stage == "线索拍卖":
            for offer, top in zip(r.get("offers", []), (201, 346, 493)):
                label, confidence = self.reader.reader.read(im[top+105:top+132, 1072:1189])
                offer["bid_enabled"] = label == "竞价" and confidence >= .90
            r["shop_seconds"] = self.reader.evidence.clock_seconds(im)
        marks = r.get("marks") or ()
        if stage in ("线索购买", "公共线索", "线索拍卖", "最终拍卖"):
            r["unobscured"] = unobscured(self.module, im, r.get("rows"), marks)
        if stage == "线索记录":
            # Only the player's own verified skill receipts. Exclude personal,
            # public and auction clues, and do not keep the raw OCR text.
            r["skill_categories"] = sorted({
                cat for line in r.get("confirmed_reveals", [])
                if r.get("clue_sources", {}).get(line) == "角色"
                for cat, fields in self.module.reveal_message(line).items()
                if fields == {"轮廓", "品质"}})
        if stage:
            r["revealed_ids"], r["category_reveals"] = confirmed_effects(self.module, r)
        for offer in r.get("offers", ()):
            offer.pop("text", None)
        for m in marks:
            if m["id"] in self.prices:
                m["price"] = self.prices[m["id"]]
            if m.get("confirmed_dashed"):
                m["confirmed_dashed"] = self.module.exposed_tile(im, m)
        keys = ("stage", "turn", "marks", "offers", "stats", "roles", "spent", "wallet",
                "final", "total", "own_won", "net", "own_expense", "final_ready",
                "selected", "available", "confirm", "confirm_bid", "shop_seconds",
                "can_continue", "own_category_banner", "unobscured", "skill_categories",
                "revealed_ids", "category_reveals")
        return json.loads(json.dumps({k: r[k] for k in keys if k in r},
                                     default=lambda value: value.item()))
