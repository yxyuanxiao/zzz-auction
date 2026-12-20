"""Bridge to the separate checkout of Nerou2/auction-price-solver @ 06f729c."""
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

from app_paths import BUNDLE_ROOT
from .bid_rejection import rejection_state
from .extremes import extreme_receipt
from .large_raise import large_raise_enabled
from .minimum_button import minimum_available
from .rush_button import rush_available
from .z_preview import mark_z_preview

ROOT = BUNDLE_ROOT / "references" / "auction-price-solver"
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


def _read_amount(reader, roi):
    """Require two agreeing, high-confidence reads of an unclipped digit line."""
    import cv2
    import numpy as np

    if not roi.size:
        return None
    y, x = np.nonzero(roi.min(axis=2) > 155)
    if (not len(x) or x.min() == 0 or x.max() == roi.shape[1]-1
            or y.min() == 0 or y.max() == roi.shape[0]-1 or y.max()-y.min() < 7):
        return None
    values = []
    for scale in (1.5, 2, 3):
        text, confidence = reader.read(cv2.resize(
            roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
        if confidence < .80:
            continue
        text = text.replace("，", ",")
        if not re.fullmatch(r"0|[1-9][0-9]{0,8}|[1-9][0-9]{0,2}(?:,[0-9]{3}){1,2}", text):
            return None
        values.append((int(text.replace(",", "")), confidence))
    if (sum(c >= .89 for _,c in values) >= 2
            and len({v for v,_ in values}) == 1):
        return values[0][0]
    return None


def _retry_clue_amounts(im, reader, result):
    """Retry missing amounts only on the current clue screen, never across frames."""
    import numpy as np

    if result.get("spent") is None:
        b,g,r = im[152:177,940:1070].astype(np.int16).transpose(2,0,1)
        coin = np.flatnonzero(((b > r+32) & (b > 145) & (g > 75)).sum(0) > 2)
        if len(coin) >= 10 and 12 <= coin[-1]-coin[0] <= 25:
            value = _read_amount(reader, im[151:177,940+coin[-1]+2:1130])
            # In both supported rooms the cheapest clue costs 1,000 and
            # all clue prices and increments are multiples of 200.
            if value == 0 or (value is not None and value >= 1000 and value % 200 == 0):
                result["spent"] = value
    if result.get("wallet") is None:
        value = _read_amount(reader, im[64:90,1040:1136])
        if value is not None:
            result["wallet"] = value


def _red_final_seconds(im, reader):
    """Read a single red countdown digit only when two current-frame views agree."""
    import cv2
    import numpy as np

    roi = im[64:99, 622:656]
    if roi.shape != (35, 34, 3):
        return None
    b, g, r = cv2.split(roi)
    mask = (r > 150) & (cv2.subtract(r, cv2.max(b, g)) > 60)
    y, x = np.nonzero(mask)
    # A transition, clipped glyph or two digits must not grant additional time.
    if (not len(x) or x.min() == 0 or x.max() == roi.shape[1]-1
            or y.min() == 0 or y.max() == roi.shape[0]-1
            or not 4 <= x.max()-x.min()+1 <= 21 or not 14 <= y.max()-y.min()+1 <= 26):
        return None
    text, confidence = reader.read(cv2.cvtColor(r, cv2.COLOR_GRAY2BGR))
    if not confidence >= .90 or not re.fullmatch(r"[0-9]", text):
        return None
    check, confidence = reader.read(cv2.cvtColor(mask.astype(np.uint8)*255, cv2.COLOR_GRAY2BGR))
    if confidence >= .90 and check == text:
        return int(text)
    return None


def verify_assets():
    for name, expected in HASHES.items():
        data = (ROOT / name).read_bytes()
        if name.endswith((".py", ".json")):
            data = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"视觉库版本不匹配（{name}），需要 Nerou2 的 06f729c。")


def load_reader():
    verify_assets()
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


def _payout_state(im):
    """Distinguish an empty payout strip from a completed three-seat receipt."""
    import cv2
    import numpy as np

    seats = set()
    payouts = 0
    for x in (327, 417, 507):
        # Two known palettes use orange/blue and yellow/cyan for seats
        # 2 and 4. Require a substantial patch to reject edge pixels.
        b, g, r = cv2.split(im[529:541, x-26:x+26])
        counts = [np.count_nonzero(mask) for mask in (
            (r > 155) & (g < 95) & (b < 90),
            (r > 155) & (g > 100) & (b < 80),
            (r > 150) & (b > 140) & (g < 110),
            (b > 152) & (r < 104))]
        if max(counts) >= 160:
            seats.add(int(np.argmax(counts)))
        elif max(counts) >= 30:
            return "partial"
        # A signed payout may be visible even when OCR cannot parse its
        # digits. Require a line of red/green ink below EACH distinct badge.
        _, g, r = cv2.split(im[544:571, x-44:x+44])
        ink = cv2.absdiff(r, g) > 60
        if ink.sum() >= 30:
            if not (7 <= ink.any(axis=1).sum() <= 21 and ink.any(axis=0).sum() >= 6):
                return "partial"
            payouts += 1
    if len(seats) == payouts == 3:
        return "complete"
    if not seats and not payouts:
        return "empty"
    return "partial"


class ScreenReader:
    """Structured observations plus an optional, transient receipt crop."""

    opening_probe = None

    def __init__(self):
        self.module, self.reader = load_reader()
        data = json.loads((ROOT / "auction-data-3.4.json").read_bytes())
        self.prices = {row["id"]: row["price"] for row in data["items"]}
        self._reset_receipt()
        self.collect_boards = False
        self.auto_match = self.public_bid = False
        self._last_market = self._final_board = None

    def _reset_receipt(self):
        self.receipts = 0
        self._invoice = None
        self._reveal_board = None
        self._revealing = False

    def reset_match(self):
        """Drop match observations while keeping the OCR session and templates."""
        self._reset_receipt()
        self._last_market = self._final_board = None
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

    def close(self):
        """Release the pinned reader after the last game of a live session."""
        if self.reader is not None:
            self.reset_match()
            # These additional template caches are useful *between* games.
            # Their keys include the GoldArt instance and retain its full atlas
            # across repeated starts in the same panel process.
            art = self.reader.gold_art
            art.sprite_points.cache_clear()
            art.variants.cache_clear()
            art.sprite_silhouette.cache_clear()
            self.reader = None

    def read(self, image):
        import numpy as np
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        return self.read_bgr(np.asarray(rgb)[:, :, ::-1])

    def _settlement(self, im, result):
        """Track the reveal separately from confirmation of the final invoice."""
        import numpy as np

        previous, revealing, invoice = self._reveal_board, self._revealing, self._invoice
        self._reveal_board = self._invoice = None
        self._revealing = False
        # A valid first read is still pending while the upstream reader waits
        # for a second matching result. Never replace it with a value-only read.
        if not isinstance(im, np.ndarray) or im.shape != (800, 1280, 3):
            return
        if result.get("final_ready"):
            # The own-only reader discards the winner's expense on a loss.
            # Retain just the arithmetic-checked invoice for settlement audit.
            value = result.get("total")
            if not value or type(result.get("own_won")) is not bool:
                return
            if result["own_won"]:
                expense, pnl = result.get("own_expense"), result.get("net")
            else:
                from evidence import receipt_signed
                reader = self.reader.reader
                expense = self.module.receipt_amount(reader, 255 - im[363:383, 441:541])
                pnl = receipt_signed(reader, im[425:452, 350:482])
            if value and expense and value - expense == pnl:
                result["winner_cost"] = expense
            return
        if self.reader.receipt_candidate is not None:
            return
        state = _payout_state(im)
        if state == "partial":
            return
        text, confidence = self.reader.reader.read(im[615:644, 605:675])
        if text != "下一步" or confidence < .85:
            return
        if state == "empty":
            # The normalized 12×10 outline is updated even while items move.
            # Empty bottom rows alone are normal. Only a growing outline at the
            # top of this same receipt permits a skip, never a static board.
            board = self.reader.receipt_board
            if board is None or board[7:].any():
                return
            self._reveal_board = board
            if previous is not None and np.count_nonzero(previous & ~board) <= 1:
                if not revealing and np.count_nonzero(board & ~previous) < 2:
                    # Allow consecutive one-cell reveals to accumulate.
                    self._reveal_board = previous
                elif board[0].any():
                    self._revealing = True
                    result["reveal_pending"] = True
            return
        if not result.get("warehouse_visible") or self.receipts < 2:
            return
        # Only after all payouts are on screen can a stable winner's invoice
        # substitute for unreadable payout digits. Do not infer our own return.
        from evidence import receipt_signed
        reader = self.reader.reader
        value = self.module.receipt_amount(reader, 255 - im[363:383, 296:394])
        expense = self.module.receipt_amount(reader, 255 - im[363:383, 441:541])
        pnl = receipt_signed(reader, im[425:452, 350:482])
        if value and expense and value % 50 == 0 and value - expense == pnl:
            self._invoice = (value, expense, pnl)
            if self._invoice == invoice:
                result.update(total=value, final_ready=True, winner_cost=expense)

    def read_bgr(self, bgr):
        """Accept OpenCV frames directly, including pre-scaled 1280×720 frames."""
        import cv2
        import numpy as np
        im = self.module.normalize(bgr)
        del bgr
        # The overlay obscures the auction header and its controls. Never
        # use the prices behind it, even when the base reader sees a stage.
        rejection = rejection_state(im, self.reader.reader)
        if rejection is not None:
            self._final_board = None
            label = "线索出价过低" if self._last_market == "线索拍卖" else "终拍出价过低"
            return {"stage": label, "reject_ack": rejection}
        if self.opening_probe is not None:
            menu = self.opening_probe(im, self.module, self.reader)
            if menu:
                return menu
        # Reuse only an identical 12x10 inventory, after two independent
        # complete reads. Every bid, clock, role and button stays live.
        cache, self._final_board = self._final_board, None
        crop = im[190:662, 170:730] if isinstance(im, np.ndarray) else None
        same = cache is not None and np.array_equal(crop, cache[0])
        fast = same and cache[3]
        r = (self.reader.inspect(im, saved_board=True) if fast else self.reader.inspect(im)) or {}
        stage = r.get("stage")
        if stage in ("线索拍卖", "最终拍卖"):
            self._last_market = stage
        if fast and stage == "最终拍卖" and "roles" not in r and r.get("marks") is None:
            self._final_board = cache
        if stage == "结算":
            self.receipts += 1
            self._settlement(im, r)
        elif self.receipts:
            self._reset_receipt()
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
        if stage in ("线索购买", "公共线索", "线索拍卖"):
            _retry_clue_amounts(im, self.reader.reader, r)
            if r.get("turn") in (2, 3, 4) and r.get("fee"):
                r["rush_available"] = rush_available(im, self.reader.reader)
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
            # The own-only reader can skip the left avatar when the warehouse
            # header is obscured. Verify the red 1P row on the final scoreboard.
            if not (r.get("roles") or [""])[0]:
                evidence = self.reader.evidence
                own = evidence.players(im, seats=1)[0]
                if not own:
                    import numpy as np
                    for y in (235,306,378,449):
                        b,g,red = cv2.split(im[y-12:y+12,1156:1183])
                        if np.count_nonzero((red>175)&(g<55)&(b<55))<=25:
                            continue
                        patch = cv2.cvtColor(im[y-25:y+23,856:974],cv2.COLOR_BGR2GRAY)
                        scores = sorted(((float(cv2.matchTemplate(patch,t,cv2.TM_CCOEFF_NORMED).max()),
                                          tag[10:]) for tag,t in evidence.extra.items()
                                         if tag.startswith("finalface_")),reverse=True)
                        if len(scores)>1 and scores[0][0]>.86 and scores[0][0]-scores[1][0]>.055:
                            own = scores[0][1]
                        break
                if own:
                    r["roles"] = [own]
            # These two controls submit independently. A stale fixed preview
            # can disable confirmation while the dynamic price is still enabled.
            label, confidence = self.reader.reader.read(im[682:726, 1000:1198])
            r["confirm_bid"] = label == "确认出价" and confidence >= .90
            f = r["final"]
            f["minimum_enabled"] = minimum_available(im, self.reader.reader)
            f["large_raise_enabled"] = large_raise_enabled(im, self.reader.reader, f.get("step"))
            if f.get("seconds") is None:
                seconds = _red_final_seconds(im, self.reader.reader)
                if seconds is not None:
                    f["seconds"] = seconds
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
            if self.public_bid:
                from .public_bids import verify_quotes
                verify_quotes(im, self.reader, r.get("offers", []))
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
            clue = extreme_receipt(r)
            if clue:
                r["extreme_card"] = clue
        for offer in r.get("offers", ()):
            mark_z_preview(offer)
            offer.pop("text", None)
        for m in marks:
            if m["id"] in self.prices:
                m["price"] = self.prices[m["id"]]
            if m.get("confirmed_dashed"):
                m["confirmed_dashed"] = self.module.exposed_tile(im, m)
        keys = ("stage", "turn", "marks", "offers", "stats", "roles", "spent", "wallet", "fee",
                "final", "total", "own_won", "net", "own_expense", "winner_cost", "final_ready", "reveal_pending",
                "selected", "available", "confirm", "confirm_bid", "shop_seconds",
                "can_continue", "own_category_banner", "unobscured", "skill_categories",
                "revealed_ids", "category_reveals", "extreme_card", "rush_available")
        frame = json.loads(json.dumps({k: r[k] for k in keys if k in r},
                                      default=lambda value: value.item()))
        if stage == "最终拍卖" and crop is not None:
            if self._final_board is not None:
                frame["marks"] = [m.copy() for m in cache[1]]
                frame["unobscured"] = cache[2]
            elif frame.get("marks"):
                stable = same and cache[1] == frame["marks"] and cache[2] == frame["unobscured"]
                self._final_board = (cache[0] if same else crop.copy(),
                                     [m.copy() for m in frame["marks"]], frame["unobscured"], stable)
        else:
            self._final_board = None
        if self.auto_match:
            from .navigation import navigation
            frame.update(navigation(im,self.reader,stage))
        if self.collect_boards and stage == "结算" and frame.get("final_ready") and frame.get("total"):
            # Never pass screen pixels to the predictor. Save only this small
            # region of a recognized invoice, independently of OCR success.
            from .settlement_board import BOARD_BOX, read_settlement_board
            left, top, right, bottom = BOARD_BOX
            crop = im[top:bottom, left:right]
            try:
                ok, data = cv2.imencode(".png", crop, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                if ok:
                    frame["_board_png"] = data.tobytes()
                del data
            except (cv2.error, MemoryError):
                pass
            try:
                frame["settlement_board"] = read_settlement_board(
                    crop, frame["total"], sprites=self.reader.gold_art.refs)
            except (cv2.error, MemoryError, ValueError, IndexError, KeyError, TypeError):
                # A failed layout read must not invalidate a verified amount.
                frame["settlement_board"] = {"status": "unavailable", "issues": ["结算棋盘读取失败"]}
        return frame
