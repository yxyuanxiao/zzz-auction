"""Read auction controls on a normalized 1280×800 BGR frame. No input APIs.

The origin of the 16:9 game area is (0, 40). Only recognized, context-specific
controls leave this module. Neither arbitrary OCR text nor balances are returned.
"""
import re

import cv2
import numpy as np

from auction.metadata import AGENTS, DATA


_ROOMS = {"大众场": (328, 0), "新贵场": (640, 50000), "富豪场": (952, 100000)}
_SKILLS = {skill["name"]: name for skill in DATA["skills"] for name, n in AGENTS.items()
           if skill["id"] == n}


def _text(im, reader, box, confidence=.87):
    x1, y1, x2, y2 = box
    roi = im[y1:y2, x1:x2]
    if not roi.size:
        return ""
    for scale in (1, 2):
        if scale == 2:
            roi = cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        word, score = reader.reader.read(roi)
        if word and score >= confidence:
            return "".join(word.split())
    return ""


def _portrait(im, reader, x, y):
    # Use only the face centre: no name or green checkmark is in this patch.
    # The lobby and first seat on the ready screen use the same portrait art.
    core = cv2.cvtColor(im[y-12:y+12, x-20:x+20], cv2.COLOR_BGR2GRAY)
    if core.std() < 15:
        return ""
    scores = {}
    for key, template in reader.evidence.extra.items():
        if not key.startswith("face_"):
            continue
        name = key.split("_")[1]
        for scale in (.78, .82, .86, 1.0, 1.16, 1.28, 1.36):
            ref = cv2.resize(template, None, fx=scale, fy=scale)
            if ref.shape[0] >= 24 and ref.shape[1] >= 40:
                score = float(cv2.matchTemplate(ref, core, cv2.TM_CCOEFF_NORMED).max())
                scores[name] = max(scores.get(name, 0.), score)
    ranked = sorted(scores, key=scores.get, reverse=True)
    if (len(ranked) >= 2 and scores[ranked[0]] >= .90
            and scores[ranked[0]] - scores[ranked[1]] >= .10):
        return ranked[0]
    return ""


def _outline(im, x):
    def lit(patch):
        b, g, r = cv2.split(patch)
        return np.count_nonzero((b < 100) & (g > 144) & (r > 125))
    # Require three sides. A yellow caption or a hovered card is insufficient.
    return (lit(im[226:261, x-102:x+102]) > 340
            and lit(im[260:440, x-150:x-130]) > 280
            and lit(im[260:440, x+130:x+150]) > 280)


def _lobby(im, reader):
    if _text(im, reader, (119, 56, 218, 90), .82) != "拍卖大亨":
        return {}
    button = _text(im, reader, (1109, 708, 1205, 746))
    if button in ("取消", "取消匹配", "匹配中", "正在匹配"):
        return {"stage": "匹配中", "queue_active": True}
    if button not in ("匹配", "开始匹配"):
        return {}
    cards = {}
    selected = []
    for name, (x, fee) in _ROOMS.items():
        if _outline(im, x):
            selected.append(name)
        if _text(im, reader, (x-40, 423, x+40, 451)) != name:
            continue
        if fee:
            # Locked rooms show dashes here. Never select by column alone.
            left, right = (-26, 70) if fee == 100000 else (-26, 50)
            price = _text(im, reader, (x+left, 503, x+right, 527), .84)
            if price not in {str(fee), f"{fee:,}", f"{fee:,}".replace(",", ".")}:
                continue
        cards[name] = (x, 435)
    if not cards:
        return {}
    result = dict(stage="选场", room_buttons={k:v for k,v in cards.items() if _ROOMS[k][1]})
    # The right side of the slash is the ticket charge. The balance is private.
    line = _text(im, reader, (917, 711, 1064, 740))
    entry = re.fullmatch(r"[0-9,，.]+/(0|50[,，.]?000|100[,，.]?000)", line)
    if len(selected) == 1 and selected[0] in cards and entry:
        fee = int(re.sub(r"[,，.]", "", entry[1]))
        if fee == _ROOMS[selected[0]][1]:
            result["selected_room"] = selected[0]
    skill = _text(im, reader, (1150, 536, 1230, 564))
    equipped = _SKILLS.get(skill)
    portrait = _portrait(im, reader, 1190, 617)
    if equipped or portrait:
        result["role_button"] = (1190, 617)
    if equipped and (not portrait or portrait == equipped):
        result["selected"] = equipped
    if result.get("selected") == "叶瞬光" and result.get("selected_room") in result["room_buttons"]:
        result["match_button"] = (1153, 726)
    return result


def _red(im, x, y):
    b, g, r = cv2.split(im[y-13:y+13, x-13:x+13])
    return np.count_nonzero((r > 150) & (g < 85) & (b < 85)) >= 65


def _ready(im, reader):
    # Both the gold banner and the title distinguish this from a confirmation.
    b, g, r = cv2.split(im[260:345:3, 80:380:3])
    if np.mean((r > 185) & (g > 155) & (b < 190)) < .5:
        return {}
    if _text(im, reader, (540, 251, 743, 303)) != "匹配成功":
        # A partial modal can leave enough of the underlying lobby visible
        # to fool a title-only classifier. Suppress the lobby controls then.
        return {"stage": "匹配中"} if _red(im, 467, 567) and _green(im, 670, 567) else {}
    result = {"stage": "匹配成功"}
    room = _text(im, reader, (579, 332, 704, 366))
    if room in _ROOMS:
        result["selected_room"] = room
    if _red(im, 365, 435):
        first = _portrait(im, reader, 392, 462)
        if first:
            result["selected"] = first
    if (room in ("新贵场", "富豪场") and result.get("selected") == "叶瞬光"
            and _red(im, 467, 567) and _green(im, 670, 567)
            and _text(im, reader, (509, 550, 587, 590)) == "拒绝"
            and _text(im, reader, (698, 550, 807, 590)) == "准备"):
        result["ready_button"] = (751, 567)
    return result


def _green(im, x, y):
    b, g, r = cv2.split(im[y-13:y+13, x-13:x+13])
    return np.count_nonzero((g > 145) & (b < 110) & (r < 110)) >= 75


def _unchecked(im):
    # Inspect only the checkbox centres, not the colours of the item icons.
    # Empty slots have no ring. A partially lit/obscured check blocks action.
    rings = 0
    for y in (344, 442):
        for col in range(7):
            x = 405 + round(87.45*col)
            patch = im[y-14:y+15, x-14:x+15]
            b, g, r = cv2.split(patch)
            if np.count_nonzero((g > 124) & (b < 110) & (r > 104)) >= 95:
                rings += 1
            if np.count_nonzero(patch[8:21, 8:21].max(axis=2) > 88) > 10:
                return False
    return bool(rings)


def _loot(im, reader):
    # This message appears only on the post-win pick screen. The left button
    # opens the actual warehouse, and the right button changes if any item is
    # checked. There is intentionally no control for either of those cases.
    if not _green(im, 670, 594):
        return {}
    title = _text(im, reader, (328, 281, 530, 313))
    if title.replace("，", ",") != "选择物品,放入研究站仓库":
        return {}
    result = {"stage": "战利品选择"}
    if (_unchecked(im)
            and _text(im, reader, (666, 240, 949, 269)) == "未选择的物品也转化为竞拍硬币"
            and _text(im, reader, (497, 578, 602, 609)) == "前往仓库"
            and _text(im, reader, (716, 576, 796, 610)) == "下一步"):
        result["loot_button"] = (752, 594)
    return result


def _claim(im, reader):
    if not _green(im, 568, 527):
        return {}
    if (_text(im, reader, (590, 301, 690, 343)) == "获得"
            and _text(im, reader, (598, 445, 682, 473)) == "竞拍硬币"
            and _text(im, reader, (606, 510, 707, 545)) == "确认"):
        return dict(stage="硬币领取", claim_button=(651, 527))
    return {}


def _conversion(im, reader):
    # Locate the paired cancel/confirm pills dynamically. Never apply the
    # standing prompt above the item picker to a different modal.
    mask = cv2.inRange(im[406:576, 643:708], (0, 145, 0), (110, 255, 110))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        x, y = 643+x+w//2, 406+y+h//2
        if (15 <= w <= 29 and 15 <= h <= 29 and _green(im, x, y)
                and _red(im, x-203, y)):
            candidates.append((x,y))
    if len(candidates) != 1:
        return {}
    x, y = candidates[0]
    if (_text(im, reader, (x-166, y-16, x-66, y+16)) != "取消"
            or _text(im, reader, (x+34, y-16, x+135, y+16)) not in ("确认", "确定")):
        return {}
    # Extract actual white text lines above this pair, independent of the
    # height of the dialog. Ignore the top and bottom of the underlying page.
    top = max(308, y-148)
    patch = im[top:y-23, 335:945]
    ink = (patch.min(axis=2) >= 159)
    rows = np.flatnonzero(ink.sum(axis=1) >= 8)
    words = []
    for line in np.split(rows, np.flatnonzero(np.diff(rows) > 3)+1):
        if not 9 <= len(line) <= 32:
            continue
        cols = np.flatnonzero(ink[line].any(axis=0))
        if len(cols) < 36:
            continue
        box = (int(cols[0])+331, top+int(line[0])-5, int(cols[-1])+341, top+int(line[-1])+6)
        words.append(_text(im, reader, box, .81))
    message = "".join(words)
    if (("未选择" in message or "未选中" in message) and "物品" in message
            and "转化为竞拍硬币" in message
            and not any(k in message for k in ("出售","支付","购买","消耗","放弃","清空"))):
        return dict(stage="转化确认", convert_button=(x+83, y))
    return {}


def navigation(im, reader, stage):
    """Return frame fields, never a click. The caller still verifies the flow."""
    if im.shape != (800,1280,3) or im.dtype != np.uint8:
        return {}
    if stage == "结算":
        label = _text(im, reader, (605, 615, 675, 644), .85)
        if label == "下一步":
            return dict(stage="结算", next_button=(640, 629))
        if label in ("返回大厅", "返回选场"):
            return dict(stage="结算", return_button=(640, 629))
        return {}
    if stage not in (None, "", "选场", "竞拍界面"):
        return {}
    return (_ready(im, reader) or _claim(im, reader) or _conversion(im, reader)
            or _loot(im, reader) or _lobby(im, reader))
