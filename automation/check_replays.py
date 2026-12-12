"""Offline OCR check on the separately cloned ZenlessZoneZero-Auction replays."""
import io
import json
from pathlib import Path
from zipfile import ZipFile, is_zipfile

from PIL import Image

from .vision import ScreenReader, ROOT


def frames(path, settlement_only=False):
    with ZipFile(path) as z:
        replay = json.loads(z.read("record.json"))["payload"]["replay"]
        observed = set()
        for f in replay["frames"]:
            key = (f.get("image") or {}).get("$jpeg")
            if not key or key in observed:
                continue
            if settlement_only and f.get("phase") != "settlement":
                continue
            observed.add(key)
            with Image.open(io.BytesIO(z.read(f"images/{key}.jpg"))) as im:
                yield im, f["phase"], (replay.get("settlement") or {}).get("value")


def check(directory):
    counts = dict(labeled=0, matched=0, mismatch=0, abstained=0, skipped=0)
    reader = ScreenReader()
    for path in sorted(Path(directory).glob("*.zip")):
        if not is_zipfile(path):
            counts["skipped"] += 1
            continue
        for im, _, actual in frames(path, settlement_only=True):
            if not actual:
                counts["skipped"] += 1
                break
            # A single archived screenshot cannot test timing stability. Feed it
            # three times to exercise the reader's outline and receipt checks.
            reader.reader.receipt_board = reader.reader.receipt_candidate = None
            reader.receipts = 0
            for _ in range(3):
                out = reader.read(im)
            counts["labeled"] += 1
            total = out.get("total") if out.get("final_ready") else None
            if total == actual:
                counts["matched"] += 1
            else:
                counts["abstained" if total is None else "mismatch"] += 1
                print(path.name, "OCR", total, "标注", actual)
            break
        else:
            counts["skipped"] += 1
    return counts


if __name__ == "__main__":
    print(check(ROOT.parent / "ZenlessZoneZero-Auction" / "data" / "replays"))
