"""Build a self-contained Windows x64 executable for local use."""
import struct
import subprocess
import sys
from pathlib import Path


def main():
    if sys.platform != "win32" or struct.calcsize("P") != 8:
        raise SystemExit("请在 Windows x64 上使用 64 位 Python 构建。")

    from PyInstaller.__main__ import run
    from setup_references import CORE

    root = Path(__file__).resolve().parent
    subprocess.run([sys.executable, "-X", "utf8", str(root / "setup_references.py"), "--check"],
                   check=True, cwd=root)
    from automation.vision import HASHES, verify_assets

    verify_assets()
    files = ["LICENSE", "reports/v1/replay-model.json", "examples/round.json"]
    for repo, names in CORE.items():
        if repo == "auction-price-solver":
            names = HASHES
        files.extend(f"references/{repo}/{name}" for name in names)

    work = root / "build" / "portable"
    work.mkdir(parents=True, exist_ok=True)
    options = ["--onefile", "--windowed", "--noconfirm", "--noupx", "--name", "zzz-auction",
               "--distpath", str(root / "dist"), "--workpath", str(work), "--specpath", str(work),
               "--hidden-import", "onnxruntime", "--collect-binaries", "onnxruntime"]
    for file in files:
        source = root / file
        options.extend(["--add-data", f"{source}:{Path(file).parent}"])
    run([*options, str(root / "panel.py")])


if __name__ == "__main__":
    main()
