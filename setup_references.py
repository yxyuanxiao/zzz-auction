"""Fetch the pinned runtime dependencies without altering existing checkouts."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import is_zipfile


ROOT = Path(__file__).resolve().parent
REF = ROOT / "references"
CORE = {
    "auction-price-solver": ("auction-data-3.4.json", "reader.onnx", "vision.py"),
    "bidding-guestimate": ("js/data.js",),
    "auction-tycoon-mumu": ("data/public.json", "data/elite.json"),
    "ZZZ-Auction-Sim": ("data/matches_dataset.json",),
}
ARCHIVES = "ZenlessZoneZero-Auction"
REPLAYS = {
    "zzz-auction": ("backtest_data/Wuwang777/*/*_log.json",),
    ARCHIVES: ("data/auction-catalog.json", "data/replays/index.json"),
}


def git(folder, *args):
    # Only download LFS objects explicitly, after checking out the pinned revision.
    result = subprocess.run(
        ["git", *args], cwd=folder, check=True, stdout=subprocess.PIPE,
        env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0"),
    )
    return result.stdout.decode("utf-8", errors="replace").strip()


def verify(folder, name, commit, files):
    if not (folder / ".git").exists() or git(folder, "rev-parse", "HEAD") != commit:
        raise ValueError(f"需要独立的 Git 仓库，版本 {commit}。请先检查并移走已有目录")
    if git(folder, "diff", "--name-only", "HEAD", "--"):
        raise ValueError("有已跟踪文件被修改或缺失，请先核对本地更改")
    for pattern in files:
        if not any(p.is_file() for p in folder.glob(pattern)):
            raise ValueError(f"缺少 {pattern}")
    if name == ARCHIVES:
        replays = folder / "data/replays"
        for entry in json.loads((replays / "index.json").read_bytes()):
            archive = replays / (entry["id"] + ".zip")
            if not is_zipfile(archive):
                raise ValueError(f"{archive.name} 缺失或只有指针，请在该仓库运行 git lfs pull")


def prepare(name, spec, files, check):
    origin, commit = spec["origin"], spec["commit"]
    if not (re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+\.git", origin)
            and re.fullmatch("[a-f0-9]{40}", commit)):
        raise ValueError("请核对 docs/repositories.json 的仓库地址与提交号")
    dest = REF / name
    if dest.exists() or check:
        if not dest.exists():
            raise ValueError("未安装，请去掉 --check 后运行")
        verify(dest, name, commit, files)
        return
    print(f"获取 {origin} @ {commit[:8]}", flush=True)
    REF.mkdir(exist_ok=True)
    # A failed fetch must not leave a partially installed dependency.
    with TemporaryDirectory(dir=REF) as tmp:
        folder = Path(tmp) / name
        folder.mkdir()
        if name == ARCHIVES:
            git(folder, "lfs", "version")
        git(folder, "init", "-q")
        git(folder, "remote", "add", "origin", origin)
        git(folder, "fetch", "--quiet", "--depth=1", "--no-tags", "origin", commit)
        git(folder, "checkout", "--quiet", "--detach", commit)
        if name == ARCHIVES:
            git(folder, "lfs", "pull", "origin")
        verify(folder, name, commit, files)
        folder.rename(dest)


def main():
    parser = argparse.ArgumentParser(description="准备图鉴、统计与视觉资源，已有仓库仅核对版本")
    parser.add_argument("--check", action="store_true", help="离线检查，不下载")
    parser.add_argument("--replays", action="store_true", help="含两份回放仓库，需要 Git LFS")
    args = parser.parse_args()
    sources = json.loads((ROOT / "docs/repositories.json").read_bytes())
    required = {**CORE, **REPLAYS} if args.replays else CORE
    failed = False
    for name, files in required.items():
        try:
            prepare(name, sources[name], files, args.check)
            print(f"就绪 {name} @ {sources[name]['commit'][:8]}")
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(f"检查失败 {name}，{error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
