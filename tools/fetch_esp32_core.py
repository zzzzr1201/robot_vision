#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""预下载 ESP32 Arduino 核心包到 arduino-cli 的 staging 目录。

背景：GitHub 直连只有 10~30 KB/s，完不成 1 GB 的工具链下载；
      这里改走 ghfast 镜像，并按官方索引的 SHA-256 校验，
      下载完再让 arduino-cli 离线安装（它会优先用 staging 里的包）。

用法：
    python tools/fetch_esp32_core.py --version 3.3.13

产物：
    %LOCALAPPDATA%\\Arduino15\\staging\\packages\\*.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

INDEX_URL = "https://espressif.github.io/arduino-esp32/package_esp32_index.json"
# 前缀代理；留空则直连。可用 --mirror 或环境变量 GH_MIRROR 覆盖。
# 2026-11 笔记本实测（下 esp32-core-3.3.13.zip）：github 直连 62 KB/s、
# ghfast.top 334 KB/s、gh-proxy.com 2.3 MB/s。
MIRROR = os.environ.get("GH_MIRROR", "https://ghfast.top/")
STAGING = Path(os.environ["LOCALAPPDATA"]) / "Arduino15" / "staging" / "packages"

# 后台运行时控制台是 GBK，中文/符号会炸，统一切成 UTF-8
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def _say(tag: str, msg: str) -> None:
    """并行下载时给每行加文件标签，不然输出会串台。"""
    print((f"[{tag}] " if tag else "") + msg, flush=True)


def download(url: str, dst: Path, expect_sha: str, expect_size: int,
             retries: int = 12, tag: str = "") -> bool:
    """下载并校验。镜像常在 40~50 MB 处掐断连接，所以用 Range 续传重试。"""
    if dst.exists() and dst.stat().st_size == expect_size:
        h = hashlib.sha256(dst.read_bytes()).hexdigest()
        if h == expect_sha:
            _say(tag, f"已存在且校验通过，跳过 {dst.name}")
            return True

    target = (MIRROR + url) if MIRROR else url
    _say(tag, f"下载 {dst.name}  ({expect_size / 1048576:.0f} MB)")
    tmp = dst.with_suffix(dst.suffix + ".part")

    for attempt in range(1, retries + 1):
        have = tmp.stat().st_size if tmp.exists() else 0
        if have > expect_size:                  # 残留文件和目标对不上，重来
            tmp.unlink()
            have = 0
        if have == expect_size:
            break
        if have:
            _say(tag, f"续传：已有 {have / 1048576:.1f} MB（第 {attempt} 次）")
        req = urllib.request.Request(target, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                # 服务器忽略 Range（回 200）时必须从头写，否则文件会错位
                mode = "ab" if (have and r.status == 206) else "wb"
                total = have if mode == "ab" else 0
                with open(tmp, mode) as fh:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        total += len(chunk)
                        if total % (64 << 20) < (1 << 20):
                            _say(tag, f"{total / 1048576:.0f} MB ...")
        except Exception as e:                              # noqa: BLE001
            _say(tag, f"第 {attempt} 次中断：{e}")
            continue

    size = tmp.stat().st_size if tmp.exists() else 0
    if size != expect_size:
        _say(tag, f"✗ 大小不符：{size} != {expect_size}")
        tmp.unlink(missing_ok=True)
        return False
    h = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if h != expect_sha:
        _say(tag, f"✗ 校验失败：{h}")
        tmp.unlink(missing_ok=True)
        return False
    tmp.rename(dst)
    _say(tag, f"✓ {dst.name}")
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="3.3.13")
    ap.add_argument("--index", default="", help="本地索引文件（不填则联网取）")
    ap.add_argument("--mirror", default=None,
                    help="GitHub 前缀代理，如 https://gh-proxy.com/ ；传空串则直连")
    ap.add_argument("--jobs", type=int, default=4,
                    help="并行下载数。镜像单连接会限速到 ~0.3 MB/s，多连接才跑得动")
    args = ap.parse_args(argv)

    global MIRROR
    if args.mirror is not None:
        MIRROR = args.mirror

    if args.index and Path(args.index).exists():
        data = json.loads(Path(args.index).read_text(encoding="utf-8"))
    else:
        print("获取索引 ...", flush=True)
        data = json.loads(fetch(INDEX_URL).decode("utf-8"))

    pkg = data["packages"][0]
    plat = next(p for p in pkg["platforms"] if p["version"] == args.version)
    host = "x86_64-mingw32"

    STAGING.mkdir(parents=True, exist_ok=True)
    print(f"平台 esp32:esp32@{args.version} → {STAGING}", flush=True)

    # 先把要下的文件列全（平台包 + 工具链），再决定串行还是并行
    tasks: list[tuple[str, Path, str, int, str]] = [
        (plat["url"], STAGING / plat["archiveFileName"],
         plat["checksum"].split(":")[1], int(plat["size"]), "core"),
    ]

    # 工具链：同一份索引里按 name+version 找 Windows 包
    for dep in plat["toolsDependencies"]:
        name, ver = dep["name"], dep["version"]
        tool = next((t for t in pkg["tools"] if t["name"] == name and t["version"] == ver), None)
        if tool is None:
            print(f"  ! 索引里找不到 {name}@{ver}", flush=True)
            continue
        sysdef = next((s for s in tool["systems"] if s["host"] == host), None)
        if sysdef is None:
            print(f"  ! {name} 没有 Windows 包", flush=True)
            continue
        tasks.append((sysdef["url"], STAGING / sysdef["archiveFileName"],
                      sysdef["checksum"].split(":")[1], int(sysdef["size"]), name))

    if args.jobs <= 1:
        for url, dst, sha, size, tag in tasks:
            if not download(url, dst, sha, size, tag=tag):
                return 1
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        # 大文件排前面，避免最后只剩一个 90 MB 的包在跑
        tasks.sort(key=lambda t: -t[3])
        bad = []
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
            futs = {ex.submit(download, u, d, s, n, 12, tag): d for u, d, s, n, tag in tasks}
            for fut in as_completed(futs):
                if not fut.result():
                    bad.append(futs[fut].name)
        if bad:
            print(f"  ✗ 未完成：{', '.join(bad)}（重跑本脚本会续传）", flush=True)
            return 1

    print("\n全部就绪，可以执行：", flush=True)
    print(f'  arduino-cli core install esp32:esp32@{args.version}', flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
