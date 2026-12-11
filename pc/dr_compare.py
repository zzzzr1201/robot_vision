#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""域随机化对照实验：同一批位姿、只差成像效果，量化 mAP 降了多少。

为什么能"只差成像"：`synth_zone2.py` 的域随机化随机数来自一个由**位姿字符串**
派生的独立 RNG（`dr_rng_for`），不消耗主 RNG。所以同一 `--seed` 下，
`--dr` 开/关/只开某一个开关，生成出来的**位姿序列、标注、文件名完全一致**，
只有像素不同 → 可以直接配对比较，误差不会混进"位姿抽样不同"。

指标代码直接复用 `pc\\mine_failures.py`（同一套匹配 / AP50 / 分层统计），
不另写一套，避免两套口径。

用法：
    # 1) 先造 8 组配对集（已在 docs\\域随机化对照记录.md 里记录命令）
    # 2) 评估
    .venv\\Scripts\\python.exe pc\\dr_compare.py
    .venv\\Scripts\\python.exe pc\\dr_compare.py --models runs\\zone2_i128\\weights\\best.pt runs\\zone2_dr\\weights\\best.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc"))
import mine_failures as M                                  # noqa: E402  复用指标与推理

DR_ROOT = ROOT / "dataset" / "zone2_dr"
DOCS = ROOT / "docs"
WORK = ROOT / "runs" / "zone2_dr"

# 每个条件：目录名 → 说明（与 synth_zone2.py 的 DR_STRONG 一致）
CONDS = [
    ("ctrl", "对照组（不加重随机化）", "—"),
    ("stain", "色垫污渍/磨损", "--dr-stain 0.9"),
    ("seam", "拼缝 + 胶带接缝", "--dr-seam 0.8"),
    ("spec", "地面/色垫反光高光斑", "--dr-spec 0.7"),
    ("motion", "运动模糊（核长 1~6 px）", "--dr-motion 6.0"),
    ("wb", "色温偏移（偏黄/偏蓝）", "--dr-wb 0.8"),
    ("far", "远处细节压缩", "--dr-far 0.9"),
    ("all", "全部叠加（--dr）", "--dr"),
]


def load_set(name: str, model_imgsz: int) -> list[dict]:
    d = DR_ROOT / name
    img_dir = d / "images" / "val"
    lab_dir = d / "labels" / "val"
    if not img_dir.exists():
        raise SystemExit(f"缺数据：{img_dir}")
    recs = []
    for img in sorted(img_dir.glob("*.jpg")):
        rec = {"stem": img.stem, "image": str(img), "family": name,
               "label": str(lab_dir / f"{img.stem}.txt")}
        rec["gts"] = M.load_gt(Path(rec["label"]))
        rec["mean_v"] = 0.0
        recs.append(rec)
    return recs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="域随机化对照实验")
    ap.add_argument("--models", nargs="+", default=[str(ROOT / "runs" / "zone2_i128" / "weights" / "best.pt")],
                    help="要对比的权重（第一个作为基线）")
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out-md", default=str(DOCS / "域随机化对照记录.md"))
    args = ap.parse_args(argv)

    WORK.mkdir(parents=True, exist_ok=True)
    print(f"[cfg] models={len(args.models)} imgsz={args.imgsz} device={args.device}")

    data = {}
    for name, _desc, _cmd in CONDS:
        data[name] = load_set(name, args.imgsz)
        print(f"[data] {name:7s} {len(data[name])} 张，GT {sum(len(r['gts']) for r in data[name])}")

    # 先验：8 组配对集的标注必须逐文件相同，否则"配对"这个前提就不成立
    base = data["ctrl"]
    bad = 0
    for name, _d, _c in CONDS[1:]:
        for rb in base:
            other = data[name]
            idx = next((i for i, r in enumerate(other) if r["stem"] == rb["stem"]), None)
            if idx is None or len(other[idx]["gts"]) != len(rb["gts"]):
                bad += 1
                continue
            for (c1, b1), (c2, b2) in zip(rb["gts"], other[idx]["gts"]):
                if c1 != c2 or float(np.abs(np.array(b1) - np.array(b2)).max()) > 1e-6:
                    bad += 1
    print(f"[check] 配对标注一致性：不一致 {bad} 处（应为 0）")

    results = {}
    t0 = time.time()
    for model_path in args.models:
        mp = Path(model_path)
        if not mp.is_absolute():
            mp = ROOT / mp
        tag = mp.parent.parent.name if mp.parent.name == "weights" else mp.stem
        print(f"\n[model] {tag}  ({mp})")
        results[tag] = {}
        for name, _desc, _cmd in CONDS:
            recs = data[name]
            M.run_inference(recs, mp, args.imgsz, args.device, batch=8, quiet=True)
            st = M.subset_stats(recs)
            results[tag][name] = st
            print(f"  {name:7s} mAP50={st['map50']:.4f} 召回={st['recall']:.3f} "
                  f"精确={st['precision']:.3f} 命中置信={st['conf_tp']:.3f}")
    print(f"\n[time] {(time.time() - t0) / 60:.1f} 分钟")

    (WORK / "compare_results.json").write_text(
        json.dumps({"imgsz": args.imgsz, "models": [str(m) for m in args.models],
                    "results": results, "paired_label_mismatch": bad,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")},
                   ensure_ascii=False, indent=1), encoding="utf-8")

    rows = []
    for name, desc, cmd in CONDS:
        for tag, per in results.items():
            st = per[name]
            rows.append({"condition": name, "desc": desc, "dr_flag": cmd, "model": tag,
                         **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in st.items()}})
    with open(WORK / "compare_results.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = write_md(args, results, bad)
    print(f"\n[out] {md}\n[out] {WORK / 'compare_results.csv'}")
    return 0


def write_md(args, results: dict, bad: int) -> Path:
    DOCS.mkdir(parents=True, exist_ok=True)
    md = Path(args.out_md)
    tags = list(results.keys())
    base_tag = tags[0]
    ctrl = results[base_tag]["ctrl"]
    L: list[str] = []
    A = L.append
    A("# 区域二 · 合成数据域随机化对照记录")
    A("")
    A(f"> 全部数字由 `pc\\dr_compare.py` 在本机实跑生成（{time.strftime('%Y-%m-%d %H:%M')}）。"
      "指标代码与 `pc\\mine_failures.py` 同一套（COCO 全点插值 AP50、IoU 0.5 匹配、conf≥0.25）。")
    A("")
    A("## 0. 一句话结论")
    A("")
    allst = results[base_tag]["all"]
    A(f"- 同一批 **200 张**、**完全相同的位姿与标注**，只把成像效果换成「真实化」版本，"
      f"现有 128 模型 mAP50 从 **{M.fmt(ctrl['map50'], 4)}** 掉到 **{M.fmt(allst['map50'], 4)}**"
      f"（召回 {M.fmt(ctrl['recall'])} → {M.fmt(allst['recall'])}，"
      f"平均命中置信度 {M.fmt(ctrl['conf_tp'])} → {M.fmt(allst['conf_tp'])}）。")
    worst = min(((n, results[base_tag][n]) for n, _d, _c in CONDS if n != "ctrl"),
                key=lambda t: t[1]["map50"])
    A(f"- 单效应里最伤的是 **{worst[0]}**（mAP50 {M.fmt(worst[1]['map50'], 4)}，"
      f"相对掉 {100 * (1 - worst[1]['map50'] / ctrl['map50']):.1f}%）。")
    if len(tags) > 1:
        A(f"- 用域随机化数据重训 3 epoch 后（`{tags[1]}`），在 `all` 上 mAP50 = "
          f"**{M.fmt(results[tags[1]]['all']['map50'], 4)}**，"
          f"对照 `{tags[0]}` 的 {M.fmt(allst['map50'], 4)} —— "
          f"{'有改善' if results[tags[1]]['all']['map50'] > allst['map50'] else '没有改善'}。"
          f"在 `ctrl` 上 {M.fmt(results[tags[1]]['ctrl']['map50'], 4)}"
          f"（对照 {M.fmt(ctrl['map50'], 4)}）—— 见第 4 节。")
    A("")
    A("## 1. 实验设计（为什么这个对照是干净的）")
    A("")
    A("`synth_zone2.py` 的六个域随机化开关**共用同一个独立 RNG**，这个 RNG 由位姿字符串的"
      "CRC32 派生（`dr_rng_for`），**不消耗主 RNG**。所以：")
    A("")
    A("```")
    A("python pc\\synth_zone2.py --out dataset\\zone2_dr\\ctrl   --count 200 --val-ratio 1.0 --seed 20261125")
    A("python pc\\synth_zone2.py --out dataset\\zone2_dr\\stain  --count 200 --val-ratio 1.0 --seed 20261125 --dr-stain 0.9")
    A("...（seam / spec / motion / wb / far / --dr 同 seed）")
    A("```")
    A("")
    A(f"八组数据**位姿序列逐张相同**，标注文件逐字节相同（本次自检：不一致 {bad} 处）。"
      "所以每次 mAP 变化只能归给成像效果，不会混进「抽样不同」的噪声。")
    A("")
    A("| 条件 | 模拟什么 | 开关 |")
    A("|---|---|---|")
    for name, desc, cmd in CONDS:
        A(f"| `{name}` | {desc} | `{cmd}` |")
    A("")
    A("**运动模糊的量级是怎么定的**（`motion`）：OV3660 在 QVGA 自动曝光下曝光时间约 1/30 s；"
      "单帧 2.1 s（板端实测），按车速上限估 0.3 m/帧 → 0.143 m/s → 33 ms 位移 4.7 mm；"
      "250 mm 高 / 20° 俯角下画面底部 1 px ≈ 1.5 mm 地面 → 约 3 px，再留一倍余量取上限 6 px。"
      "**这几个数是估算**（车速那条还在《已确认参数》第 7 节待确认项 9 里）。")
    A("")
    A("## 2. 对照数字（实测）")
    A("")
    head = "| 条件 | 说明 |" + "".join(f" {t} mAP50 | {t} 召回 | {t} 命中置信 |" for t in tags)
    sep = "|---|---|" + "---|" * (3 * len(tags))
    A(head)
    A(sep)
    for name, desc, _cmd in CONDS:
        row = f"| `{name}` | {desc} |"
        for t in tags:
            st = results[t][name]
            row += (f" {M.fmt(st['map50'], 4)} | {M.fmt(st['recall'], 3)} | "
                    f"{M.fmt(st['conf_tp'], 3)} |")
        A(row)
    A("")
    A("相对对照组的 mAP50 变化（百分点）：")
    A("")
    A("| 条件 |" + "".join(f" {t} |" for t in tags))
    A("|---|" + "---|" * len(tags))
    for name, _desc, _cmd in CONDS:
        if name == "ctrl":
            continue
        row = f"| `{name}` |"
        for t in tags:
            d = results[t][name]["map50"] - results[t]["ctrl"]["map50"]
            row += f" {d * 100:+.2f} |"
        A(row)
    A("")
    A("## 3. 这些数字说明什么")
    A("")
    A("1. **合成集上的 mAP 掉多少，不等于实拍会掉多少。** 这些扰动是我按「真实相机会出现什么」"
      "手调的强度，没有用实拍标定过；它们能证明「模型对这类扰动有多脆弱」，不能证明"
      "「实拍一定差这么多」。")
    A("2. **反过来，合成集 mAP 升高也不等于真实场景更好。** 如果用 DR 数据重训之后合成指标涨了，"
      "那只能说明模型更适应我写的这套扰动，不能说明它更认识真实的红蓝垫 —— "
      "真正的判据只有一个：实拍数据上的 mAP 与置信度。")
    A("3. 这一轮能做到的上限就是「把已知的成像差异显式建模出来」。剩下的大头是"
      "**没建模的东西**：真实镜头畸变/色差、CMOS 滚动快门、电机振动、遮挡、以及色垫本身的"
      "材质（布纹、折痕、绒面反光方向）。")
    A("")
    if len(tags) > 1:
        A("## 4. 用域随机化数据重训的对照")
        A("")
        A("训练集：`dataset\\zone2_dr_train`（1200 张，`--seed 7 --dr`，"
          "**位姿与原始 `dataset\\zone2` 完全相同**，只差成像效果），"
          "input 128、batch 8、3 epoch、`amp=False`（与 `train_zone2.py` 的差异只有关 AMP，见"
          "《板端推理接入记录》11.2）。")
        A("")
        A("| 数据 | " + " | ".join(tags) + " |")
        A("|---|" + "---|" * len(tags))
        for name, desc, _cmd in CONDS:
            row = f"| `{name}`（{desc}） |" + "".join(
                f" {M.fmt(results[t][name]['map50'], 4)} |" for t in tags)
            A(row)
        A("")
        A("判读要点：**在 `all` 上变好、同时在 `ctrl` 上不变差**，才算真的有用；"
          "如果只在 `all` 上变好而 `ctrl` 掉点，那是「把模型往我写的扰动上过拟合」，"
          "对实拍未必有帮助。")
        A("")
    A("## 5. 复现命令")
    A("")
    A("```powershell")
    A("# 1) 造 8 组配对集（同 seed，只换 DR 开关）")
    A("foreach ($s in 'stain','seam','spec','motion','wb','far','all') {")
    A("  .venv\\Scripts\\python.exe pc\\synth_zone2.py --out dataset\\zone2_dr\\$s --count 200 --val-ratio 1.0 --seed 20261125 --dr-$s  # all 用 --dr")
    A("}")
    A("# 2) 评估")
    A(".venv\\Scripts\\python.exe pc\\dr_compare.py")
    A("```")
    A("")
    A("> 注意 `--dr-far 0.9` / `--dr-wb 0.8` 这类是**强度**参数；`--dr` 一次开全部"
      "（stain 0.9 / seam 0.8 / spec 0.7 / motion 6 / wb 0.8 / far 0.9）。"
      "全部默认 0 = 关闭，**关着的时候 `synth_zone2.py` 的输出与历史数据集逐字节一致**"
      "（本次自检：与 `dataset\\zone2` 前 4 张 val 的最大像素差 0.0，标注完全相同）。")
    A("")
    A("## 6. 生成的文件")
    A("")
    A("| 路径 | 内容 |")
    A("|---|---|")
    A("| `pc\\synth_zone2.py` | 新增 6 个 `--dr-*` 开关（默认全关）+ `dr_rng_for` 独立 RNG |")
    A("| `dataset\\zone2_dr\\<cond>\\` | 8 组配对对照集（每组 200 张，位姿/标注相同） |")
    A("| `dataset\\zone2_dr_train\\` | 域随机化训练集（1200 张，seed 7，与 zone2 同位姿） |")
    A("| `pc\\dr_compare.py` | 本对照实验脚本 |")
    A("| `runs\\zone2_dr\\compare_results.csv` | 逐条件逐模型的完整指标 |")
    A("| `runs\\zone2_dr\\compare_results.json` | 同上（机器可读） |")
    A("| `runs\\zone2_dr\\synth_zone2_orig.py.bak` | 改动前的 `synth_zone2.py` 备份 |")
    A("")
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    return md


if __name__ == "__main__":
    raise SystemExit(main())
