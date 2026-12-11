#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""decision_state_sim.py —— 板端决策状态机的 PC 复刻仿真（不依赖板子/场地/模型）。

用途
----
把固件 ``esp32/zone2_nav/zone2_nav.ino`` 里的决策规则原样搬成 Python：
  - 选最高置信蓝框、置信度双门（CONF_MIN / CONF_MIN_ENTER）
  - 转向滞环（DEAD_ON / DEAD_OFF）、转角时间截断
  - 进区四条件 + 2 秒停车复核
  - 台阶状态机 BOOT / SNAP / ACT / CONFIRM / DONE / FAIL
  - 照片上限、盲转次数上限、丢区超时、60s 总超时

输入是一串"每一步看到的观测"（有框给派生量，无框给 None），仿真器按固件
口径推进虚拟时钟、跳状态、出动作计划，最后打印轨迹和终态。

注意
----
本仿真只验证 **决策规则分支对不对**，不验证模型识别准不准、也不验证底盘
转速/距离（那些常量仍是待真机标定的推算值）。常量值与固件一一对应，改固件
常量时记得同步这里。

用法
----
    python pc/decision_state_sim.py            # 跑全部内置场景并断言
    python pc/decision_state_sim.py --trace   # 打印每一步轨迹
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from typing import Optional

# =====================================================================
# 1. 常量（照搬固件 zone2_nav.ino，值改动需与固件同步）
# =====================================================================

# 检测/置信度门
CONF_MIN = 0.45            # 转向/找目标门
CONF_MIN_ENTER = 0.35      # 进区判定门
NMS_IOU = 0.45
MAX_DET = 8

# 进区判定
ENTER_Y_MM = 950.0
ENTER_BOTTOM_MIN = 0.95
ENTER_AREA_MIN = 0.18
ENTER_E_MAX = 0.30
NEAR_Y_MM = 700.0
STOP_CONFIRM_MS = 2000

# 转向滞环与转角
DEAD_ON = 0.30
DEAD_OFF = 0.15
TURN_ARG = 30
TURN_GAIN_DEG_PER_E = 30.0
TURN_MIN_DEG = 2.0
TURN_MAX_DEG_FAR = 12.0
TURN_MAX_DEG_NEAR = 8.0

# 车速/帧率匹配（推算值，待标定）
STEP_MM_FAR = 250.0
STEP_MM_NEAR = 120.0
SPEED_MM_S_AT_ARG100 = 600.0
YAW_DEG_S_AT_ARG100 = 90.0
FWD_ARG_MIN = 12
FWD_ARG_MAX = 55
CYCLE_MS_INIT = 2634.0

# 台阶状态机步数/盲转上限（与 zone2_nav.ino 219-226 同步）
PHOTO_MAX = 16
BLIND_MAX = 2
BLIND_DEG_FIRST = 45.0     # 第 1 次盲转 45°
BLIND_DEG_SECOND = 90.0    # 第 2 次反向 90°（从 -45 扫到 +45）
BLIND_ARG = 30
BLIND_FIRST_LEFT = 1       # 1=左 2=右（固件里可被串口 side 覆盖）

# 超时兜底（与 zone2_nav.ino 217/226/232 同步）
LOST_STOP_MS = 12000
ACT_TIMEOUT_MS = 8000
RUN_TIMEOUT_MS = 60000

# 相机几何（只影响 yEst 换算；场景可直接喂 yest）
CAM_HEIGHT_MM = 250.0
CAM_PITCH_DEG = 20.0
CAM_FOV_H_DEG = 65.0
PAD_FAR_Y_MM = 1500.0

# 动作码（固件内部数字）：0=F 1=L 2=R 3=S
CMD_NAME = {0: "F", 1: "L", 2: "R", 3: "S"}

DEG2RAD = math.pi / 180.0


# =====================================================================
# 2. 辅助函数（对照固件 estYFromTop / speedForBudget）
# =====================================================================

def est_y_from_top(top_ratio: float, w: int = 320, h: int = 240) -> float:
    """对照固件 estYFromTop：top 比例 → 物理纵向距离 mm。"""
    k = (h / w) * 2.0 * math.tan(0.5 * CAM_FOV_H_DEG * DEG2RAD)
    u = (top_ratio - 0.5) * k
    theta = math.atan(u) / DEG2RAD + CAM_PITCH_DEG
    if theta <= 0.05:
        return -1.0e6
    return PAD_FAR_Y_MM - CAM_HEIGHT_MM / math.tan(theta * DEG2RAD)


def pick_candidate(cands: list[dict], valid_first: bool = False) -> dict:
    """对照固件 decide() 的选框规则。cands 是一帧内模型给出的所有蓝框。

    valid_first=False：固件现状（2026-11-29 之前）——纯按置信度取最高。
    valid_first=True ：改后——yest 有效的优先（位置能算出来才可能是地面上的垫子），
                       组内再比置信度。
    """
    if not cands:
        return None
    if not valid_first:
        return max(cands, key=lambda c: c["conf"])
    valid = [c for c in cands if -1000.0 < c["yest"] < 2500.0]
    if valid:
        # 取 yest 最大的：画面里最靠下的那块，车要压的是脚下这块
        return max(valid, key=lambda c: c["yest"])
    return max(cands, key=lambda c: c["conf"])


def speed_for_budget(budget_mm: float, cycle_ms: float) -> tuple[int, float]:
    """对照固件 speedForBudget：按每帧位移预算算 (arg, 占空比)。"""
    if cycle_ms < 300.0:
        cycle_ms = 300.0
    want = budget_mm * 1000.0 / cycle_ms              # mm/s
    a = want * 100.0 / SPEED_MM_S_AT_ARG100           # 需要的 arg
    if a >= FWD_ARG_MIN:
        arg = int(round(min(a, float(FWD_ARG_MAX))))
        duty = 1.0
    else:
        arg = FWD_ARG_MIN
        duty = max(0.05, a / float(FWD_ARG_MIN))
    return arg, duty


# =====================================================================
# 3. 决策输出与仿真器
# =====================================================================

@dataclass
class Decision:
    has_blue: bool = False
    conf: float = 0.0
    e: float = 0.0
    area: float = 0.0
    btm: float = 0.0
    top: float = 0.0
    yest: float = -1.0e6
    turn_cmd: int = 3
    turn_arg: int = 0
    turn_ms: int = 0
    cmd: int = 3
    arg: int = FWD_ARG_MIN
    run_ms: int = 0


# 状态枚举
BOOT, SNAP, ACT, CONFIRM, DONE, FAIL = "BOOT", "SNAP", "ACT", "CONFIRM", "DONE", "FAIL"


@dataclass
class NavSim:
    """板端导航状态机的可复刻仿真。阈值/耗时可用构造参数覆盖，便于隔离分支。"""

    infer_ms: int = 2100                 # 单步推理耗时（贴合真机 ~2.1s）
    lost_stop_ms: int = LOST_STOP_MS
    photo_max: int = PHOTO_MAX
    blind_max: int = BLIND_MAX
    blind_first_dir: int = BLIND_FIRST_LEFT   # 1=左先 2=右先（对照固件 g_blindFirstDir）
    act_timeout_ms: int = ACT_TIMEOUT_MS
    select_valid_first: bool = True      # 选框规则：True=改后（yest 有效优先）
    run_timeout_ms: int = RUN_TIMEOUT_MS

    now: int = 0
    state: str = SNAP
    photo: int = 0
    blind: int = 0
    enter_t0: int = 0
    last_seen: int = 0
    last_blue_yest: float = -1.0e6      # 最后一次"看见蓝框且 yEst 有效"的位置
    latch: bool = False
    cycle_ms: float = CYCLE_MS_INIT
    plan_ms: int = 0
    seg_t0: int = 0
    pending_act_ms: int = 0          # 上一步计划待执行的动作时长，下一步开头补到时钟
    finished: bool = False

    events: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)

    # ---- 内部：出一段计划 ----
    def _plan_stop(self) -> None:
        self.plan_ms = 0
        self.seg_t0 = self.now

    def _apply(self, d: Decision) -> None:
        self.plan_ms = d.turn_ms + d.run_ms
        self.seg_t0 = self.now

    def _plan_blind(self, d: Decision) -> None:
        # 对照固件 planBlindTurn：第 1 次 45°，第 2 次反向 90°。
        # 不能"左 90 + 右 90"——那会转回原点，净覆盖只有一侧。
        direction = self.blind_first_dir
        deg = BLIND_DEG_FIRST
        if self.blind >= 1:
            direction = 2 if direction == 1 else 1
            deg = BLIND_DEG_SECOND
        rate = YAW_DEG_S_AT_ARG100 * (BLIND_ARG / 100.0)
        ms = int(deg / rate * 1000.0)
        ms = max(150, ms)
        d.turn_cmd = direction
        d.turn_arg = BLIND_ARG
        d.turn_ms = ms
        d.cmd = 3
        d.arg = 0
        d.run_ms = 0
        d.has_blue = False

    # ---- 决策（对照固件 decide()）----
    def decide(self, obs: Optional[dict]) -> Decision:
        d = Decision()
        if obs is not None and obs.get("cands"):
            obs = pick_candidate(obs["cands"], self.select_valid_first)
        if obs is None or obs["conf"] < CONF_MIN_ENTER:
            d.has_blue = False
            self.latch = False
            return d

        d.has_blue = True
        d.conf = obs["conf"]
        d.e = obs["e"]
        d.area = obs["area"]
        d.btm = obs["btm"]
        d.top = obs["top"]
        d.yest = obs["yest"]

        near = d.yest >= NEAR_Y_MM
        fwd_arg, duty = speed_for_budget(
            STEP_MM_NEAR if near else STEP_MM_FAR, self.cycle_ms)

        # 转向滞环（对照固件 1127-1131）
        ae = abs(d.e)
        steer_ok = d.conf >= CONF_MIN and (-1000.0 < d.yest < 2500.0)
        if not steer_ok:
            self.latch = False
        if steer_ok and not self.latch and ae > DEAD_ON:
            self.latch = True
        if self.latch and (not steer_ok or ae < DEAD_OFF):
            self.latch = False

        turn_ms = 0
        if self.latch:
            deg = TURN_GAIN_DEG_PER_E * (ae - DEAD_OFF)
            dmax = TURN_MAX_DEG_NEAR if near else TURN_MAX_DEG_FAR
            deg = max(TURN_MIN_DEG, min(deg, dmax))
            rate = YAW_DEG_S_AT_ARG100 * (TURN_ARG / 100.0)
            turn_ms = int(deg / rate * 1000.0)
            turn_ms = max(150, turn_ms)
            turn_ms = min(turn_ms, int(0.60 * self.cycle_ms))
            d.turn_cmd = 1 if d.e < 0 else 2      # e<0 蓝区在左 → L
            d.turn_arg = TURN_ARG
        d.turn_ms = turn_ms

        span = self.cycle_ms - turn_ms if self.cycle_ms > turn_ms else 0.0
        d.run_ms = int(min(1.0, duty) * span)
        d.cmd = 0
        d.arg = fwd_arg
        return d

    # ---- 推进一步（一次决策观测）----
    def step(self, obs: Optional[dict]) -> None:
        if self.finished:
            return

        # 动作段看门狗（对照固件 ACT_TIMEOUT_MS）
        if self.pending_act_ms > self.act_timeout_ms:
            self._finish(FAIL, f"动作段超时 {self.pending_act_ms}ms → 失败")
            return

        # 先补上一步动作段的执行时长；动作段走完，ACT 回到 SNAP
        self.now += self.pending_act_ms
        self.pending_act_ms = 0
        if self.state == ACT:
            self.state = SNAP

        # 60s 总超时
        if self.now > self.run_timeout_ms:
            self._finish(FAIL, "60 秒到，停车判失败")
            return

        # SNAP / CONFIRM：取帧 → 推理 → 决策
        self.photo += 1
        d = self.decide(obs)
        if d.has_blue:
            self.last_seen = self.now
            if -1000.0 < d.yest < 2500.0:
                self.last_blue_yest = d.yest

        # 进入判定（与固件 1732-1740 同步）：yest 为主，bottomY 只进日志不参与判定
        # 框"还在但位置无效"（远边滑出画面顶，车已压上）也走沿用分支，否则真进区会被自己打断
        yest_ok = d.has_blue and (-1000.0 < d.yest < 2500.0)
        if yest_ok:
            cond = (d.yest >= ENTER_Y_MM and
                    d.area >= ENTER_AREA_MIN and abs(d.e) <= ENTER_E_MAX)
        else:
            # 框消失、或框在但 yest 无效：沿用"最后一次看见蓝框的位置"
            cond = (self.enter_t0 != 0 and
                    ENTER_Y_MM <= self.last_blue_yest <= PAD_FAR_Y_MM)

        # 照片次数上限
        if self.photo > self.photo_max:
            self._finish(FAIL, f"照片次数用完（{self.photo - 1} 张）→ 失败")
            self.now += self.infer_ms
            return

        if cond:
            if not self.enter_t0:
                self.enter_t0 = self.now
                self.events.append(
                    f"进入判定成立 yest={d.yest:.0f} area={d.area:.2f} "
                    f"btm={d.btm:.2f} → 停车确认 2s")
            if self.now - self.enter_t0 >= STOP_CONFIRM_MS:
                self._finish(DONE, "已进入蓝区并停稳 2 秒 → 本轮完成")
                self.now += self.infer_ms
                return
            self.state = CONFIRM
            self._plan_stop()
        else:
            # 进区复核中断 → 重新计时
            if self.enter_t0 and (self.now - self.enter_t0) < STOP_CONFIRM_MS:
                self.events.append("进入判定中断 → 2 秒重新计时（车保持停车）")
                self.enter_t0 = 0
                if self.state == CONFIRM:
                    self.state = SNAP

            if not d.has_blue:
                seen_ref = self.last_seen if self.last_seen else 0
                if self.now - seen_ref > self.lost_stop_ms:
                    self._finish(
                        FAIL, f"连续 {self.now - seen_ref}ms 看不见蓝区 → 停车失败")
                    self.now += self.infer_ms
                    return
                if self.blind < self.blind_max:
                    self._plan_blind(d)
                    self.blind += 1
                    self._apply(d)
                    self.events.append(f"未见蓝区 → 盲转第 {self.blind}/{self.blind_max} 次")
                    self.state = ACT
                    self.pending_act_ms = self.plan_ms
                else:
                    self._finish(FAIL, "盲转次数用完 → 失败")
                    self.now += self.infer_ms
                    return
            else:
                self._apply(d)
                self.state = ACT
                self.pending_act_ms = self.plan_ms

        self._record(obs, d)
        self.now += self.infer_ms

    def _finish(self, state: str, msg: str) -> None:
        self.state = state
        self.finished = True
        self.events.append(msg)
        self._plan_stop()

    def _record(self, obs: Optional[dict], d: Decision) -> None:
        act = CMD_NAME[d.turn_cmd] if d.turn_ms > 0 else CMD_NAME[d.cmd]
        self.trace.append({
            "now": self.now, "state": self.state, "photo": self.photo,
            "blind": self.blind, "obs": obs, "act": act,
            "turn_ms": d.turn_ms, "run_ms": d.run_ms,
            "plan_ms": self.plan_ms, "conf": d.conf, "e": d.e,
            "yest": d.yest,
        })


# =====================================================================
# 4. 场景用例
# =====================================================================

def box(conf: float, e: float, area: float, btm: float, top: float,
        yest: float) -> dict:
    return {"conf": conf, "e": e, "area": area, "btm": btm,
            "top": top, "yest": yest}


def run_scenario(name: str, observations: list[Optional[dict]],
                 infer_ms: int = 2100, lost_stop_ms: int = LOST_STOP_MS,
                 photo_max: int = PHOTO_MAX, blind_max: int = BLIND_MAX,
                 max_steps: int = 30) -> NavSim:
    sim = NavSim(infer_ms=infer_ms, lost_stop_ms=lost_stop_ms,
                 photo_max=photo_max, blind_max=blind_max)
    for i, obs in enumerate(observations):
        if sim.finished:
            break
        sim.step(obs)
        if i >= max_steps:
            break
    return sim


def _summary(sim: NavSim) -> str:
    last = sim.events[-1] if sim.events else "(无事件)"
    return f"终态={sim.state}  照片={sim.photo} 盲转={sim.blind}  末事件: {last}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", action="store_true", help="打印每一步轨迹")
    args = ap.parse_args()

    cases: list[tuple[str, str, NavSim, list[str]]] = []

    # S1 对准直行 → 进区成功
    s1 = run_scenario("S1", [
        box(0.60, -0.05, 0.30, 0.70, 0.30, 500),   # 远，对准，直行
        box(0.62,  0.03, 0.34, 0.85, 0.22, 800),   # 近，直行
        box(0.65,  0.02, 0.22, 0.97, 0.15, 980),   # 进区条件成立
        box(0.65,  0.02, 0.22, 0.97, 0.15, 980),   # 复核满 2s
    ])
    cases.append(("S1 对准直行进区成功", "应 DONE", s1, ["DONE"]))

    # S2 大幅偏左 → 先转向 L，回中后直行
    s2 = run_scenario("S2", [
        box(0.60, -0.40, 0.25, 0.60, 0.35, 400),   # |e|>DEAD_ON → 转 L
        box(0.60, -0.05, 0.25, 0.60, 0.35, 400),   # 回中 → 直行
    ])
    first_act = s2.trace[0]["act"] if s2.trace else "?"
    cases.append(("S2 偏左转向修正", f"首动作应 L（实际 {first_act}）", s2, ["L"]))

    # S3 丢框 → 触发盲转，最终失败
    s3 = run_scenario("S3", [
        box(0.50, 0.10, 0.25, 0.60, 0.35, 500),
        None, None, None, None,
    ])
    blind_fired = any("盲转" in e for e in s3.events)
    cases.append(("S3 丢框盲转后失败", f"应触发盲转={blind_fired}，终态 FAIL", s3, ["FAIL"]))

    # S4 进区复核中断 → 重新计时后成功（infer 调小，保证中断窗口可触发）
    s4 = run_scenario("S4", [
        box(0.65,  0.02, 0.22, 0.97, 0.15, 980),   # 首次成立
        box(0.55,  0.35, 0.20, 0.80, 0.20, 800),   # e 超限 → 中断重置
        box(0.65,  0.02, 0.22, 0.97, 0.15, 980),   # 再次成立
        box(0.65,  0.02, 0.22, 0.97, 0.15, 980),   # 复核中（未满 2s）
        box(0.65,  0.02, 0.22, 0.97, 0.15, 980),   # 复核满 2s → DONE
    ], infer_ms=1500)
    cases.append(("S4 复核中断重新计时成功", "应 DONE", s4, ["DONE"]))

    # S5 一直有框但不进区 → 照片次数用完失败
    # 用 photo_max=5 覆盖，只隔离"照片上限"这一条分支（默认 16 张跑完会先撞 60s 总超时）
    s5 = run_scenario("S5", [
        box(0.50, 0.20, 0.20, 0.70, 0.30, 500) for _ in range(6)
    ], photo_max=5)
    cases.append(("S5 照片次数用完失败", "应 FAIL（照片上限）", s5, ["FAIL"]))

    # S6 低置信框（0.35~0.45）→ 不转向
    s6 = run_scenario("S6", [
        box(0.40, -0.40, 0.25, 0.60, 0.35, 400),
    ])
    s6_turn = s6.trace[0]["turn_ms"] if s6.trace else -1
    cases.append(("S6 低置信不转向", f"turn_ms 应=0（实际 {s6_turn}）", s6, []))

    # S7 拉大丢区超时 → 两次盲转用完失败
    s7 = run_scenario("S7", [
        box(0.50, 0.10, 0.25, 0.60, 0.35, 500),
        None, None, None, None,
    ], lost_stop_ms=30000)
    cases.append(("S7 盲转两次用完失败", "应 FAIL（盲转用完）", s7, ["FAIL"]))

    # S8 假阳位置不合理（yest=2000，远超垫子远边 1500）→ 框消失后不许沿用，不能判成功
    s8 = run_scenario("S8", [
        box(0.80, 0.02, 0.25, 0.55, 0.20, 2000),   # 满足 yest>=950，但位置物理上不可能
        None, None, None, None, None,
    ], lost_stop_ms=30000)
    cases.append(("S8 假阳位置不合理不判成功", "应 FAIL（不许沿用）", s8, ["FAIL"]))

    # S9 现场画面演化（按实拍描述构造）：
    #   起点 红蓝在上/白在下 → 接近 蓝占满但还没到进区位置 → 压上 蓝在下、上方是其他区域。
    # 关键是"压上"这一段：车已经开进蓝垫，但画面里同时有真框（下方，yest 有效）
    # 和伪框（贴顶，yest 无效，conf 更高）。选错框就永远判不出进区，一路开过头。
    far_obs   = {"cands": [box(0.75, 0.35, 0.08, 0.42, 0.08, 1400)]}   # 蓝在上、白在下
    close_obs = {"cands": [box(0.78, 0.15, 0.12, 0.70, 0.10, 1200)]}   # 接近，但 area<0.18 不成立
    atop_obs  = {"cands": [
        box(0.70, 0.00, 0.35, 1.00, 0.50, 1100),      # 真蓝垫：在画面下方，位置能算
        box(0.90, 0.35, 0.20, 0.45, 0.00, -1.0e6),    # 上方其他区域：conf 更高，但位置无效
    ]}
    s9 = run_scenario("S9", [far_obs, close_obs] + [atop_obs] * 20)
    cases.append(("S9 压上后双框不许选错", "应 DONE（真框优先）", s9, ["DONE"]))

    # S10 板端实测复现（2026-11-29，模拟画面推板子拿到的真值）：
    #   压上后模型同时给出两个 cls=0 框：
    #     真蓝垫 conf 0.944 / yest 922，伪蓝块 conf 0.911 / yest 257
    #   伪框的 yest 也是"有效值"，只是小得多 —— 单靠"有效优先"挡不住。
    #   这里把伪框分数调高（现场光照/饱和度一变就会发生），验证"取 yest 最大"能否挡住。
    near_dual = {"cands": [box(0.94, 0.00, 0.43, 0.99, 0.56, 922)]}
    dual = {"cands": [
        box(0.94, 0.00, 0.43, 0.99, 0.56, 996),    # 真：最靠下
        box(0.95, -0.63, 0.10, 0.57, 0.33, 257),   # 伪：conf 更高，位置"有效"但很远
    ]}
    s10 = run_scenario("S10", [near_dual] + [dual] * 14)
    cases.append(("S10 伪框分数更高时不许选错", "应 DONE（取最靠下的）", s10, ["DONE"]))

    # ---- 输出 ----
    all_ok = True
    for title, expect, sim, must in cases:
        ok = True
        if "DONE" in must and sim.state != DONE:
            ok = False
        if "FAIL" in must and sim.state != FAIL:
            ok = False
        if title.startswith("S2") and sim.trace and sim.trace[0]["act"] != "L":
            ok = False
        if title.startswith("S6") and sim.trace and sim.trace[0]["turn_ms"] != 0:
            ok = False
        all_ok &= ok
        mark = "✓" if ok else "✗"
        print(f"{mark} {title}  [{expect}]")
        print(f"    {_summary(sim)}")
        if args.trace:
            for t in sim.trace:
                print(f"    t={t['now']:>6} {t['state']:<8} photo={t['photo']} "
                      f"blind={t['blind']} act={t['act']} turn={t['turn_ms']} "
                      f"run={t['run_ms']} conf={t['conf']:.2f} e={t['e']:+.2f} "
                      f"yest={t['yest']:.0f}")
            for e in sim.events:
                print(f"    · {e}")
        print()

    print("=" * 50)
    print("全部通过" if all_ok else "存在未通过场景，需核对规则")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
