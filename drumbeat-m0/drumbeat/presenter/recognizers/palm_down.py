"""手面朝下识别器（**已从动作表移除，仅保留代码与实测记录**）。

判据本身是干净的：`ny ≤ -0.70` 且 `|nz| ≤ 0.60` → palmdown 组内帧命中 97.5%、
误判 0%，段级 27/27 命中、39 段负样本 0 误触发。

**为什么仍然默认关闭并从动作表里砍掉**：「自然下垂 / 搭在桌上」在物理上就是掌心朝下。
握拳组那批数据里 `relaxed` 有 **82.7%** 的帧满足判据，真实回放中握拳组 15.5%、
比耶组 23.2% 的段会被误触发——玩家一放松就持续下蹲。位置、掌宽、指尖朝向、
手指伸展度全部实测过，都分不开，所以这是**规则冲突**而不是阈值问题。

保留它有两个用处：报告里「计划但未完成 / 遇到什么问题」有实测数据可写；
离线验证工具（`tools/gesture_verify.py --crouch`）仍然能复现这个结论。
"""
from __future__ import annotations

from ...gesture import shapes
from ..actions import HOLD, Action, Detection
from .base import ShapeState, step_shape

SIDES = ("left", "right")


class PalmDownRecognizer:
    name = "palm_down"

    def __init__(self, params: dict) -> None:
        self.p = dict(params)
        self._down = {s: ShapeState() for s in SIDES}
        self._dbg: dict = {}

    def reset(self) -> None:
        for s in SIDES:
            self._down[s].reset()
        self._dbg = {}

    def update(self, frame) -> list:
        p = self.p
        t = float(frame.t)
        enabled = bool(p.get("enable_crouch", False))
        if not enabled:
            # 关闭时把状态清干净：否则上一局残留的状态会在打开开关那一帧诈尸
            for s in SIDES:
                self._down[s].reset()
            self._dbg = {"palm_down": {s: False for s in SIDES},
                         "raw_palm_down": {s: False for s in SIDES},
                         "crouch": False, "enabled": False}
            return []

        pd_ny = float(p.get("palmdown_ny_threshold", -0.70))
        pd_nz = float(p.get("palmdown_nz_threshold", 0.60))
        pd_ny_out = float(p.get("palmdown_exit_ny_threshold", -0.55))
        pd_nz_out = float(p.get("palmdown_exit_nz_threshold", 0.70))
        enter_s = max(0.0, float(p.get("crouch_enter_ms", 120.0)) / 1000.0)
        exit_s = max(0.0, float(p.get("crouch_exit_ms", 100.0)) / 1000.0)
        lost_s = max(0.0, float(p.get("crouch_lost_ms", 200.0)) / 1000.0)

        present = frame.hands
        d_raw: dict = {}
        d_loose: dict = {}
        for side in SIDES:
            hand = present.get(side)
            if hand is None:
                continue
            d_raw[side] = shapes.is_palm_down(hand.palm_down, pd_ny, pd_nz)
            d_loose[side] = shapes.is_palm_down(hand.palm_down, pd_ny_out, pd_nz_out)

        for side in SIDES:
            step_shape(self._down[side], side in present, d_raw.get(side, False),
                       d_loose.get(side, False), t, enter_s, exit_s, lost_s)

        downs = [s for s in SIDES if self._down[s].on]
        dets: list = []
        if downs:
            dets.append(Detection(Action.DOWN, HOLD, t, "palm_down_" + "+".join(downs),
                                  downs[0]))
        self._dbg = {
            "palm_down": {s: self._down[s].on for s in SIDES},
            "raw_palm_down": {s: bool(d_raw.get(s, False)) for s in SIDES},
            "crouch": bool(downs),
            "enabled": True,
        }
        return dets

    def debug(self) -> dict:
        return dict(self._dbg)
