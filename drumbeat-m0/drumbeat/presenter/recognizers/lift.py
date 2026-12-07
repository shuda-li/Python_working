"""动态双手识别器：双手同时上举 → 跳跃。

**为什么换掉拍手**（2026-12-07 用户实测）：拍手要求两只手掌心几乎贴合，
而双手一旦贴住，MediaPipe 往往只剩一只手（甚至两只都没了）——判定最关键的那一帧
恰恰是拿不到数据的一帧；再加上「拍得够响够快」有身体协调门槛，实战里经常不响应。
上举没有接触、不互相遮挡，竖直方向还与「横甩突进」天然正交（一个是 y 变化、一个是 x 变化），
是这套摄像头条件下最稳的一个动态动作。

**判据**：在 `lift_window_ms` 窗口内上升 ≥ `lift_min_dy`（归一化 y 位移，y 轴向下为正，
所以上升是负值），且窗口内上升速度 ≥ `lift_speed_threshold`。

`lift_any_hand=true`（默认）时**任意一只手上挥即可**，`false` 时要求双手各自达标。
默认放宽成单手，是因为「握拳走路 + 上挥跳跃」时另一只手正握着拳保持走位，
强行要求双手同时抬起来会逼玩家先停下（2026-12-07 用户要求：保持前进的同时也能跳跃）。
单手判据靠「竖直方向 + 速度」区分：横甩是 x 方向，慢抬达不到速度。

**为什么用「两只手各自的位移」而不是两手平均高度**：两只手起始高度常常不一致
（一只手在胸前、一只手在腰侧），平均高度会把「一只手抬很高」误判成双手上举。

**会不会和双拳满堂彩冲突**：不会。双拳按住期间 `ActionArbitrator` 屏蔽跳跃，
这条路走的是同一条 JUMP 边沿，规则照样生效；而上举本身会让仲裁器临时取消满堂彩
（双手已经离开身前位置，不该再算「双拳按住」）。

阈值用 `tools/gesture_collect.py --set lift` 采集数据后标定，`tools/dynamic_verify.py --set lift` 回放验证。
"""
from __future__ import annotations

from collections import deque

from ..actions import EDGE, Action, Detection
from ..features import palm_center_norm

SIDES = ("left", "right")


class BothHandsLiftRecognizer:
    name = "lift"

    def __init__(self, params: dict) -> None:
        self.p = dict(params)
        self._win: dict = {s: deque() for s in SIDES}   # [(t, y)]
        self._dbg: dict = {}

    def reset(self) -> None:
        for s in SIDES:
            self._win[s].clear()
        self._dbg = {}

    def update(self, frame) -> list:
        p = self.p
        t = float(frame.t)
        enabled = bool(p.get("enable_jump", False))
        win_s = max(0.05, float(p.get("lift_window_ms", 250.0)) / 1000.0)
        min_dy = float(p.get("lift_min_dy", 0.18))
        min_v = float(p.get("lift_speed_threshold", 1.0))

        dbg: dict = {"lift_enabled": enabled, "lift_ready": False, "lift_side": ""}
        dy: dict = {}
        vv: dict = {}
        for side in SIDES:
            hand = frame.hands.get(side)
            win = self._win[side]
            if hand is None:
                win.clear()
                dy[side] = 0.0
                vv[side] = 0.0
                continue
            y = palm_center_norm(hand)[1]
            win.append((t, y))
            while win and t - win[0][0] > win_s:
                win.popleft()
            if len(win) < 3:
                dy[side] = 0.0
                vv[side] = 0.0
                continue
            t0, y0 = win[0]
            dt = t - t0
            delta = y - y0                       # 负值 = 手往上走
            dy[side] = delta
            vv[side] = (-delta / dt) if dt > 1e-6 else 0.0

        for side in SIDES:
            dbg[f"lift_dy_{side}"] = dy[side]
            dbg[f"lift_v_{side}"] = vv[side]

        both = all(frame.hands.get(s) is not None for s in SIDES)
        any_hand = bool(p.get("lift_any_hand", True))
        if not enabled or not (both or any_hand):
            self._dbg = dbg
            return []

        hit = [s for s in SIDES
               if frame.hands.get(s) is not None
               and dy[s] <= -min_dy and vv[s] >= min_v]
        if any_hand:
            ok = bool(hit)
        else:
            ok = all(dy[s] <= -min_dy and vv[s] >= min_v for s in SIDES)
        if not ok:
            self._dbg = dbg
            return []

        # 一次上举只出一条边沿：清窗后必须先把双手放下来再抬，才会重新攒够 3 帧。
        # 双手同时抬起时两边的窗口都会被清空，所以不会一帧报两个跳跃。
        for s in SIDES:
            self._win[s].clear()
        side = ""
        if hit and not both:
            side = hit[0]                       # 单手：标明是哪只手（走位保持要用）
        elif hit and both:
            side = max(hit, key=lambda s: vv[s]) if len(hit) == 1 else ""
        dbg["lift_ready"] = True
        dbg["lift_side"] = side
        self._dbg = dbg
        reason = "lift" if not side else f"lift_{side}"
        return [Detection(Action.JUMP, EDGE, t, reason, side)]

    def debug(self) -> dict:
        return dict(self._dbg)
