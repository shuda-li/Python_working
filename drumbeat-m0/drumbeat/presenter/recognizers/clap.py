"""动态双手识别器：拍手 → 跳跃（**保留但默认关闭**，跳跃已改用「双手同时上举」）。

⚠ 2026-12-07 用户实测后弃用：拍手要求两只手掌心几乎贴合，**双手一贴住，
MediaPipe 常常只剩一只手甚至两只都丢**——判定最关键的那一帧恰好没有数据。
`lift.py`（双手同时上举）不接触、不遮挡，竖直方向还与横甩正交，已取代它作为跳跃判据。
这里仍保留完整实现：把 `enable_clap` 打开就能用（阈值已用 3447 帧数据标定），
Debug HUD 也一直显示掌心距/合拢速度，方便对着数字调姿势。

**判据（状态机两态）**：
1. **上膛（armed）**：双手掌心距超过 `clap_reopen_threshold` 才算「张开过」；
2. **击发**：已上膛时，掌心距掉到 `clap_close_threshold` 以下，且最近
   `clap_max_gap_ms` 窗口内的**收缩速度峰值**达标 → 出一条跳跃边沿，随即**卸膛**。

第二下拍手只要「张开到阈值以上」就重新上膛，不必再等一个 200ms 窗口同时包住
「分开 + 合拢」两件事——这正是连续拍手会被漏掉的原因（2026-12-07 用户需求：
连续拍手要能连续跳）。上膛阈值比合拢阈值宽松（0.24 vs 0.16），
因为人手连续拍时第二下的张开幅度通常比第一下小。

**为什么不是「上一帧分开、当前帧合拢」**：拍手是一个持续 ~200ms 的过程。
30fps 下双手从 0.56 归一化距离缩到 0.13 要跨 6~8 帧：速度峰值出现在中途
（距离还在 0.37），等距离真正掉到 0.13 时速度已经衰减。要求同一对相邻帧
同时满足「从 >0.28 掉到 <0.16」在物理上几乎不可能——实测 18 个正样本
全部漏检。改成窗口内取速度峰值后，正样本全部命中。

回放验收：3447 帧 / 8 类动作，17 段真实拍手全部命中，负样本 0 误触
（`single`/`slow_close`/`both_swing`/`open_palm` 等全不触发）。
唯一漏的两段是采集时双手完全没入镜（72/72、70/70 帧无手），不是判据问题。

双拳期间屏蔽拍手由 `ActionArbitrator` 负责，这里不做互斥判断。
"""
from __future__ import annotations

import math
from collections import deque

from ..actions import EDGE, Action, Detection
from ..features import palm_center_norm


class ClapRecognizer:
    name = "clap"

    def __init__(self, params: dict) -> None:
        self.p = dict(params)
        self._win: deque = deque()          # [(t, dist)]
        self._armed = False                 # 已经「张开过」→ 允许下一次合拢击发
        self._dbg: dict = {}

    def reset(self) -> None:
        self._win.clear()
        self._armed = False
        self._dbg = {}

    def update(self, frame) -> list:
        p = self.p
        t = float(frame.t)
        # 关掉时**照样算距离与速度**（Debug HUD 要显示，采集时也要看着它调姿势），
        # 只是不产出候选、也不积累判定历史——开关一旦打开，行为与从未关闭过完全一致。
        # 跳跃的主判据已经是 lift.py（双手同时上举），这里由 `enable_clap` 单独控制。
        enabled = bool(p.get("enable_clap", False))

        close_th = float(p.get("clap_close_threshold", 0.16))   # 归一化掌心距：合拢
        reopen_th = float(p.get("clap_reopen_threshold", 0.24))  # 张开到这么开才重新上膛
        max_gap_s = max(0.0, float(p.get("clap_max_gap_ms", 200.0)) / 1000.0)
        min_speed = float(p.get("clap_min_speed", 1.3))         # 归一化距离/秒

        left = frame.hands.get("left")
        right = frame.hands.get("right")
        if left is None or right is None:
            self._win.clear()
            self._dbg = {"clap_dist": None, "clap_speed": 0.0,
                         "clap_ready": False, "clap_armed": self._armed,
                         "clap_enabled": enabled}
            return []

        lx, ly = palm_center_norm(left)
        rx, ry = palm_center_norm(right)
        dist = math.dist((lx, ly), (rx, ry))

        if dist > reopen_th:
            # 张开了：上膛，并从这一刻重新开始量速度（上一轮的历史已经作废）
            self._armed = True
            self._win.clear()

        win = self._win
        win.append((t, dist))
        while win and t - win[0][0] > max_gap_s:
            win.popleft()

        dets: list = []
        speed = 0.0
        if len(win) >= 3:
            # 窗口内收缩速度峰值：相邻帧 (d_prev - d_cur)/dt 的最大值
            for i in range(1, len(win)):
                dt = win[i][0] - win[i - 1][0]
                if dt > 1e-6:
                    speed = max(speed, (win[i - 1][1] - win[i][1]) / dt)
        ready = self._armed and dist < close_th and speed >= min_speed
        if enabled and ready:
            dets.append(Detection(Action.JUMP, EDGE, t, "clap", ""))
            # 卸膛：一次拍手只出一条边沿。**下一次手张开到 reopen 阈值就自动重新上膛**，
            # 所以连续拍手 = 连续跳跃，不需要等窗口重新攒够「分开+合拢」。
            self._armed = False
            win.clear()
            self._dbg = {"clap_dist": dist, "clap_speed": speed,
                         "clap_ready": False, "clap_armed": False,
                         "clap_enabled": enabled}
            return dets

        self._dbg = {"clap_dist": dist, "clap_speed": speed,
                     "clap_ready": bool(ready), "clap_armed": self._armed,
                     "clap_enabled": enabled}
        return dets

    def debug(self) -> dict:
        return dict(self._dbg)
