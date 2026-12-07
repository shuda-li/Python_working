"""动态单手识别器：手突然大幅横移 → 左右突进。

**判据**：记录手掌中心最近 N 帧的归一化 x，用
`dx = x_t - x_t-N`、`v = dx / (t_t - t_t-N)`；**位移与速度同时过阈值**才成为候选。
方向决定突进方向：向右甩 → 右突进，向左甩 → 左突进（`swipe_side_lock=true`
时可退回到「右手只认右甩、左手只认左甩」的旧约定）。

**为什么不看手型**（2026-12-07 用户决定）：突进的语义是「手突然朝一个方向大幅移动」，
握拳与否和它无关。早期版本要求张开手，是为了避免「握着拳走位时被判成突进」；
放开手型后这个冲突**没有被藏起来，而是交给仲裁器显式处理**——突进触发后
屏蔽**产生突进的那只手**的走位（见 `ActionArbitrator`）。这比在识别器里
用「必须是张开手」暗地里回避冲突更符合「动态优先于静态」的仲裁设计。

**三道防误触**（都不依赖手型）：
1. 位移下限 `swipe_min_dx`：小幅晃动不算。
2. 速度下限 `swipe_speed_threshold`：慢慢移过去不算，必须「突然」。
3. 轨迹直线度 `swipe_min_directness`：`|净位移| ÷ 路径长度` 必须够高。
   关键点单帧抖动（跳一下又折回来）路径很长但净位移不大，会被挡掉；
   而「先往后收一点再甩出去」这种正常蓄力仍然能过。
另外窗口时间跨度有上限 `swipe_max_dt_ms`，手丢失后重新出现时窗口会被清空。

**为什么要在峰值处提交（`swipe_commit_ms`）**——2026-12-07 采集数据暴露的真问题：
窗口一旦刚过阈值就立刻开火，抓住的常常是「动作刚起步」那一小段（实测
dx≈0.10~0.20），而真正的甩动峰值是 dx≈0.5~0.7。人在甩手前几乎都会有一个
**反向的小蓄力**（想往右甩，手先往左收一点），于是「刚过阈值就开火」会稳定地
报出反向突进。改成：过阈值只是**挂起候选**，在 `swipe_commit_ms` 的时间片内
持续记录**位移绝对值最大的那一下**，时间片结束时按那一下的方向提交。
代价是约 100ms 的延迟，换来方向由「主导位移」决定而不是由「第一下抖动」决定。

⚠ `enable_dodge` 默认关闭；阈值由 `tools/swipe_sweep.py`（真实识别器扫参）
+ `tools/dynamic_verify.py`（真实流水线验收）在采集数据上确定后再打开。
"""
from __future__ import annotations

from collections import deque

from ..actions import EDGE, Action, Detection
from ..features import palm_center_norm

SIDES = ("left", "right")


class SwipeRecognizer:
    name = "swipe"

    def __init__(self, params: dict) -> None:
        self.p = dict(params)
        self._win: dict = {s: deque(maxlen=max(2, int(self.p.get(
            "swipe_window_frames", 5)))) for s in SIDES}
        self._pending: dict = {s: None for s in SIDES}
        self._last_fire: dict = {s: -1e9 for s in SIDES}
        self._dbg: dict = {}

    def reset(self) -> None:
        for s in SIDES:
            self._win[s].clear()
            self._pending[s] = None
            self._last_fire[s] = -1e9
        self._dbg = {}

    def update(self, frame) -> list:
        p = self.p
        t = float(frame.t)
        n = max(2, int(p.get("swipe_window_frames", 5)))
        for s in SIDES:
            if self._win[s].maxlen != n:
                self._win[s] = deque(self._win[s], maxlen=n)
        # 关掉时**照样维护滑动窗口并算速度/位移**（Debug HUD 要显示，采集时也要看着它调姿势），
        # 只是不产出候选——开关一旦打开，行为与从未关闭过完全一致。
        enabled = bool(p.get("enable_dodge", False))

        min_dx = float(p.get("swipe_min_dx", 0.18))            # 归一化位移下限
        speed_th = float(p.get("swipe_speed_threshold", 1.2))  # 归一化速度下限（/秒）
        max_dt = max(1e-3, float(p.get("swipe_max_dt_ms", 400.0)) / 1000.0)
        min_dir = float(p.get("swipe_min_directness", 0.6))
        commit_ms = max(0.0, float(p.get("swipe_commit_ms", 100.0)))
        refractory = max(0.0, float(p.get("swipe_refractory_ms", 250.0)) / 1000.0)
        side_lock = bool(p.get("swipe_side_lock", False))

        dets: list = []
        dbg: dict = {"swipe_enabled": enabled}
        for side in SIDES:
            hand = frame.hands.get(side)
            win = self._win[side]
            if hand is None:
                # 手不在画面：历史作废，重新出现时不会拿旧位置算出一个假位移
                win.clear()
                self._pending[side] = None
                dbg[f"swipe_v_{side}"] = 0.0
                dbg[f"swipe_dx_{side}"] = 0.0
                dbg[f"swipe_direct_{side}"] = 0.0
                dbg[f"swipe_best_{side}"] = 0.0
                continue
            x, _ = palm_center_norm(hand)
            win.append((t, x))
            if len(win) < n:
                dbg[f"swipe_v_{side}"] = 0.0
                dbg[f"swipe_dx_{side}"] = 0.0
                dbg[f"swipe_direct_{side}"] = 0.0
                dbg[f"swipe_best_{side}"] = 0.0
                continue
            t0, x0 = win[0]
            dt = t - t0
            dx = x - x0
            v = dx / dt if dt > 1e-6 else 0.0
            direct = self._directness(win, dx)
            pend = self._pending[side]
            dbg[f"swipe_v_{side}"] = v
            dbg[f"swipe_dx_{side}"] = dx
            dbg[f"swipe_direct_{side}"] = direct
            # best = 本段动作里「位移绝对值最大的那一下」，提交时按它决定方向
            dbg[f"swipe_best_{side}"] = pend["best"] if pend else 0.0
            if not enabled:
                continue                      # 只显示，不判

            if pend is None:
                if dt > max_dt:
                    continue                  # 窗口拉得太长（掉帧/卡顿），不判
                if t - self._last_fire[side] < refractory:
                    continue                  # 刚提交过一次，动作尾巴不再算
                if abs(dx) < min_dx or abs(v) < speed_th:
                    continue
                if direct < min_dir:
                    continue                  # 来回抖，不是「朝一个方向甩」
                # 不再立刻开火：先挂起，等这个时间片里的主导位移出现
                pend = {"t0": t, "best": dx, "dbg_v": v}
                self._pending[side] = pend
                dbg[f"swipe_best_{side}"] = dx
                if commit_ms <= 0.0:
                    self._commit(side, dets, t, side_lock)
                continue

            # 挂起中：记录时间片内位移绝对值最大的那一下（方向以它为准）
            if abs(dx) > abs(pend["best"]):
                pend["best"] = dx
                pend["dbg_v"] = v
                dbg[f"swipe_best_{side}"] = dx
            if (t - pend["t0"]) * 1000.0 >= commit_ms:
                self._commit(side, dets, t, side_lock)
        self._dbg = dbg
        return dets

    def _commit(self, side: str, dets: list, t: float, side_lock: bool) -> None:
        """按挂起期间的主导位移方向提交，并清空窗口（一次甩动只出一条边沿）。"""
        pend = self._pending[side]
        self._pending[side] = None
        self._win[side].clear()
        if pend is None:
            return
        self._last_fire[side] = t
        best = float(pend["best"])
        if abs(best) < 1e-6:
            return
        if best > 0:
            if side_lock and side != "right":
                return
            dets.append(Detection(Action.DASH_RIGHT, EDGE, t,
                                  f"swipe_{side}_right", side))
        else:
            if side_lock and side != "left":
                return
            dets.append(Detection(Action.DASH_LEFT, EDGE, t,
                                  f"swipe_{side}_left", side))

    @staticmethod
    def _directness(win, dx: float) -> float:
        """轨迹直线度 = |净位移| ÷ 路径长度，范围 (0, 1]。

        1.0 = 笔直甩过去；越小说明来回折返越多（关键点抖动 / 手在原地比划）。
        """
        path = 0.0
        for i in range(1, len(win)):
            path += abs(win[i][1] - win[i - 1][1])
        if path <= 1e-6:
            return 0.0
        return min(1.0, abs(dx) / path)

    def debug(self) -> dict:
        return dict(self._dbg)
