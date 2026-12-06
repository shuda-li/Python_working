"""真实鼓棒追踪：无标记线段检测 + EMA 位移量敲击判定。

设计要点
--------
1. **检测**（detect_sticks）：Canny + HoughLinesP 在画面中找细长线段，
   过滤近水平的桌沿/屏幕边框，按中点 x 聚类成最多两根棒；
   每根棒取 y 较大的一端为「棒尖」。身份由画面位置决定：
   棒尖落在画面左半 = left，右半 = right——无需任何颜色标记。
2. **判定**（DisplacementJudge）：用户拍板的「位移量大就算敲」。
   每根棒维护一条 EMA 慢速基线（时间常数 baseline_tau_s）：
   - 缓慢移动时基线跟着走，偏移永远达不到阈值——漂移不误触；
   - 快速下挥时基线来不及跟，瞬间偏移超阈值——触发敲击；
   - 触发后必须回弹到基线附近（rearm_px）才重新武装，防连粘。
3. 骨架路径完整保留：本模块仅在 `--stick-track` 模式下启用。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class StickTrackConfig:
    # ---- 线段检测 ----
    roi_top_ratio: float = 0.30        # 只在画面 y > 30% 区域找棒（排除背景上部）
    canny_low: int = 40
    canny_high: int = 120
    min_len_ratio: float = 0.14        # 线段最短长度占画面宽比例
    min_angle_deg: float = 25.0        # 与水平线最小夹角（排除桌沿等近水平线）
    max_angle_deg: float = 90.0
    cluster_gap_ratio: float = 0.18    # 双棒中点 x 的最大间隙占画面宽比例
    max_sticks: int = 2
    # ---- 位移判定 ----
    baseline_tau_s: float = 2.0        # EMA 基线时间常数
    disp_threshold_px: float = 45.0    # 向下偏移超过该值触发敲击
    rearm_px: float = 12.0             # 回弹到基线附近多少像素内重新武装
    cooldown_ms: int = 80


@dataclass
class Stick:
    tip: tuple[float, float]           # 棒尖（y 较大的一端）
    base: tuple[float, float]          # 握持端（y 较小的一端）
    angle_deg: float                   # 与水平线夹角
    length_px: float
    hand: str = "single"               # 按画面位置分配: left / right / single


def detect_sticks(frame_bgr: np.ndarray, cfg: StickTrackConfig) -> list[Stick]:
    """检测画面中的鼓棒，返回按棒尖 x 排序的 Stick 列表（最多 2 根）。"""
    h, w = frame_bgr.shape[:2]
    y0 = int(h * cfg.roi_top_ratio)
    roi = frame_bgr[y0:, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, cfg.canny_low, cfg.canny_high)

    min_len = max(20, int(w * cfg.min_len_ratio))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=max(30, min_len // 2),
                            minLineLength=min_len, maxLineGap=12)
    if lines is None:
        return []

    segments: list[tuple[float, tuple, tuple, float]] = []  # (len, p_top, p_bottom, angle)
    tan_min = math.tan(math.radians(cfg.min_angle_deg))
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = math.hypot(dx, dy)
        if length < min_len or abs(dx) < 1e-6:
            continue
        angle = math.degrees(math.atan2(abs(dy), abs(dx)))
        if angle < cfg.min_angle_deg or angle > cfg.max_angle_deg:
            continue  # 近水平 → 桌沿/屏幕边，丢弃
        # 统一 top=较小 y（握持端）、bottom=较大 y（棒尖）
        p_top, p_bot = ((x1, y1), (x2, y2)) if y1 <= y2 else ((x2, y2), (x1, y1))
        segments.append((length, p_top, p_bot, angle))

    if not segments:
        return []

    # 按「棒尖 x」排序后找最大间隙切分成簇（最多 2 根）
    segments.sort(key=lambda s: s[2][0])
    gap_max = w * cfg.cluster_gap_ratio
    clusters: list[list] = [[segments[0]]]
    for seg in segments[1:]:
        if seg[2][0] - clusters[-1][-1][2][0] > gap_max and len(clusters) < cfg.max_sticks:
            clusters.append([seg])
        else:
            clusters[-1].append(seg)
    if len(clusters) > cfg.max_sticks:
        clusters.sort(key=lambda c: max(s[0] for s in c), reverse=True)
        clusters = clusters[:cfg.max_sticks]

    sticks: list[Stick] = []
    for cl in clusters:
        best = max(cl, key=lambda s: s[0])       # 簇内最长线段代表该棒
        length, p_top, p_bot, angle = best
        tip = (float(p_bot[0]), float(p_bot[1] + y0))   # 还原到全图坐标
        base = (float(p_top[0]), float(p_top[1] + y0))
        sticks.append(Stick(tip=tip, base=base, angle_deg=angle,
                            length_px=length, hand="single"))
    sticks.sort(key=lambda s: s.tip[0])
    if len(sticks) == 2:
        # 身份由相对位置决定：画面中更靠左的棒 = 左手，另一根 = 右手
        sticks[0].hand, sticks[1].hand = "left", "right"
    return sticks


@dataclass
class _JudgeState:
    baseline: float | None = None
    armed: bool = True
    last_fire_ms: int = -10_000
    last_dy: float = 0.0


class DisplacementJudge:
    """单根棒的位移量敲击判定（EMA 基线 + 阈值触发 + 回弹重置）。"""

    def __init__(self, cfg: StickTrackConfig, hand: str) -> None:
        self.cfg = cfg
        self.hand = hand
        self.st = _JudgeState()

    def reset(self) -> None:
        self.st = _JudgeState()

    def update(self, tip_y: float, now_ms: int, inside: bool = True) -> tuple[bool, float]:
        """喂入当前棒尖 y，返回 (是否触发敲击, 当前向下偏移 dy)。

        基线以 alpha = 1-exp(-dt/tau) 慢速跟随：30fps 下单帧仅移动约 1.6%
        的间距——快挥时基线几乎不动（dy 迅速超阈），悬停 2 秒后基线到位
        （dy 归零、重新武装），慢速漂移永远不会达到阈值。

        inside=False（棒尖不在鼓面椭圆内）时基线照常跟随但**不触发**：
        敲击发生在鼓面位置，快速横移路过鼓面上方不会误报——这是对纯位移
        判定「无法区分快速移动与快速下挥」缺陷的关键约束。
        """
        st = self.st
        cfg = self.cfg
        if st.baseline is None:
            st.baseline = tip_y
            st.armed = True
            return False, 0.0
        # 用墙钟估算 dt，限制在 [4ms, 200ms]，防止卡顿/长睡眠导致基线跳变
        dt = float(np.clip(now_ms - getattr(self, "_last_ms", now_ms - 33), 4, 200))
        alpha = 1.0 - math.exp(-dt / (cfg.baseline_tau_s * 1000.0))
        st.baseline += alpha * (tip_y - st.baseline)
        self._last_ms = now_ms

        dy = tip_y - st.baseline
        st.last_dy = dy

        fired = False
        if st.armed and inside and dy >= cfg.disp_threshold_px \
                and now_ms - st.last_fire_ms >= cfg.cooldown_ms:
            fired = True
            st.last_fire_ms = now_ms
            st.armed = False
        elif not st.armed and dy <= cfg.rearm_px:
            st.armed = True
        return fired, dy


@dataclass
class _PoseState:
    origin_x: float | None = None
    origin_y: float | None = None
    last_ms: int = -10_000


class PoseTracker:
    """单手自适应原点追踪（连续姿态控制用）。

    原点 = 手的「中间位置」参考。EMA 慢速跟随，但**只在手靠近原点时更新**：
    手偏移超过冻结距离后原点停住——否则持续偏移走位时原点会慢慢漂过去，
    走着走着就"回中"了。松手回中后原点恢复跟随，坐姿/机位变化自适应。
    """

    def __init__(self, cfg: "StickTrackConfig | None" = None,
                 tau_s: float = 1.5, freeze_x_px: float = 70.0,
                 freeze_y_px: float = 60.0, hand: str = "") -> None:
        self.cfg = cfg
        self.hand = hand
        self.tau_s = tau_s
        self.freeze_x_px = freeze_x_px
        self.freeze_y_px = freeze_y_px
        self.st = _PoseState()

    def reset(self) -> None:
        self.st = _PoseState()

    @property
    def ready(self) -> bool:
        return self.st.origin_x is not None

    def update(self, x: float, y: float, now_ms: int) -> tuple[float, float]:
        """喂入指尖位置，返回相对原点的偏移 (dx, dy)。原点近则跟随、远则冻结。"""
        st = self.st
        if st.origin_x is None:
            st.origin_x, st.origin_y = x, y
            st.last_ms = now_ms
            return 0.0, 0.0
        dt = float(np.clip(now_ms - st.last_ms, 4, 200))
        st.last_ms = now_ms
        dx = x - st.origin_x
        dy = y - st.origin_y
        alpha = 1.0 - math.exp(-dt / (self.tau_s * 1000.0))
        # 原点只在手靠近时跟随（冻结机制），偏移走位/举蹲时不漂移
        if abs(dx) < self.freeze_x_px:
            st.origin_x += alpha * (x - st.origin_x)
        if abs(dy) < self.freeze_y_px:
            st.origin_y += alpha * (y - st.origin_y)
        dx = x - st.origin_x
        dy = y - st.origin_y
        return dx, dy
