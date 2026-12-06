#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""摄像头手势击鼓控制器（基础版）。

职责：
1. 用 MediaPipe HandLandmarker 实时检测手指/指尖，把食指指尖当作虚拟鼓槌。
2. 在摄像头画面中识别近似水平桌面，叠加一个虚拟椭圆击鼓区（AR 效果）。
3. 只有「指尖在椭圆内」且「出现明确的向下敲击桌面动作」才判定为有效击鼓。
4. 把椭圆内敲击位置、连续次数与节奏映射为角色动作，并通过外部接口输出。

外部输出接口（三条同时可用）：
- Python 回调：GestureController(on_action=callable)
- JSONL 文件：--jsonl output.jsonl
- UDP JSON：--udp-host 127.0.0.1 --udp-port 9977

输出事件统一 schema：drumbeat.gesture.v1，见 _action_event() / _state_event()。

依赖（使用工作区已有环境即可）：
    uv run python gesture_drum.py --display
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python

from stick_track import (DisplacementJudge, PoseTracker, StickTrackConfig,
                         detect_sticks)
from mediapipe.tasks.python import vision

SCHEMA = "drumbeat.gesture.v1"
ZONES = ("left", "center", "right")
ACTIONS = (
    "left", "right", "forward", "attack", "jump", "dodge", "finisher",
    "turn_left", "turn_right",
)

STATE_NO_HAND = "NO_HAND"
STATE_TRACKING = "TRACKING"
STATE_IN_ZONE = "IN_ZONE"
STATE_DOWNSTROKE = "DOWNSTROKE"
STATE_COOLDOWN = "COOLDOWN"


# --------------------------------------------------------------------------- 配置
@dataclass
class GestureConfig:
    """全部阈值集中在这里，改手感不需要改逻辑代码。"""

    # 摄像头 / 检测
    camera_index: int = 0
    max_hands: int = 2
    min_confidence: float = 0.3          # 手部检测置信度：近距离大手掌易漏检，降低以稳住
    min_tracking_confidence: float = 0.2 # VIDEO 模式跟踪置信度：过低会导致帧间频繁丢手
    target_fps: int = 30
    mirror: bool = True             # 采集端水平翻转：预览与检测均为非镜像视角
    two_hands: bool = True          # 双手双槌：分别识别左槌/右槌

    # 桌面识别（画面坐标比例）
    desk_y_ratio: float = 0.72
    desk_scan_top: float = 0.45
    desk_scan_bottom: float = 0.94
    desk_min_line_ratio: float = 0.28
    desk_max_tilt_deg: float = 8.0
    desk_smooth: float = 0.25

    # 椭圆击鼓区（相对画面宽度）
    ellipse_w_ratio: float = 0.46
    ellipse_h_ratio: float = 0.20
    ellipse_lift: float = 0.60       # 椭圆中心相对半轴高：1.0 = 底边贴桌面
    ellipse_cy_ratio: float | None = 0.90  # 鼓面中心 y 占画面高度比例；None=用 desk_y-ry*lift 旧公式
    zone_split: float = 0.34         # |nx| > 该值判为左/右区
    inside_tolerance: float = 0.12   # 椭圆方程容差，防边缘抖动

    # 敲击判定
    min_down_travel_px: float = 14.0
    min_down_speed_px_s: float = 180.0
    impact_rebound_px: float = 4.0
    stroke_timeout_ms: int = 520
    cooldown_ms: int = 60
    velocity_window_ms: int = 90

    # 动作模式
    decision_delay_ms: int = 360
    double_window_ms: int = 420
    triple_window_ms: int = 750
    alternate_window_ms: int = 1150
    fast_interval_ms: int = 195
    medium_interval_ms: int = 380

    # 双手双槌
    sync_window_ms: int = 120        # 双槌「同时」敲击的时间差阈值
    multi_jump_window_ms: int = 1500 # 连续同步敲击计入多段跳的间隔
    max_multi_jump: int = 3          # 多段跳上限

    # 骨架接触判定（默认方案）
    # 用完整 21 点手骨架的「最低接触点」越过鼓面命中线算敲击；不再需要握拳或虚拟鼓棒。
    # stick_* 字段保留仅为兼容旧配置 JSON / 验证脚本，主流程不再使用。
    stick_mode: bool = False           # 已废弃：旧虚拟鼓棒路径，默认关闭
    stick_length_px: float = 120.0
    stick_grip_ratio: float = 1.25
    stick_grip_min_fingers: int = 3
    stick_hit_offset_px: float = 0.0   # 命中线相对「比例位置」的额外 y 偏移
    hit_line_ratio: float = -0.6       # 命中线 = cy + ratio*ry；-0.6 ≈ 鼓面上沿下方，浅敲即触发
    contact_rearm_px: float = 10.0     # 接触点需回弹到命中线上方多少像素才允许再敲
    legacy_tip_mode: bool = False      # True=退回最早的指尖速度/行程/回弹判定

    # 真实鼓棒追踪（--stick-track）：无标记线段检测 + EMA 位移量敲击判定
    stick_track_mode: bool = False     # True=检测真实鼓棒，跳过 MediaPipe 推理
    disp_threshold_px: float = 45.0    # 追踪点向下偏移（相对 EMA 基线）触发阈值
    baseline_tau_s: float = 2.0        # 基线时间常数：慢移跟随、快挥触发
    disp_rearm_px: float = 12.0        # 回弹到基线附近多少像素重新武装
    disp_cooldown_ms: int = 80         # 位移判定冷却，防阈值附近抖动连触

    # 食指尖位移判定：**当前定案默认模式**（2026-12-04）——无虚拟鼓面、无 HIT 线、
    # 无位置约束，只看食指相对 EMA 慢速基线的向下偏移量是否到位
    fingertip_track_mode: bool = True

    # ---- 连续姿态控制（2026-12-04 定案范式：手位置持续控制）----
    # 走位：右手偏右=持续右走、左手偏左=持续左走、回中=停（自适应原点）
    # 跳：双手快速上扬（脉冲）；蹲：双手保持下压（按住持续）
    # 攻击：单手握拳；大招：双手握拳。旧戳击映射（R-L-R/RR/LL/RL/RRL/LLR）废弃，
    # 用 --tap-mode 可回退。
    pose_mode: bool = True
    walk_offset_px: float = 70.0       # x 偏移超过此值开始走
    walk_rearm_px: float = 40.0        # 回到原点附近此值内停走（迟滞，防抖）
    pose_origin_tau_s: float = 1.5     # 原点 EMA 时间常数（仅靠近时跟随）
    pose_entry_grace_ms: int = 300     # 手入画保护期：只建原点不触发
    walk_refresh_ms: int = 120         # 走位按住刷新周期
    walk_hold_ms: int = 260            # 每次刷新的按住时长（>刷新周期才连续）
    jump_up_px: float = 55.0           # 双手上扬幅度（相对原点向上）
    crouch_down_px: float = 45.0       # 双手下压幅度（相对原点向下）
    crouch_release_ratio: float = 0.6  # 松蹲：任一手 dy 回落到阈值×此比例
    jump_sync_window_ms: int = 150     # 双手上扬时刻差容忍
    pose_rearm_px: float = 20.0        # 跳后双手回位距离（重新可跳）
    crouch_refresh_ms: int = 150       # 蹲按住刷新周期
    crouch_hold_ms: int = 300          # 蹲按住时长
    fist_grace_ms: int = 150           # 单拳确认后等待另一手成拳的宽限

    # 握拳大招：任一手握拳并保持 fist_confirm_ms 触发一次 finisher，松开重置
    fist_confirm_ms: int = 200

    # 立体鼓（太鼓达人风）可视化
    drum_depth_px: float = 26.0        # 鼓身厚度（画面像素）
    drum_hit_flash_ms: int = 350       # 命中涟漪 / 分区闪光持续时长

    # 输出
    udp_host: str = "127.0.0.1"
    udp_port: int = 9977
    state_hz: int = 10

    @classmethod
    def from_json(cls, path: str | Path) -> "GestureConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in known})


# --------------------------------------------------------------------------- 工具
def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _now_ms() -> int:
    return int(time.monotonic() * 1000)


def _find_model(explicit: str | None = None) -> Path:
    """优先显式路径，其次项目内 models/，最后工作区父目录的 models/。"""
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"手部模型不存在：{p}")
        return p
    here = Path(__file__).resolve().parent
    for base in (here, here.parent):
        p = base / "models" / "hand_landmarker.task"
        if p.is_file():
            return p
    raise FileNotFoundError(
        "找不到 hand_landmarker.task；请放到项目 models/ 目录或用 --model 指定。"
    )


def detect_desk_y(frame_bgr: np.ndarray, cfg: GestureConfig, previous: float | None = None) -> float:
    """在画面下半部找最长、最接近水平的直线，作为桌面高度 y。

    找不到时回退到配置比例；有上一帧结果时做指数平滑，避免桌面线上下跳动。
    """
    h, w = frame_bgr.shape[:2]
    y0 = int(h * cfg.desk_scan_top)
    y1 = int(h * cfg.desk_scan_bottom)
    roi = frame_bgr[y0:y1, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=max(24, int(w * 0.10)),
        minLineLength=int(w * cfg.desk_min_line_ratio),
        maxLineGap=18,
    )
    candidates: list[tuple[float, float]] = []
    if lines is not None:
        # OpenCV 4 返回 (N,1,4)，OpenCV 5 实测返回 (N,4)，两种都兼容
        segments = lines[:, 0, :] if np.asarray(lines).ndim == 3 else np.asarray(lines)
        max_tilt = math.tan(math.radians(cfg.desk_max_tilt_deg))
        for x1, y1_, x2, y2_ in segments:
            dx, dy = x2 - x1, y2_ - y1_
            if abs(dx) < 1 or abs(dy / dx) > max_tilt:
                continue
            length = math.hypot(dx, dy)
            if length < w * cfg.desk_min_line_ratio:
                continue
            mid_y = y0 + (y1_ + y2_) / 2.0
            # 只认画面中下部的高长水平线，避免把架子/屏幕边缘当成桌面
            if mid_y < h * 0.55:
                continue
            # 越靠下的线越可能是桌面，给更高权重
            vertical_bias = 0.4 + 0.6 * ((mid_y - h * 0.55) / max(1.0, h * 0.39))
            candidates.append((mid_y, length * vertical_bias))
    if candidates:
        total = sum(weight for _, weight in candidates)
        detected = sum(y * weight for y, weight in candidates) / total
    else:
        detected = h * cfg.desk_y_ratio
    if previous is not None:
        a = _clamp(cfg.desk_smooth, 0.0, 1.0)
        detected = previous * (1.0 - a) + detected * a
    return float(_clamp(detected, h * 0.30, h * 0.94))


def ellipse_geometry(frame_bgr: np.ndarray, desk_y: float, cfg: GestureConfig) -> dict:
    h, w = frame_bgr.shape[:2]
    rx = max(12.0, w * cfg.ellipse_w_ratio / 2.0)
    ry = max(10.0, w * cfg.ellipse_h_ratio / 2.0)
    cx = w / 2.0
    # 默认按画面高度定位鼓面（贴合手自然落下的高度）；
    # ratio=None 时退回「桌面线 - ry*lift」旧公式，便于 A/B 对比与旧测试。
    if cfg.ellipse_cy_ratio is None:
        cy = desk_y - ry * cfg.ellipse_lift
    else:
        cy = h * cfg.ellipse_cy_ratio
    return {"cx": cx, "cy": cy, "rx": rx, "ry": ry, "desk_y": desk_y,
            "width": w, "height": h}


def hit_line_y(geo: dict, cfg: GestureConfig) -> float:
    """命中线 y = 椭圆中心 + ry 比例偏移 + 像素偏移（判定与绘制共用此函数）。

    hit_line_ratio=-0.6（默认）时命中线位于鼓面上沿下方约 40% 处——手一碰
    到鼓皮附近即算过线。实测鼓面内 69% 的接触只有 42% 能越过中心线，把线
    从中心（ratio=0）上移是灵敏度调优的核心改动。
    """
    return geo["cy"] + cfg.hit_line_ratio * geo["ry"] + cfg.stick_hit_offset_px


def classify_tip(x: float, y: float, geo: dict, cfg: GestureConfig) -> tuple[bool, str, float]:
    """返回 (是否在椭圆内, 分区, 归一化半径)。"""
    nx = (x - geo["cx"]) / geo["rx"]
    ny = (y - geo["cy"]) / geo["ry"]
    r = math.hypot(nx, ny)
    inside = r <= 1.0 + cfg.inside_tolerance
    if nx < -cfg.zone_split:
        zone = "left"
    elif nx > cfg.zone_split:
        zone = "right"
    else:
        zone = "center"
    return inside, zone, r


# --------------------------------------------------------------------------- 虚拟鼓棒几何
# MediaPipe 21 点手部索引
LMP_WRIST = 0
LMP_THUMB_CMC, LMP_THUMB_MCP, LMP_THUMB_IP, LMP_THUMB_TIP = 1, 2, 3, 4
LMP_INDEX_MCP, LMP_INDEX_PIP, LMP_INDEX_DIP, LMP_INDEX_TIP = 5, 6, 7, 8
LMP_MIDDLE_MCP, LMP_MIDDLE_PIP, LMP_MIDDLE_DIP, LMP_MIDDLE_TIP = 9, 10, 11, 12
LMP_RING_MCP, LMP_RING_PIP, LMP_RING_DIP, LMP_RING_TIP = 13, 14, 15, 16
LMP_PINKY_MCP, LMP_PINKY_PIP, LMP_PINKY_DIP, LMP_PINKY_TIP = 17, 18, 19, 20

# 四根手指的 (MCP, PIP, DIP, TIP)，拇指单独判
_FINGER_CHAINS = (
    (LMP_INDEX_MCP, LMP_INDEX_PIP, LMP_INDEX_DIP, LMP_INDEX_TIP),
    (LMP_MIDDLE_MCP, LMP_MIDDLE_PIP, LMP_MIDDLE_DIP, LMP_MIDDLE_TIP),
    (LMP_RING_MCP, LMP_RING_PIP, LMP_RING_DIP, LMP_RING_TIP),
    (LMP_PINKY_MCP, LMP_PINKY_PIP, LMP_PINKY_DIP, LMP_PINKY_TIP),
)


def _dist2d(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def compute_stick(landmarks, cfg: GestureConfig) -> dict:
    """从 21 点手部骨架算出一根虚拟鼓棒的几何。

    设计（已与用户确认）：
    - 握点 = 手掌中心 = middle_MCP(9) 与 index_MCP(5)/ring_MCP(13) 的中点近似
    - 棒方向 = 腕(0) → 掌心(middle_MCP=9) 的单位向量（沿小臂方向）
    - 手握棒正中间：棒尖 = 握点 + 方向 × 半棒长；棒尾 = 握点 − 方向 × 半棒长
    - 握拳判定：对每根手指比较「指尖到腕距离 / 指根到腕距离」，比值低于
      stick_grip_ratio 视为弯曲；至少 stick_grip_min_fingers 根弯曲才算握住

    :param landmarks: 21 个 (x_px, y_px) 像素坐标序列
    :return: dict(grip, tip, butt, direction, gripped, bent_fingers, palm,
                  wrist, score, fingers_bent=[bool×4])
    """
    pts = [(float(p[0]), float(p[1])) for p in landmarks]
    wrist = pts[LMP_WRIST]
    palm = pts[LMP_MIDDLE_MCP]
    # 握点：掌心稍偏向指根，用 middle_mcp 与 index/ring 的 mcp 三者中点
    grip = (
        (pts[LMP_INDEX_MCP][0] + palm[0] + pts[LMP_RING_MCP][0]) / 3.0,
        (pts[LMP_INDEX_MCP][1] + palm[1] + pts[LMP_RING_MCP][1]) / 3.0,
    )
    # 方向：腕 → 掌心
    dx, dy = palm[0] - wrist[0], palm[1] - wrist[1]
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        direction = (0.0, -1.0)   # 无法判方向时默认朝画面上方
    else:
        direction = (dx / norm, dy / norm)
    half = cfg.stick_length_px / 2.0
    tip = (grip[0] + direction[0] * half, grip[1] + direction[1] * half)
    butt = (grip[0] - direction[0] * half, grip[1] - direction[1] * half)

    # 握拳判定：指尖/指根 到腕距离比
    fingers_bent: list[bool] = []
    for mcp, _pip, _dip, tip_i in _FINGER_CHAINS:
        d_root = _dist2d(pts[mcp], wrist)
        d_tip = _dist2d(pts[tip_i], wrist)
        ratio = d_tip / max(1e-6, d_root)
        fingers_bent.append(ratio < cfg.stick_grip_ratio)
    bent = sum(fingers_bent)
    gripped = bent >= cfg.stick_grip_min_fingers

    return {
        "grip": grip, "tip": tip, "butt": butt, "direction": direction,
        "gripped": gripped, "bent_fingers": bent, "fingers_bent": fingers_bent,
        "palm": palm, "wrist": wrist,
    }


def is_fist(landmarks, cfg: GestureConfig) -> bool:
    """握拳检测（判据与 compute_stick 一致）：≥min_fingers 根手指弯曲。

    用于「握拳 = 大招」触发：任一手握拳并保持 fist_confirm_ms 即触发一次
    finisher，松开后重置可再触发。握拳的手暂停食指位移判定。
    """
    pts = [(float(p[0]), float(p[1])) for p in landmarks]
    wrist = pts[LMP_WRIST]
    bent = 0
    for mcp, _pip, _dip, tip_i in _FINGER_CHAINS:
        d_root = _dist2d(pts[mcp], wrist)
        d_tip = _dist2d(pts[tip_i], wrist)
        if d_tip < d_root * cfg.stick_grip_ratio:
            bent += 1
    return bent >= cfg.stick_grip_min_fingers


# --------------------------------------------------------------------------- 骨架接触判定
# 手骨架连线（MediaPipe 21 点）
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),              # 拇指
    (0, 5), (5, 6), (6, 7), (7, 8),              # 食指
    (5, 9), (9, 10), (10, 11), (11, 12),         # 中指
    (9, 13), (13, 14), (14, 15), (15, 16),       # 无名指
    (13, 17), (17, 18), (18, 19), (19, 20),      # 小指
    (0, 17),                                      # 掌根
)

# 可接触鼓面的骨架点：五指指尖 + 各指 PIP/DIP + 掌心，排除腕部（腕部通常高于鼓面）
CONTACT_LANDMARKS = (
    LMP_THUMB_TIP, LMP_INDEX_TIP, LMP_MIDDLE_TIP, LMP_RING_TIP, LMP_PINKY_TIP,
    LMP_INDEX_PIP, LMP_INDEX_DIP, LMP_MIDDLE_PIP, LMP_MIDDLE_DIP,
    LMP_RING_PIP, LMP_RING_DIP, LMP_PINKY_PIP, LMP_PINKY_DIP,
    LMP_MIDDLE_MCP,
)


def compute_contact(landmarks, cfg: GestureConfig) -> dict:
    """从 21 点骨架算出「接触鼓面的点」。

    取所有可接触骨架点中 y 最大（画面最靠下）的那个点作为接触点 —— 手往鼓面
    落时，最先碰到鼓面的就是它。返回 point / index / points，供判定与骨架绘制共用。
    """
    pts = [(float(p[0]), float(p[1])) for p in landmarks]
    idx = max(CONTACT_LANDMARKS, key=lambda i: pts[i][1])
    return {"point": pts[idx], "index": idx, "points": pts}


# --------------------------------------------------------------------------- 输出
class JsonlSink:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def send(self, event: dict) -> None:
        line = json.dumps(event, ensure_ascii=False) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)

    def close(self) -> None:
        pass


class UdpSink:
    def __init__(self, host: str, port: int) -> None:
        self.addr = (host, int(port))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, event: dict) -> None:
        try:
            self._sock.sendto(json.dumps(event, ensure_ascii=False).encode("utf-8"), self.addr)
        except OSError:
            pass

    def close(self) -> None:
        self._sock.close()


class CallbackSink:
    def __init__(self, fn: Callable[[dict], None]) -> None:
        self.fn = fn

    def send(self, event: dict) -> None:
        try:
            self.fn(event)
        except Exception:
            pass

    def close(self) -> None:
        pass


class CompositeSink:
    def __init__(self, sinks: Iterable) -> None:
        self.sinks = list(sinks)

    def send(self, event: dict) -> None:
        for sink in self.sinks:
            sink.send(event)

    def close(self) -> None:
        for sink in self.sinks:
            sink.close()


# --------------------------------------------------------------------------- 状态机
@dataclass
class Tap:
    t_ms: int
    zone: str
    confidence: float
    x: float
    y: float
    hand: str = "single"   # 鼓槌身份: left / right / single(单手模式)


class TapRecognizer:
    """纯逻辑识别器：不碰摄像头，便于用合成轨迹做单元测试。

    调用方每帧传入指尖像素坐标；process_tip() 返回 (state_event, [action_events])。
    若没有手，调用 lose_hand() 清空跟踪状态（但保留已记录敲击用于模式判定）。
    """

    def __init__(self, cfg: GestureConfig | None = None) -> None:
        self.cfg = cfg or GestureConfig()
        self.state = STATE_NO_HAND
        self.geo: dict | None = None
        # 按手分开的跟踪状态；"single" 用于单手模式/旧测试兼容
        self._histories: dict[str, deque[tuple[int, float, float]]] = {}
        self._strokes: dict[str, dict | None] = {}
        self._cooldowns: dict[str, int] = {}
        self._taps: list[Tap] = []
        self._event_id = 0
        self._last_tip: tuple[float, float] | None = None
        self._last_hand_score = 0.0
        self._active_hand = "single"
        self._multi_jump_count = 0
        self._last_sync_t_ms: int | None = None
        self.desk_y: float | None = None
        # 骨架接触点过线判定：每手 armed 状态 + 上一帧接触点 y
        self._stick_armed: dict[str, bool] = {}
        self._prev_tip_y: dict[str, float | None] = {}
        self._last_hit: dict | None = None   # 最近一次命中，供涟漪/闪光显示
        self._last_contact: dict | None = None  # 最近一次传入的骨架几何，供 state/绘制输出

    def _history(self, hand: str) -> deque[tuple[int, float, float]]:
        return self._histories.setdefault(hand, deque())

    def set_geometry(self, geo: dict) -> None:
        self.geo = geo
        self.desk_y = geo["desk_y"]

    def reset_tracking(self, hand: str | None = None) -> None:
        """只清空当前轨迹/strokes，保留已记录的敲击用于连击判定。

        hand=None 清空全部手；指定手只清该手。
        """
        hands = [hand] if hand is not None else list(self._histories.keys()) + ["single"]
        for h in hands:
            self._histories[h] = deque()
            self._strokes[h] = None
            self._stick_armed[h] = False
            self._prev_tip_y[h] = None
            # 冷却不在此重置：它是跨轨迹的防重复机制，由时间自然解除
        self._last_tip = None
        self._last_hand_score = 0.0

    def lose_hand(self, now_ms: int | None = None, hand: str | None = None) -> dict:
        """手离开画面视为本次手势中止：清空跟踪与未决敲击，防止滞后误报。"""
        now_ms = now_ms if now_ms is not None else _now_ms()
        self.reset_tracking(hand)
        self._taps.clear()
        self.state = STATE_NO_HAND
        return self._state_event(now_ms)

    # -------------------------------------------------- 核心：单次敲击判定
    def process_tip(self, x: float, y: float, hand_score: float,
                    now_ms: int | None = None, hand: str = "single",
                    emit_patterns: bool = True) -> tuple[dict, list[dict]]:
        cfg = self.cfg
        now_ms = now_ms if now_ms is not None else _now_ms()
        if self.geo is None:
            h, w = 480, 640
            self.set_geometry(ellipse_geometry(np.zeros((h, w, 3), np.uint8),
                                               h * cfg.desk_y_ratio, cfg))
        geo = self.geo
        inside, zone, radius = classify_tip(x, y, geo, cfg)
        self._active_hand = hand
        self._last_tip = (x, y)
        self._last_hand_score = float(hand_score)

        hist = self._history(hand)
        stroke = self._strokes.get(hand)
        cooldown_until = self._cooldowns.get(hand, 0)

        # 保留 ~velocity_window_ms 的历史，用于算垂直速度
        hist.append((now_ms, float(x), float(y)))
        cutoff = now_ms - cfg.velocity_window_ms
        while hist and hist[0][0] < cutoff:
            hist.popleft()

        vy = 0.0
        if len(hist) >= 2:
            t0, _, y0 = hist[0]
            dt = (now_ms - t0) / 1000.0
            if dt > 0.004:
                vy = (float(y) - y0) / dt

        actions: list[dict] = []

        if self.state == STATE_COOLDOWN and now_ms >= cooldown_until:
            self.state = STATE_IN_ZONE if inside else STATE_TRACKING

        # 没有下压动作：普通移动一律不触发
        if stroke is None:
            self.state = STATE_IN_ZONE if inside else STATE_TRACKING
            if (inside and vy >= cfg.min_down_speed_px_s
                    and now_ms >= cooldown_until):
                self._strokes[hand] = {
                    "start_t": now_ms,
                    "start_y": float(y),
                    "peak_y": float(y),
                    "peak_x": float(x),
                    "peak_t": now_ms,
                    "peak_inside": inside,
                    "hand": hand,
                }
                self.state = STATE_DOWNSTROKE
        else:
            s = stroke
            s["peak_y"] = max(s["peak_y"], float(y))
            if float(y) >= s["peak_y"] - 0.1:
                s["peak_x"], s["peak_t"] = float(x), now_ms
                s["peak_inside"] = inside
            travel = s["peak_y"] - s["start_y"]
            rebound = s["peak_y"] - float(y)
            timed_out = now_ms - s["start_t"] > cfg.stroke_timeout_ms
            left_zone = not inside and s["peak_inside"]
            if timed_out or left_zone:
                self._strokes[hand] = None
                self.state = STATE_IN_ZONE if inside else STATE_TRACKING
            elif (travel >= cfg.min_down_travel_px
                  and rebound >= cfg.impact_rebound_px
                  and s["peak_inside"]):
                impact_zone, impact_conf = self._zone_at(s["peak_x"], s["peak_y"], travel, vy)
                self._taps.append(Tap(now_ms, impact_zone, impact_conf,
                                      s["peak_x"], s["peak_y"], hand=hand))
                self._cooldowns[hand] = now_ms + cfg.cooldown_ms
                self._strokes[hand] = None
                self.state = STATE_COOLDOWN

        # 模式判决必须每帧推进：单击也要在判决窗口结束后输出，不能等下一次敲击。
        # 双手模式下由 process_hands 在所有手都喂完后统一调用一次，避免每只手各判一次。
        if emit_patterns:
            actions.extend(self._flush_patterns(now_ms))
        state_event = self._state_event(now_ms, vy=vy, inside=inside, zone=zone, radius=radius)
        return state_event, actions

    # -------------------------------------------------- 核心：骨架接触点过线命中
    def process_contact(self, contact_x: float, contact_y: float, hand_score: float,
                        now_ms: int | None = None, hand: str = "single",
                        emit_patterns: bool = True,
                        skeleton: dict | None = None) -> tuple[dict, list[dict]]:
        """完整手骨架模式：骨架接触点从上往下越过鼓面命中线即记一次敲击。

        接触点由 compute_contact() 从 21 点中取最靠近鼓面的点。armed 防止一次下落
        重复触发：命中后接触点须回到命中线上方 contact_rearm_px 才重新武装。
        """
        cfg = self.cfg
        now_ms = now_ms if now_ms is not None else _now_ms()
        if self.geo is None:
            h, w = 480, 640
            self.set_geometry(ellipse_geometry(np.zeros((h, w, 3), np.uint8),
                                               h * cfg.desk_y_ratio, cfg))
        geo = self.geo
        hit_y = hit_line_y(geo, cfg)
        inside, zone, radius = classify_tip(contact_x, contact_y, geo, cfg)

        self._active_hand = hand
        self._last_tip = (contact_x, contact_y)
        self._last_hand_score = float(hand_score)
        if skeleton is not None:
            self._last_contact = skeleton

        # armed 初始化：接触点在线上方才算已武装（避免手一进画面就误触发）
        if hand not in self._stick_armed:
            self._stick_armed[hand] = contact_y < hit_y - cfg.contact_rearm_px
        prev_y = self._prev_tip_y.get(hand)

        actions: list[dict] = []
        cooldown_until = self._cooldowns.get(hand, 0)
        self.state = STATE_IN_ZONE if inside else STATE_TRACKING

        armed = self._stick_armed[hand]
        crossed = (prev_y is not None and prev_y < hit_y and contact_y >= hit_y)
        if armed and crossed and now_ms >= cooldown_until:
            # 命中：位置用骨架接触点，zone 由其 x 决定
            _, impact_zone, _ = classify_tip(contact_x, hit_y, geo, cfg)
            conf = self._last_hand_score
            self._taps.append(Tap(now_ms, impact_zone, conf,
                                  contact_x, hit_y, hand=hand))
            self._cooldowns[hand] = now_ms + cfg.cooldown_ms
            self._stick_armed[hand] = False
            self.state = STATE_COOLDOWN
            self._last_hit = {"x": contact_x, "y": hit_y, "zone": impact_zone,
                              "hand": hand, "t_ms": now_ms}
        # 回弹到线上方 contact_rearm_px → 重新武装
        if contact_y < hit_y - cfg.contact_rearm_px:
            self._stick_armed[hand] = True
        self._prev_tip_y[hand] = contact_y

        if emit_patterns:
            actions.extend(self._flush_patterns(now_ms))
        state_event = self._state_event(now_ms, vy=0.0, inside=inside, zone=zone, radius=radius)
        return state_event, actions

    # 旧名兼容：外部脚本/测试仍可调用 process_stick_tip(..., stick=...)
    def process_stick_tip(self, tip_x: float, tip_y: float, hand_score: float,
                          now_ms: int | None = None, hand: str = "single",
                          emit_patterns: bool = True,
                          stick: dict | None = None) -> tuple[dict, list[dict]]:
        return self.process_contact(tip_x, tip_y, hand_score, now_ms, hand,
                                    emit_patterns, skeleton=stick)

    def ingest_external_tap(self, tap: Tap, now_ms: int) -> None:
        """外部判定源（真实鼓棒位移判定）注入的敲击。

        不经过过线/armed 路径——触发与否由调用方判定，这里只把 Tap 放入
        待判队列；动作消解（同步跳/交替/双击/单击）由调用方随后调用
        _flush_patterns(now_ms) 推进（受 decision_delay_ms 判决延迟约束）。
        """
        self._taps.append(tap)
        self.state = STATE_COOLDOWN

    def _zone_at(self, x: float, y: float, travel: float, vy: float) -> tuple[str, float]:
        inside, zone, radius = classify_tip(x, y, self.geo, self.cfg)
        speed_factor = _clamp(abs(vy) / max(1.0, self.cfg.min_down_speed_px_s * 2.0), 0.0, 1.0)
        travel_factor = _clamp(travel / max(1.0, self.cfg.min_down_travel_px * 2.0), 0.0, 1.0)
        margin = _clamp(1.0 - radius, 0.0, 1.0)
        conf = self._last_hand_score * (0.55 + 0.20 * speed_factor + 0.15 * travel_factor + 0.10 * margin)
        return zone, round(_clamp(conf, 0.0, 1.0), 3)

    def _flush_patterns(self, now_ms: int) -> list[dict]:
        """按 双槌同步 > 交替 > 同手双击 > 中心连击 > 单击 的优先级消解动作冲突。

        单手模式（所有 tap.hand == "single"）行为与旧版完全一致。
        双手模式下：转向/前进按鼓槌身份(hand)判定；左右槌同时在中心区敲击=跳跃，
        连续同步敲击累计多段跳（上限 max_multi_jump）。
        """
        cfg = self.cfg
        # 交替序列超时保护：prune 前先判断侧击是否构成「不同区交替」。
        pre_side = [t for t in self._taps if t.zone in ("left", "right")]
        pre_alternating = any(
            pre_side[i].zone != pre_side[i - 1].zone
            for i in range(1, len(pre_side))
        )
        self._taps = [t for t in self._taps
                      if now_ms - t.t_ms <= cfg.alternate_window_ms]
        if pre_alternating:
            post_side = [t for t in self._taps if t.zone in ("left", "right")]
            if len(post_side) < len(pre_side):
                self._taps = [t for t in self._taps if t.zone == "center"]
        if not self._taps:
            # 多段跳段数窗口过期则清零
            if (self._last_sync_t_ms is not None
                    and now_ms - self._last_sync_t_ms > cfg.multi_jump_window_ms):
                self._multi_jump_count = 0
            return []
        if now_ms - self._taps[-1].t_ms < cfg.decision_delay_ms:
            return []

        # ---- 0) 双手同时敲（RL，任意区）→ 跳跃 / 多段跳 ----
        # 在全部 taps 里找一左一右、时间差 <= sync_window 的一对；不再要求中心区
        if cfg.two_hands:
            sync = self._find_sync_pair(self._taps)
            if sync is not None:
                t_l, t_r = sync
                # 段数累计：距上次同步在窗口内则 +1（封顶 max），否则从 1 开始
                if (self._last_sync_t_ms is not None
                        and now_ms - self._last_sync_t_ms <= cfg.multi_jump_window_ms):
                    self._multi_jump_count = min(cfg.max_multi_jump,
                                                 self._multi_jump_count + 1)
                else:
                    self._multi_jump_count = 1
                self._last_sync_t_ms = now_ms
                pair = [t_l, t_r]
                ev = self._make_action("jump", pair, now_ms, {
                    "zone": "center", "tap_count": 2, "sync": True,
                    "hands": sorted([t_l.hand, t_r.hand]),
                    "multi_jump": self._multi_jump_count,
                    "intervals_ms": [abs(t_l.t_ms - t_r.t_ms)],
                })
                # 消费这一对，避免再被当成单槌中心单击/三连
                self._taps = [t for t in self._taps if t not in pair]
                actions = [ev]
                # 剩余 taps 仍可继续判定（如同时还有其他敲击），但本帧不再等判决延迟
                actions.extend(self._flush_patterns(now_ms))
                return actions

        # 多段跳段数窗口过期清零（没有新同步敲击时）
        if (self._last_sync_t_ms is not None
                and now_ms - self._last_sync_t_ms > cfg.multi_jump_window_ms):
            self._multi_jump_count = 0

        # 判定用的身份序列：双手模式用 hand，单手模式用 zone
        def ident(t: Tap) -> str:
            return t.hand if cfg.two_hands and t.hand in ("left", "right") else t.zone

        side = [t for t in self._taps if t.zone in ("left", "right")]

        # 1) 右槌-左槌-右槌 交替三次 → 前进
        #    单手模式沿用 zone 序列；双手模式按 hand 序列
        if len(side) >= 3:
            trio = side[-3:]
            seq = [ident(t) for t in trio]
            if (seq == ["right", "left", "right"]
                    and trio[-1].t_ms - trio[0].t_ms <= cfg.alternate_window_ms):
                ev = self._make_action("forward", trio, now_ms,
                                       {"tap_zones": [t.zone for t in trio],
                                        "tap_hands": seq, "direction": "current_facing",
                                        "hold_ms": 1200, "tap_count": 3,
                                        "pattern": "right-left-right"})
                self._taps.clear()
                return [ev]

        # 1.5) R-R-L → attack；L-L-R → dodge（三击序列，2026-12-04 用户定案映射）
        if len(side) >= 3:
            trio = side[-3:]
            seq = [ident(t) for t in trio]
            if trio[-1].t_ms - trio[0].t_ms <= cfg.triple_window_ms:
                if seq == ["right", "right", "left"]:
                    ev = self._make_action("attack", trio, now_ms,
                                           {"tap_hands": seq, "tap_count": 3,
                                            "pattern": "RRL"})
                    self._taps.clear()
                    return [ev]
                if seq == ["left", "left", "right"]:
                    ev = self._make_action("dodge", trio, now_ms,
                                           {"tap_hands": seq, "tap_count": 3,
                                            "pattern": "LLR"})
                    self._taps.clear()
                    return [ev]

        # 2) 同一身份双击 → 转向（双手模式按鼓槌，单手模式按屏幕侧）
        if len(side) >= 2 and ident(side[-1]) == ident(side[-2]):
            pair = side[-2:]
            if pair[1].t_ms - pair[0].t_ms <= cfg.double_window_ms:
                who = ident(pair[-1])
                action = "turn_left" if who == "left" else "turn_right"
                ev = self._make_action(action, pair, now_ms,
                                       {"zone": pair[-1].zone, "hand": pair[-1].hand,
                                        "direction": who, "tap_count": 2})
                self._taps = [t for t in self._taps if t.t_ms < pair[0].t_ms]
                return [ev]

        # 3) 中心三连已删除（2026-12-04 定案）：attack/dodge/finisher 分别由
        #    RRL / LLR / 握拳承担；center 单击走兜底 attack，center 双击由
        #    RL 同步跳覆盖。

        # 4) 两侧交替序列（不同身份）在窗口内：等第三击凑 forward，绝不落单击。
        if len(side) >= 2 and ident(side[-1]) != ident(side[-2]):
            if now_ms - side[0].t_ms < cfg.alternate_window_ms:
                return []
            # 窗口已过仍未凑成 forward：整段丢弃，不吐方向单击
            self._taps = [t for t in self._taps if t.zone == "center"]
            if not self._taps:
                return []

        # 5) 单击兜底（2026-12-04 用户定案：按手身份走位——右手戳=角色右移，
        #    左手戳=角色左移，与手伸到画面哪个分区无关）
        tap = self._taps[-1]
        if cfg.two_hands and tap.hand in ("left", "right"):
            action = tap.hand          # 右手→right，左手→left
        else:
            # 单手模式 / 身份未知（hand="single"）：回退按画面分区，center 兜底 attack
            action = {"left": "left", "right": "right", "center": "attack"}[tap.zone]
        ev = self._make_action(action, [tap], now_ms,
                               {"zone": tap.zone, "hand": tap.hand, "tap_count": 1})
        self._taps.clear()
        return [ev]

    def ingest_fist(self, now_ms: int, hold_ms: int) -> list[dict]:
        """握拳大招：直接产出 finisher 动作（不经 taps 消解，触发与否由调用方判定）。"""
        self._event_id += 1
        return [{
            "schema": SCHEMA,
            "type": "action",
            "event_id": self._event_id,
            "ts_ms": now_ms,
            "action": "finisher",
            "params": {"trigger": "fist", "hold_ms": hold_ms, "tap_count": 0,
                       "zone": "center"},
            "confidence": 1.0,
        }]

    def _find_sync_pair(self, taps: list[Tap]) -> tuple[Tap, Tap] | None:
        """在 taps 中找一左手一右手、时间差 <= sync_window 的一对（任意区）。"""
        lefts = [t for t in taps if t.hand == "left"]
        rights = [t for t in taps if t.hand == "right"]
        if not lefts or not rights:
            return None
        # 取最近的一对
        best = None
        best_dt = self.cfg.sync_window_ms + 1
        for l in reversed(lefts):
            for r in reversed(rights):
                dt = abs(l.t_ms - r.t_ms)
                if dt <= self.cfg.sync_window_ms and dt < best_dt:
                    best, best_dt = (l, r), dt
        return best

    def _make_action(self, action: str, taps: list[Tap], now_ms: int,
                     extra: dict) -> dict:
        self._event_id += 1
        conf = sum(t.confidence for t in taps) / len(taps)
        params = {
            "position": {"x": round(taps[-1].x, 2), "y": round(taps[-1].y, 2)},
            "zone": taps[-1].zone,
            "confidence_by_tap": [t.confidence for t in taps],
            "elapsed_ms": now_ms - taps[0].t_ms,
        }
        params.update(extra)
        return {
            "schema": SCHEMA,
            "type": "action",
            "event_id": self._event_id,
            "ts_ms": now_ms,
            "action": action,
            "params": params,
            "confidence": round(_clamp(conf, 0.0, 1.0), 3),
        }

    def _state_event(self, now_ms: int, vy: float = 0.0, inside: bool = False,
                     zone: str = "", radius: float = 0.0) -> dict:
        return {
            "schema": SCHEMA,
            "type": "state",
            "ts_ms": now_ms,
            "state": self.state,
            "hand_score": round(self._last_hand_score, 3),
            "hand": self._active_hand,
            "multi_jump": self._multi_jump_count,
            "tip": {
                "x": None if self._last_tip is None else round(self._last_tip[0], 2),
                "y": None if self._last_tip is None else round(self._last_tip[1], 2),
                "inside": inside,
                "zone": zone,
                "radius": round(radius, 3),
                "vy_px_s": round(vy, 1),
            },
            "ellipse": None if self.geo is None else {
                k: round(float(v), 2) for k, v in self.geo.items()
            },
            "skeleton": None if self._last_contact is None or "points" not in self._last_contact else {
                "points": [[round(float(x), 2), round(float(y), 2)]
                           for x, y in self._last_contact["points"]],
                "contact_index": self._last_contact.get("index"),
            },
            "hit": self._last_hit,
            "pending_taps": [{"zone": t.zone, "hand": t.hand} for t in self._taps],
        }


# --------------------------------------------------------------------------- 立体鼓绘制
def draw_taiko_drum(out: np.ndarray, geo: dict, cfg: GestureConfig,
                    hit: dict | None, now_ms: int) -> None:
    """在画面上画一个太鼓达人风格的立体鼓：鼓身 + 鼓皮 + 左中右分区 + 命中线。

    命中时按 hit 在落点画扩散涟漪，并让对应分区短暂高亮。
    """
    cx, cy = float(geo["cx"]), float(geo["cy"])
    rx, ry = float(geo["rx"]), float(geo["ry"])
    depth = float(cfg.drum_depth_px)
    h, w = out.shape[:2]

    # --- 鼓身（木桶）：上椭圆前弧 + 下椭圆前弧围成的侧壁 ---
    theta = np.linspace(0, math.pi, 32)
    top_arc = [(cx + rx * math.cos(t), cy + ry * math.sin(t)) for t in theta]
    bot_arc = [(cx + rx * math.cos(t), cy + depth + ry * math.sin(t))
               for t in theta[::-1]]
    wall = np.array(top_arc + bot_arc, np.int32)
    cv2.fillPoly(out, [wall], (55, 88, 145))     # 深木色（BGR）
    # 木纹竖条
    for frac in np.linspace(-0.9, 0.9, 11):
        x = cx + rx * frac
        y_top = cy + ry * math.sqrt(max(0.0, 1.0 - frac * frac))
        cv2.line(out, (int(x), int(y_top)), (int(x), int(y_top + depth)),
                 (38, 62, 112), 1, cv2.LINE_AA)

    # --- 鼓皮（奶油色椭圆） ---
    cv2.ellipse(out, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360,
                (208, 230, 248), -1)

    # --- 分区着色（clip 到椭圆内）---
    head_mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(head_mask, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360, 255, -1)
    s = cfg.zone_split
    # BGR 色调：左蓝 / 中绿 / 右橙
    zone_defs = (
        ("left", int(cx - rx), int(cx - s * rx), (215, 145, 80)),
        ("center", int(cx - s * rx), int(cx + s * rx), (125, 195, 120)),
        ("right", int(cx + s * rx), int(cx + rx), (80, 145, 215)),
    )
    recent = hit is not None and (now_ms - hit.get("t_ms", -10**9)) <= cfg.drum_hit_flash_ms
    hit_zone = hit.get("zone") if hit else None
    p = 0.0
    if recent:
        p = 1.0 - (now_ms - hit["t_ms"]) / max(1, cfg.drum_hit_flash_ms)
    for zone, x0, x1, tint in zone_defs:
        alpha = (0.22 + 0.5 * p) if (recent and zone == hit_zone) else 0.18
        zm = np.zeros((h, w), np.uint8)
        zm[:, max(0, x0):min(w, x1)] = 255
        zm = cv2.bitwise_and(zm, head_mask)
        sel = zm > 0
        if sel.any():
            dst = out[sel].astype(np.float32)
            out[sel] = np.clip(dst * (1 - alpha)
                               + np.asarray(tint, np.float32) * alpha,
                               0, 255).astype(np.uint8)

    # --- 鼓边 + 铆钉 + 靶心 ---
    cv2.ellipse(out, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360,
                (70, 105, 158), 5)
    cv2.ellipse(out, (int(cx), int(cy)),
                (int(rx * 0.96), int(ry * 0.9)), 0, 0, 360,
                (140, 175, 220), 1, cv2.LINE_AA)
    for ang in range(0, 360, 30):
        t = math.radians(ang)
        bx = int(cx + rx * 0.91 * math.cos(t))
        by = int(cy + ry * 0.86 * math.sin(t))
        cv2.circle(out, (bx, by), 3, (95, 125, 178), -1, cv2.LINE_AA)
    cv2.ellipse(out, (int(cx), int(cy)),
                (max(1, int(rx * 0.34)), max(1, int(ry * 0.34))),
                0, 0, 360, (75, 115, 175), 2, cv2.LINE_AA)
    cv2.ellipse(out, (int(cx), int(cy)),
                (max(1, int(rx * 0.13)), max(1, int(ry * 0.13))),
                0, 0, 360, (75, 115, 175), 2, cv2.LINE_AA)

    # --- 命中线（手骨架接触点越过这条线算命中）---
    hit_y = int(hit_line_y({"cx": cx, "cy": cy, "rx": rx, "ry": ry}, cfg))
    cv2.line(out, (int(cx - rx * 0.98), hit_y), (int(cx + rx * 0.98), hit_y),
             (0, 215, 255), 1, cv2.LINE_AA)
    cv2.putText(out, "HIT", (int(cx - rx * 0.98), hit_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 215, 255), 1, cv2.LINE_AA)

    # --- 命中涟漪：落点扩散圆环 ---
    if recent:
        hx, hy = int(hit["x"]), int(hit["y"])
        for ring in range(3):
            rp = p - ring * 0.16
            if 0.0 <= rp <= 1.0:
                rad = int(8 + rp * 70)
                thick = max(1, int(3 * (1 - rp)))
                cv2.ellipse(out, (hx, hy), (rad, max(3, int(rad * ry / rx))),
                            0, 0, 360, (60, 225, 255), thick, cv2.LINE_AA)
    # 分区标签
    cv2.putText(out, "L", (int(cx - rx * 0.82), int(cy + 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 60, 110), 2, cv2.LINE_AA)
    cv2.putText(out, "R", (int(cx + rx * 0.82), int(cy + 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (110, 60, 40), 2, cv2.LINE_AA)


# --------------------------------------------------------------------------- 控制器
class GestureController:
    """摄像头 + 手部检测 + AR 叠加 + 输出汇聚。"""

    def __init__(self, cfg: GestureConfig | None = None, sinks: Iterable | None = None,
                 on_action: Callable[[dict], None] | None = None,
                 model_path: str | None = None) -> None:
        self.cfg = cfg or GestureConfig()
        self.recognizer = TapRecognizer(self.cfg)
        local_sinks = list(sinks or [])
        if on_action:
            local_sinks.append(CallbackSink(on_action))
        self.sink = CompositeSink(local_sinks)
        self._model_path = _find_model(model_path)
        self._landmarker = None
        self._cap = None
        self._running = False
        self._last_ts = 0
        self._last_state_emit = 0
        self._last_frame: np.ndarray | None = None
        self._last_lock = threading.Lock()
        self._hand_tips: dict[str, dict] = {}      # 当前帧各手接触点显示信息
        self._hand_sticks: dict[str, dict] = {}    # 旧鼓棒几何（兼容路径）
        self._hand_contacts: dict[str, dict] = {}  # 当前帧各手 21 点骨架 + 接触点
        # 真实鼓棒追踪（--stick-track）
        self._stick_judges: dict[str, DisplacementJudge] = {}
        self._last_sticks: list = []               # (Stick, dy, armed) 供预览绘制
        self._track_cfg = StickTrackConfig()
        self._last_fingertips: dict[str, dict] = {}  # 食指尖位移判定显示信息
        self._fist_since: int | None = None   # 握拳开始时刻（大招触发器）
        self._fist_fired = False              # 本次握拳是否已触发

        # ---- 连续姿态控制（pose_mode）状态 ----
        self._pose: dict[str, PoseTracker] = {}      # 每手自适应原点
        self._pose_enter: dict[str, int] = {}        # 每手入画时刻（保护期）
        self._pose_seen: dict[str, int] = {}         # 每手最近可见时刻
        self._fist_pending: dict[str, int] = {}      # hand -> 成拳确认时刻
        self._fist_fired_hands: set[str] = set()     # 已消费过拳事件的手（松开重置）
        self._walk_state: dict[str, str | None] = {} # 每手 walk 状态（迟滞）
        self._walk_dir: str | None = None            # 当前走位方向
        self._walk_next_refresh: int = 0             # 下次按住刷新时刻
        self._crouch_next_refresh: int = 0           # 下次蹲按住刷新时刻
        self._jump_fired = False                     # 本次上扬已触发跳
        self._hand_up_since: dict[str, int | None] = {}  # hand -> 上扬开始时刻
        self._last_hit_flash: dict | None = None     # 姿态模式触发闪光（可视化）

    def _init_detector(self) -> None:
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self._model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self.cfg.max_hands,
            min_hand_detection_confidence=self.cfg.min_confidence,
            min_tracking_confidence=self.cfg.min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def _next_ts(self) -> int:
        now = _now_ms()
        if now <= self._last_ts:
            now = self._last_ts + 1
        self._last_ts = now
        return now

    def process_frame(self, frame_bgr: np.ndarray) -> tuple[dict, list[dict]]:
        """处理一帧：镜像修正 → 更新几何 → 检测双手 → 驱动状态机 → 返回 (state, actions)。

        stick_track_mode 下改走真实鼓棒检测 + 位移判定，完全跳过 MediaPipe。
        """
        now = _now_ms()
        # 采集端翻转：预览、检测坐标统一为非镜像视角，操控方向与画面一致
        work = cv2.flip(frame_bgr, 1) if self.cfg.mirror else frame_bgr
        if self.cfg.stick_track_mode:
            return self._process_stick_frame(work, now)

        desk_y = detect_desk_y(work, self.cfg, self.recognizer.desk_y)
        geo = ellipse_geometry(work, desk_y, self.cfg)
        self.recognizer.set_geometry(geo)

        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(work, cv2.COLOR_BGR2RGB))
        result = self._landmarker.detect_for_video(image, self._next_ts())
        landmarks_list = result.hand_landmarks or []
        if not landmarks_list:
            self._hand_tips = {}
            state = self.recognizer.lose_hand(now)
            return state, []

        h, w = work.shape[:2]
        hands = result.handedness or []

        # 收集每只手的身份与置信度。MediaPipe 的 handedness 以「镜像自拍」为假设；
        # 采集端翻转后画面是非镜像的，故 Left/Right 需互换才是真实左右手。
        entries: list[dict] = []
        for i, lm in enumerate(landmarks_list):
            group = hands[i] if i < len(hands) else []
            mp_label = group[0].category_name if group else ""
            score = float(group[0].score) if group else 0.0
            if self.cfg.mirror:
                real = "right" if mp_label == "Left" else ("left" if mp_label == "Right" else "")
            else:
                real = "left" if mp_label == "Left" else ("right" if mp_label == "Right" else "")
            # 21 点转像素坐标
            pts = [(p.x * w, p.y * h) for p in lm]
            tip = lm[8]
            contact = compute_contact(pts, self.cfg)
            entry = {"x": tip.x * w, "y": tip.y * h, "score": score,
                     "hand": real, "index": i, "pts": pts,
                     "contact": contact, "fist": is_fist(pts, self.cfg)}
            if self.cfg.stick_mode:
                entry["stick"] = compute_stick(pts, self.cfg)
            entries.append(entry)

        # 同名手去重（抖动导致同一只手被报两次）：保留置信度最高的
        by_hand: dict[str, dict] = {}
        for e in entries:
            key = e["hand"] or f"unknown{e['index']}"
            if key not in by_hand or e["score"] > by_hand[key]["score"]:
                by_hand[key] = e

        # 供 AR 叠加：默认骨架接触点；旧模式用食指尖
        self._hand_sticks = {
            key: e["stick"] for key, e in by_hand.items() if "stick" in e
        }
        self._hand_contacts = {
            key: e["contact"] for key, e in by_hand.items() if "contact" in e
        }
        self._hand_tips = {}
        for key, e in by_hand.items():
            tx, ty = e["contact"]["point"]
            self._hand_tips[key] = {
                "x": tx, "y": ty, "score": e["score"],
                "inside": classify_tip(tx, ty, geo, self.cfg)[0],
                "zone": classify_tip(tx, ty, geo, self.cfg)[1],
            }

        # 食指尖位移判定模式：信号源换成食指尖（landmark 8），判定器复用
        if self.cfg.fingertip_track_mode:
            return self._feed_fingertip(by_hand, geo, now)

        def has_contact(e: dict) -> bool:
            """默认骨架模式：有接触点即有效；旧鼓棒模式需握拳。"""
            if self.cfg.stick_mode:
                return "stick" in e and e["stick"]["gripped"]
            return "contact" in e

        if not self.cfg.two_hands:
            # 旧单手模式：选置信度最高的一只，hand 记为 single
            best = max(entries, key=lambda e: e["score"])
            if self.cfg.stick_mode:
                if not has_contact(best):
                    self.recognizer.reset_tracking("single")
                    return self.recognizer.lose_hand(now), []
                state, actions = self.recognizer.process_contact(
                    best["stick"]["tip"][0], best["stick"]["tip"][1], best["score"],
                    now, hand="single", skeleton=best["contact"])
            elif self.cfg.legacy_tip_mode:
                state, actions = self.recognizer.process_tip(
                    best["x"], best["y"], best["score"], now, hand="single")
            else:
                cx, cy = best["contact"]["point"]
                state, actions = self.recognizer.process_contact(
                    cx, cy, best["score"], now, hand="single",
                    skeleton=best["contact"])
            return state, actions

        # 双手模式：先清理缺席手的跟踪，再逐手喂入（统一在末尾判决）
        present = {k for k, e in by_hand.items() if has_contact(e)}
        for hkey in ("left", "right"):
            if hkey not in present:
                self.recognizer.reset_tracking(hkey)
                self.recognizer._stick_armed[hkey] = False
                self.recognizer._prev_tip_y[hkey] = None

        def feed(e: dict, hkey: str) -> dict:
            if self.cfg.stick_mode and "stick" in e:
                return self.recognizer.process_contact(
                    e["stick"]["tip"][0], e["stick"]["tip"][1], e["score"],
                    now, hand=hkey, emit_patterns=False, skeleton=e["contact"])[0]
            if self.cfg.legacy_tip_mode:
                return self.recognizer.process_tip(
                    e["x"], e["y"], e["score"], now, hand=hkey, emit_patterns=False)[0]
            cx, cy = e["contact"]["point"]
            return self.recognizer.process_contact(
                cx, cy, e["score"], now, hand=hkey, emit_patterns=False,
                skeleton=e["contact"])[0]

        last_state = None
        for hkey in ("left", "right"):
            e = by_hand.get(hkey)
            if e is None or not has_contact(e):
                continue
            last_state = feed(e, hkey)
        if last_state is None:
            # 只有 unknown 手时，仍喂入但不带身份
            e = max(entries, key=lambda e: e["score"])
            if not has_contact(e):
                return self.recognizer.lose_hand(now), []
            last_state = feed(e, "single")
        # 让模式判决每帧推进：即使没有有效敲击也要 flush（超时/段数清零）
        actions = self.recognizer._flush_patterns(now)
        return last_state, actions

    # ------------------------------------------------ 真实鼓棒：检测 + 位移判定
    def _process_stick_frame(self, work: np.ndarray, now: int) -> tuple[dict, list[dict]]:
        """stick-track 模式主路径：线段检测双棒 → EMA 位移判定 → 模式判决层。

        完全不跑 MediaPipe：身份由棒尖画面位置决定（左=left / 右=right），
        敲击由「棒尖相对慢速基线的向下偏移」触发，zone 由棒尖 x 归类。
        """
        desk_y = detect_desk_y(work, self.cfg, self.recognizer.desk_y)
        geo = ellipse_geometry(work, desk_y, self.cfg)
        self.recognizer.set_geometry(geo)

        sticks = detect_sticks(work, self._track_cfg)
        self._last_sticks = []
        actions: list[dict] = []
        primary = None
        fired_flag = False

        for st in sticks:
            key = st.hand
            judge = self._stick_judges.get(key)
            if judge is None:
                judge = DisplacementJudge(self._judge_cfg(), key)
                self._stick_judges[key] = judge
            inside, zone, _ = classify_tip(st.tip[0], st.tip[1], geo, self.cfg)
            fired, dy = judge.update(st.tip[1], now, inside=inside)
            self._last_sticks.append((st, dy, judge.st.armed))
            if primary is None or key != "single":
                primary = {"x": st.tip[0], "y": st.tip[1], "hand": key,
                           "inside": inside, "zone": zone, "dy": dy}
            if fired:
                fired_flag = True
                tap = Tap(now, zone, 0.95, st.tip[0], st.tip[1], hand=key)
                self.recognizer.ingest_external_tap(tap, now)
                self.recognizer._last_hit = {
                    "x": st.tip[0], "y": st.tip[1], "zone": zone,
                    "hand": key, "t_ms": now,
                }

        if not sticks:
            state_name = STATE_NO_HAND
        elif fired_flag:
            state_name = STATE_COOLDOWN
        elif primary and primary["inside"]:
            state_name = STATE_IN_ZONE
        else:
            state_name = STATE_TRACKING

        # 每帧推进模式判决：tap 注入后需等 decision_delay_ms 窗口结束才消解成动作
        actions = self.recognizer._flush_patterns(now)

        state = {
            "ts_ms": now, "type": "state", "state": state_name,
            "hand": primary["hand"] if primary else None,
            "tip": None if primary is None else {
                "x": primary["x"], "y": primary["y"],
                "inside": primary["inside"], "zone": primary["zone"],
            },
            "ellipse": {"cx": geo["cx"], "cy": geo["cy"],
                        "rx": geo["rx"], "ry": geo["ry"]},
            "pending_taps": len(self.recognizer._taps),
            "multi_jump": 0,
            "sticks": [
                {"hand": st.hand, "tip": [round(st.tip[0], 1), round(st.tip[1], 1)],
                 "base": [round(st.base[0], 1), round(st.base[1], 1)],
                 "dy": round(dy, 1), "armed": armed}
                for st, dy, armed in self._last_sticks
            ],
            "hit": self.recognizer._last_hit,
        }
        return state, actions

    def _judge_cfg(self) -> "StickTrackConfig":
        """从 GestureConfig 平铺参数构造位移判定配置（检测参数用默认）。"""
        return StickTrackConfig(baseline_tau_s=self.cfg.baseline_tau_s,
                                disp_threshold_px=self.cfg.disp_threshold_px,
                                rearm_px=self.cfg.disp_rearm_px,
                                cooldown_ms=self.cfg.disp_cooldown_ms)

    # ------------------------------------------------ 食指尖位移判定
    def _feed_fingertip(self, by_hand: dict, geo: dict, now: int) -> tuple[dict, list[dict]]:
        """fingertip-track 主路径入口。

        pose_mode=True（2026-12-04 定案默认）：连续姿态控制——走停/跳蹲/握拳。
        pose_mode=False：旧食指位移戳击判定（--tap-mode 回退）。
        """
        if self.cfg.pose_mode:
            return self._feed_pose(by_hand, geo, now)
        return self._feed_fingertip_taps(by_hand, geo, now)

    def _emit(self, action: str, now: int, params: dict,
              conf: float = 0.95) -> dict:
        """姿态模式直接产出桥接动作事件（不经 taps 消解）。"""
        self.recognizer._event_id += 1
        return {"schema": SCHEMA, "type": "action",
                "event_id": self.recognizer._event_id, "ts_ms": now,
                "action": action, "params": params, "confidence": conf}

    def _flash(self, x: float, y: float, label: str, now: int) -> None:
        """姿态模式触发可视化闪光。"""
        self._last_hit_flash = {"x": x, "y": y, "label": label, "t_ms": now}
        self.recognizer._last_hit = {"x": x, "y": y, "zone": "center",
                                     "hand": "", "t_ms": now}

    def _feed_pose(self, by_hand: dict, geo: dict, now: int) -> tuple[dict, list[dict]]:
        """连续姿态控制主路径（2026-12-04 用户定案映射）：

        - 右手偏右 = 角色持续右走；左手偏左 = 持续左走；回中 = 停
        - 双手快速上扬 = 起跳（脉冲，回位后可再跳）
        - 双手保持下压 = 持续下蹲（按住保持，回位站起）
        - 单手握拳 = 攻击；双手握拳 = 大招（成拳确认 + 宽限期内另一手也成拳则大招）
        - 握拳的手暂停走位/跳蹲贡献（出拳动作不影响位移通道）
        - 手入画保护期 pose_entry_grace_ms：只建原点不触发
        """
        cfg = self.cfg
        actions: list[dict] = []

        if cfg.two_hands:
            feeds = {k: e for k, e in by_hand.items() if k in ("left", "right")}
        else:
            best = max(by_hand.values(), key=lambda e: e["score"]) if by_hand else None
            feeds = {"single": best} if best else {}

        # ---- 每手：入画/缺席管理、原点追踪、握拳状态机 ----
        pose_info: dict[str, dict] = {}
        for hkey in list(self._pose_seen):
            if hkey not in feeds and now - self._pose_seen[hkey] > 400:
                # 缺席超 400ms：原点与状态清零（回来重新入画保护）
                self._pose.pop(hkey, None)
                self._pose_enter.pop(hkey, None)
                self._pose_seen.pop(hkey, None)
                self._fist_pending.pop(hkey, None)
                self._fist_fired_hands.discard(hkey)
                self._walk_state.pop(hkey, None)
                self._hand_up_since.pop(hkey, None)

        fist_hands: set[str] = set()
        for hkey, e in feeds.items():
            x, y = e["x"], e["y"]
            fist = bool(e.get("fist"))
            if fist:
                fist_hands.add(hkey)
            if hkey not in self._pose_seen:
                self._pose_seen[hkey] = now
                self._pose_enter[hkey] = now
            self._pose_seen[hkey] = now

            tracker = self._pose.get(hkey)
            if tracker is None:
                tracker = PoseTracker(tau_s=cfg.pose_origin_tau_s,
                                      freeze_x_px=cfg.walk_offset_px,
                                      freeze_y_px=max(cfg.jump_up_px,
                                                      cfg.crouch_down_px),
                                      hand=hkey)
                self._pose[hkey] = tracker
            dx, dy = tracker.update(x, y, now)

            in_grace = now - self._pose_enter.get(hkey, now) < cfg.pose_entry_grace_ms
            pose_info[hkey] = {"x": x, "y": y, "dx": dx, "dy": dy,
                               "fist": fist, "grace": in_grace,
                               "score": e.get("score", 0.9)}

            # ---- 握拳状态机 ----
            if fist:
                if hkey not in self._fist_pending:
                    self._fist_pending[hkey] = now
            else:
                self._fist_pending.pop(hkey, None)
                self._fist_fired_hands.discard(hkey)

        # 拳事件判决：成拳确认 → 宽限期内另一手也成拳=大招，否则=攻击
        for hkey in list(self._fist_pending):
            since = self._fist_pending[hkey]
            if hkey not in pose_info:
                # 手在确认/宽限窗口内离开画面：不触发（姿态信息缺失），
                # 留在 pending 里等缺席超时清理，或手回来继续判决
                continue
            if now - since < cfg.fist_confirm_ms:
                continue
            if hkey in self._fist_fired_hands:
                continue
            other = next((k for k in self._fist_pending
                          if k != hkey and k in pose_info
                          and now - self._fist_pending[k] >= 0
                          and now - self._fist_pending[k] <= cfg.fist_grace_ms + cfg.fist_confirm_ms), None)
            if other is not None and other not in self._fist_fired_hands:
                actions.append(self._emit(
                    "finisher", now,
                    {"trigger": "fist", "hold_ms": now - min(since, self._fist_pending[other]),
                     "hands": [other, hkey], "tap_count": 0, "zone": "center"}, 1.0))
                self._fist_fired_hands.update({hkey, other})
                self._flash(pose_info[hkey]["x"], pose_info[hkey]["y"], "大招", now)
            elif now - since >= cfg.fist_confirm_ms + cfg.fist_grace_ms:
                actions.append(self._emit(
                    "attack", now,
                    {"trigger": "fist", "hold_ms": now - since,
                     "hand": hkey, "tap_count": 0,
                     "zone": "center"}, 0.95))
                self._fist_fired_hands.add(hkey)
                self._flash(pose_info[hkey]["x"], pose_info[hkey]["y"], "攻击", now)

        # ---- 走位：右手偏右=右走，左手偏左=左走（迟滞），双手冲突=停 ----
        walk_right = walk_left = False
        for hkey, info in pose_info.items():
            if info["fist"] or info["grace"]:
                self._walk_state[hkey] = None
                continue
            dx = info["dx"]
            state = self._walk_state.get(hkey)
            if state == "right":
                if dx <= cfg.walk_rearm_px:
                    self._walk_state[hkey] = None
                else:
                    walk_right = True
            elif state == "left":
                if dx >= -cfg.walk_rearm_px:
                    self._walk_state[hkey] = None
                else:
                    walk_left = True
            else:
                if hkey == "right" and dx >= cfg.walk_offset_px:
                    self._walk_state[hkey] = "right"
                    walk_right = True
                elif hkey == "left" and dx <= -cfg.walk_offset_px:
                    self._walk_state[hkey] = "left"
                    walk_left = True
                # 右手偏左 / 左手偏右：无语义，不动作
        if walk_right and walk_left:
            walk_right = walk_left = False   # 冲突（双手分开）：停

        new_dir = "right" if walk_right else "left" if walk_left else None
        if new_dir != self._walk_dir:
            self._walk_dir = new_dir
            self._walk_next_refresh = 0       # 方向变化立即刷新
        if new_dir and now >= self._walk_next_refresh:
            hand = "right" if new_dir == "right" else "left"
            actions.append(self._emit(
                new_dir, now,
                {"hold_ms": cfg.walk_hold_ms, "hand": hand, "mode": "pose",
                 "dx": round(pose_info.get(hand, {}).get("dx", 0.0), 1)}))
            self._walk_next_refresh = now + cfg.walk_refresh_ms

        # ---- 跳/蹲：双手 y 通道（非拳、非保护期的手才参与）----
        up_hands: list[str] = []
        down_hands: list[str] = []
        for hkey, info in pose_info.items():
            if info["fist"] or info["grace"]:
                self._hand_up_since[hkey] = None
                continue
            if info["dy"] <= -cfg.jump_up_px:
                if self._hand_up_since.get(hkey) is None:
                    self._hand_up_since[hkey] = now
                up_hands.append(hkey)
            else:
                self._hand_up_since[hkey] = None
            if info["dy"] >= cfg.crouch_down_px:
                down_hands.append(hkey)

        # 跳：双手都在上扬位（各自上扬开始时刻差 ≤ 窗口）→ 脉冲一次
        if (not self._jump_fired and len(up_hands) == 2
                and self._hand_up_since.get(up_hands[0]) is not None
                and self._hand_up_since.get(up_hands[1]) is not None
                and abs(self._hand_up_since[up_hands[0]]
                        - self._hand_up_since[up_hands[1]]) <= cfg.jump_sync_window_ms):
            self._jump_fired = True
            actions.append(self._emit(
                "jump", now, {"mode": "pose", "hands": sorted(up_hands),
                              "dy": [round(-pose_info[k]["dy"], 1) for k in up_hands]},
                0.95))
            self._flash(pose_info[up_hands[0]]["x"], pose_info[up_hands[0]]["y"],
                        "跳", now)
        if self._jump_fired and not up_hands and all(
                abs(pose_info[k]["dy"]) < cfg.pose_rearm_px
                for k in pose_info if not pose_info[k]["fist"]):
            self._jump_fired = False          # 双手回位 → 重新可跳

        # 蹲：双手保持下压 → 持续刷新按住；任一手回落 → 站起
        crouching = (len(down_hands) == 2
                     and all(not pose_info[k]["fist"] and not pose_info[k]["grace"]
                             for k in down_hands))
        if crouching and now >= self._crouch_next_refresh:
            actions.append(self._emit(
                "crouch", now,
                {"mode": "pose", "hands": sorted(down_hands),
                 "hold_ms": cfg.crouch_hold_ms,
                 "dy": [round(pose_info[k]["dy"], 1) for k in down_hands]}))
            self._crouch_next_refresh = now + cfg.crouch_refresh_ms
        elif not crouching:
            self._crouch_next_refresh = 0     # 站起后下次蹲立即刷新

        # ---- 显示信息 ----
        for hkey, info in pose_info.items():
            self._last_fingertips[hkey] = {
                "x": info["x"], "y": info["y"], "dy": info["dy"], "dx": info["dx"],
                "armed": True, "inside": True,
                "zone": "center", "fist": info["fist"], "grace": info["grace"],
                "origin": (self._pose[hkey].st.origin_x, self._pose[hkey].st.origin_y)
                if self._pose[hkey].ready else None,
            }
            self._hand_tips[hkey] = {"x": info["x"], "y": info["y"],
                                     "score": info["score"],
                                     "inside": True, "zone": "center"}
        for hkey in list(self._last_fingertips):
            if hkey not in pose_info:
                del self._last_fingertips[hkey]

        oneshot = any(a["action"] in ("attack", "finisher", "jump") for a in actions)
        state_name = (STATE_NO_HAND if not feeds
                      else STATE_COOLDOWN if oneshot
                      else STATE_TRACKING)

        state = {
            "ts_ms": now, "type": "state", "state": state_name,
            "hand": next(iter(feeds)) if feeds else None,
            "tip": ({"x": list(feeds.values())[0]["x"],
                     "y": list(feeds.values())[0]["y"],
                     "inside": True, "zone": "center"} if feeds else None),
            "ellipse": {"cx": geo["cx"], "cy": geo["cy"],
                        "rx": geo["rx"], "ry": geo["ry"]},
            "pending_taps": 0,
            "multi_jump": 0,
            "fist": bool(fist_hands),
            "pose": {
                "walk": self._walk_dir,
                "crouch": crouching,
                "jump_fired": self._jump_fired,
                "hands": [
                    {"hand": k, "x": round(v["x"], 1), "y": round(v["y"], 1),
                     "dx": round(v["dx"], 1), "dy": round(v["dy"], 1),
                     "fist": v["fist"], "grace": v["grace"]}
                    for k, v in pose_info.items()
                ],
            },
            "fingertips": [
                {"hand": k, "x": round(v["x"], 1), "y": round(v["y"], 1),
                 "dy": round(v["dy"], 1), "armed": True,
                 "fist": bool(v.get("fist"))}
                for k, v in self._last_fingertips.items()
            ],
            "hit": self.recognizer._last_hit,
        }
        return state, actions

    def _feed_fingertip_taps(self, by_hand: dict, geo: dict, now: int) -> tuple[dict, list[dict]]:
        """旧食指位移戳击路径（--tap-mode 回退用，逻辑不变）。"""
        actions: list[dict] = []
        fired_flag = False
        primary = None

        # 选择要喂的手：双手模式各喂各的；单手模式喂置信度最高的一只（身份记 single）
        if self.cfg.two_hands:
            feeds = {k: e for k, e in by_hand.items() if k in ("left", "right")}
        else:
            best = max(by_hand.values(), key=lambda e: e["score"]) if by_hand else None
            feeds = {"single": best} if best else {}

        for hkey, e in feeds.items():
            x, y = e["x"], e["y"]
            # 分区按画面横向位置（不再依赖椭圆几何）
            nx = (x - geo["width"] / 2.0) / max(1.0, geo["width"] / 2.0)
            zone = ("left" if nx < -self.cfg.zone_split
                    else "right" if nx > self.cfg.zone_split else "center")

            # 握拳 = 大招手势：该手暂停食指位移判定（握拳时指尖快速卷动，
            # 不暂停会把出拳动作误判成敲击），并喂入大招触发器
            if e.get("fist"):
                self._last_fingertips[hkey] = {"x": x, "y": y, "dy": 0.0,
                                               "armed": False, "inside": False,
                                               "zone": zone, "fist": True}
                if primary is None:
                    primary = {"x": x, "y": y, "hand": hkey,
                               "inside": False, "zone": zone}
                continue

            judge = self._stick_judges.get(hkey)
            if judge is None:
                judge = DisplacementJudge(self._judge_cfg(), hkey)
                self._stick_judges[hkey] = judge
            # 纯位移判定（2026-12-04 定案）：无虚拟鼓面、无 HIT 线、无位置约束——
            # 只看食指相对 EMA 基线的向下偏移量是否到位。
            inside = True
            fired, dy = judge.update(y, now, inside=inside)
            self._last_fingertips[hkey] = {"x": x, "y": y, "dy": dy,
                                           "armed": judge.st.armed,
                                           "inside": inside, "zone": zone,
                                           "fist": False}
            self._hand_tips[hkey] = {"x": x, "y": y, "score": e["score"],
                                     "inside": inside, "zone": zone}
            if primary is None or (hkey != "single" and primary["hand"] == "single"):
                primary = {"x": x, "y": y, "hand": hkey,
                           "inside": inside, "zone": zone}
            if fired:
                fired_flag = True
                self.recognizer.ingest_external_tap(
                    Tap(now, zone, max(0.5, e["score"]), x, y, hand=hkey), now)
                self.recognizer._last_hit = {"x": x, "y": y, "zone": zone,
                                             "hand": hkey, "t_ms": now}

        # 缺席手：判定器保留基线（手回来继续用），仅清显示
        for hkey in list(self._last_fingertips):
            if hkey not in feeds:
                del self._last_fingertips[hkey]

        # 握拳大招触发器：任一手握拳并保持 fist_confirm_ms → 一次 finisher；
        # 松开后重置。握拳的手已暂停位移判定，不会与戳击互扰。
        fist_hands = [k for k, e in feeds.items() if e.get("fist")]
        if fist_hands:
            if self._fist_since is None:
                self._fist_since = now
            hold = now - self._fist_since
            if hold >= self.cfg.fist_confirm_ms and not self._fist_fired:
                self._fist_fired = True
                actions.extend(self.recognizer.ingest_fist(now, hold))
        else:
            self._fist_since = None
            self._fist_fired = False

        if not feeds:
            state_name = STATE_NO_HAND
        elif fired_flag:
            state_name = STATE_COOLDOWN
        else:
            state_name = STATE_TRACKING

        # 每帧推进模式判决（tap 注入后等 decision_delay_ms 消解成动作）
        actions.extend(self.recognizer._flush_patterns(now))

        state = {
            "ts_ms": now, "type": "state", "state": state_name,
            "hand": primary["hand"] if primary else None,
            "tip": None if primary is None else {
                "x": primary["x"], "y": primary["y"],
                "inside": primary["inside"], "zone": primary["zone"],
            },
            "ellipse": {"cx": geo["cx"], "cy": geo["cy"],
                        "rx": geo["rx"], "ry": geo["ry"]},
            "pending_taps": len(self.recognizer._taps),
            "multi_jump": 0,
            "fist": bool(fist_hands),
            "fingertips": [
                {"hand": k, "x": round(v["x"], 1), "y": round(v["y"], 1),
                 "dy": round(v["dy"], 1), "armed": v["armed"],
                 "fist": bool(v.get("fist"))}
                for k, v in self._last_fingertips.items()
            ],
            "hit": self.recognizer._last_hit,
        }
        return state, actions

    def draw_overlay(self, frame_bgr: np.ndarray, state: dict) -> np.ndarray:
        """在画面上叠加桌面线、虚拟椭圆、虚拟鼓槌与状态文字。"""
        out = frame_bgr.copy()
        geo = self.recognizer.geo
        if geo is None:
            return out
        cx, cy = int(geo["cx"]), int(geo["cy"])
        rx, ry = int(geo["rx"]), int(geo["ry"])
        desk_y = int(geo["desk_y"])

        cv2.line(out, (0, desk_y), (geo["width"], desk_y), (255, 200, 80), 1)

        # 立体鼓（太鼓风）：食指尖位移模式不画（纯位移判定无鼓面）；
        # 骨架接触模式常驻；仅最早指尖模式退回简洁椭圆
        if self.cfg.fingertip_track_mode:
            # 三分区参考线（淡）：zone 按画面横向位置划分，供单击走位参考
            w = geo["width"]
            for fx in (w * (1.0 - self.cfg.zone_split) / 2.0,
                       w * (1.0 + self.cfg.zone_split) / 2.0):
                cv2.line(out, (int(fx), 0), (int(fx), geo["height"]),
                         (90, 90, 90), 1, cv2.LINE_AA)
        elif not self.cfg.legacy_tip_mode:
            draw_taiko_drum(out, geo, self.cfg,
                            self.recognizer._last_hit, _now_ms())
        else:
            cv2.ellipse(out, (cx, cy), (rx, ry), 0, 0, 360, (80, 220, 160), 2)
            cv2.ellipse(out, (cx, cy), (max(1, int(rx * self.cfg.zone_split)),
                                        max(1, int(ry * 0.92))), 0, 0, 360,
                        (90, 160, 220), 1)

        # 画每只手的完整 21 点骨架；接触点高亮，落在鼓面内时变亮色
        hand_colors = {"left": (255, 170, 60), "right": (60, 200, 255)}
        if self.cfg.stick_track_mode:
            # 鼓棒追踪模式：画棒身/棒尖/EMA 基线与偏移量
            for st, dy, armed in self._last_sticks:
                base = hand_colors.get(st.hand, (240, 240, 240))
                bx, by = int(st.base[0]), int(st.base[1])
                tx, ty = int(st.tip[0]), int(st.tip[1])
                cv2.line(out, (bx, by), (tx, ty), base, 5, cv2.LINE_AA)
                cv2.circle(out, (tx, ty), 8 if armed else 6, base, -1, cv2.LINE_AA)
                cv2.circle(out, (tx, ty), 8, (255, 255, 255), 1, cv2.LINE_AA)
                # 基线短横线 + 偏移量文本
                cv2.line(out, (tx - 24, int(st.tip[1] - dy)), (tx + 24, int(st.tip[1] - dy)),
                         (200, 200, 200), 1, cv2.LINE_AA)
                cv2.putText(out, f"{st.hand} dy={dy:.0f}{'*' if armed else ''}",
                            (tx + 10, ty - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, base, 1, cv2.LINE_AA)
            tips_to_draw = {}   # 鼓棒模式下不画骨架接触点
        else:
            tips_to_draw = {}
            if self.cfg.two_hands and self._hand_tips:
                tips_to_draw = self._hand_tips
            else:
                tip = state.get("tip") or {}
                if tip.get("x") is not None:
                    tips_to_draw = {"single": tip}
        # 食指尖位移模式：骨架照常绘制，另标注食指尖 dy（* = 已武装）
        if self.cfg.fingertip_track_mode:
            for hkey, v in self._last_fingertips.items():
                base = hand_colors.get(hkey, (240, 240, 240))
                tx, ty = int(v["x"]), int(v["y"])
                if v.get("fist"):
                    # 握拳 = 攻击/大招手势：实心方块标识，走位/跳蹲已暂停
                    cv2.rectangle(out, (tx - 12, ty - 12), (tx + 12, ty + 12),
                                  base, -1, cv2.LINE_AA)
                    cv2.putText(out, f"{hkey} FIST", (tx + 16, ty - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, base, 1, cv2.LINE_AA)
                    continue
                origin = v.get("origin")
                if origin and self.cfg.pose_mode:
                    # 姿态模式：画自适应原点十字 + 原点到指尖的偏移线
                    ox, oy = int(origin[0]), int(origin[1])
                    cv2.drawMarker(out, (ox, oy), (180, 180, 180),
                                   cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
                    cv2.line(out, (ox, oy), (tx, ty),
                             (150, 150, 150), 1, cv2.LINE_AA)
                    if v.get("grace"):
                        cv2.putText(out, f"{hkey} ...", (tx + 12, ty - 12),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, base, 1)
                        continue
                    cv2.circle(out, (tx, ty), 11, base, 2, cv2.LINE_AA)
                    cv2.putText(out,
                                f"{hkey} dx={v.get('dx', 0.0):+.0f} dy={v['dy']:+.0f}",
                                (tx + 12, ty - 12), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, base, 1, cv2.LINE_AA)
                    continue
                # 旧模式：EMA 基线短横线 + dy 标注
                cv2.line(out, (tx - 26, int(v["y"] - v["dy"])),
                         (tx + 26, int(v["y"] - v["dy"])),
                         (200, 200, 200), 1, cv2.LINE_AA)
                cv2.circle(out, (tx, ty), 11, base if v["armed"] else (120, 120, 120),
                           2, cv2.LINE_AA)
                cv2.putText(out, f"{hkey} dy={v['dy']:.0f}{'*' if v['armed'] else ''}",
                            (tx + 12, ty - 12), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, base, 1, cv2.LINE_AA)
        for hkey, tip in tips_to_draw.items():
            if tip.get("x") is None:
                continue
            base = hand_colors.get(hkey, (240, 240, 240))
            contact = self._hand_contacts.get(hkey)
            if contact and not self.cfg.legacy_tip_mode:
                pts = contact["points"]
                # 骨架连线
                for a, b in HAND_CONNECTIONS:
                    cv2.line(out,
                             (int(pts[a][0]), int(pts[a][1])),
                             (int(pts[b][0]), int(pts[b][1])),
                             base, 2, cv2.LINE_AA)
                # 关节点
                for i, (px, py) in enumerate(pts):
                    cv2.circle(out, (int(px), int(py)),
                               3 if i == contact["index"] else 2,
                               base, -1, cv2.LINE_AA)
                # 接触点：命中区内亮色、否则灰色；外圈白环
                tx, ty = int(tip["x"]), int(tip["y"])
                cv2.circle(out, (tx, ty), 8, base if tip.get("inside") else (140, 140, 140), -1)
                cv2.circle(out, (tx, ty), 8, (255, 255, 255), 1, cv2.LINE_AA)
                label = {"left": "L", "right": "R", "single": ""}.get(hkey, hkey[:1])
                cv2.putText(out, label, (tx + 10, ty - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, base, 2)
            elif self.cfg.stick_mode and self._hand_sticks.get(hkey):
                stick = self._hand_sticks[hkey]
                bx, by = int(stick["butt"][0]), int(stick["butt"][1])
                gx, gy = int(stick["grip"][0]), int(stick["grip"][1])
                tx, ty = int(stick["tip"][0]), int(stick["tip"][1])
                cv2.line(out, (bx, by), (tx, ty), (205, 185, 130), 6, cv2.LINE_AA)
                cv2.line(out, (bx, by), (tx, ty), (120, 95, 60), 2, cv2.LINE_AA)
                cv2.circle(out, (gx, gy), 11, base, -1)
                cv2.circle(out, (tx, ty), 7, base, -1)
            else:
                tx, ty = int(tip["x"]), int(tip["y"])
                color = base if tip.get("inside") else (120, 120, 120)
                cv2.circle(out, (tx, ty), 8, color, -1)
                label = {"left": "L", "right": "R", "single": ""}.get(hkey, hkey[:1])
                cv2.putText(out, label, (tx + 10, ty - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, base, 2)

        multi = state.get("multi_jump", 0)
        cv2.putText(out, f"state={state.get('state')}  taps={state.get('pending_taps')}"
                    + (f"  段数={multi}/{self.cfg.max_multi_jump}" if multi else ""),
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
        if self.cfg.pose_mode:
            # 姿态模式状态行：走位方向 / 下蹲 / 握拳
            pose = state.get("pose") or {}
            bits = []
            if pose.get("walk"):
                bits.append(f"走={pose['walk']}")
            if pose.get("crouch"):
                bits.append("蹲")
            if pose.get("jump_fired"):
                bits.append("跳(待回位)")
            if pose.get("fist"):
                bits.append("拳")
            if bits:
                cv2.putText(out, "  ".join(bits), (12, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 220, 120), 2)
            flash = self._last_hit_flash
            if flash and _now_ms() - flash["t_ms"] < 300:
                fx, fy = int(flash["x"]), int(flash["y"])
                age = (_now_ms() - flash["t_ms"]) / 300.0
                cv2.circle(out, (fx, fy), int(14 + 30 * age), (120, 230, 255),
                           2, cv2.LINE_AA)
                cv2.putText(out, flash["label"], (fx + 16, fy - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 230, 255), 2)
        cv2.putText(out, "q: quit   s: save frame", (12, out.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        with self._last_lock:
            self._last_frame = out.copy()
        return out

    def latest_frame(self) -> np.ndarray | None:
        with self._last_lock:
            return None if self._last_frame is None else self._last_frame.copy()

    def run(self, display: bool = False) -> None:
        if not self.cfg.stick_track_mode:
            self._init_detector()   # 鼓棒追踪模式不需要 MediaPipe 模型
        self._cap = cv2.VideoCapture(self.cfg.camera_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"无法打开摄像头 {self.cfg.camera_index}")
        self._running = True
        interval = 1.0 / max(1, self.cfg.target_fps)
        from pathlib import Path
        _capture_dir = Path(__file__).resolve().parent / "output"
        _capture_dir.mkdir(exist_ok=True)
        last_auto_cap = 0
        mode_name = ("鼓棒追踪模式（无 MediaPipe）" if self.cfg.stick_track_mode
                     else "连续姿态控制（走停/跳蹲/握拳）" if self.cfg.pose_mode
                     else "食指尖位移模式（无鼓面）" if self.cfg.fingertip_track_mode
                     else "骨架接触模式")
        print(f"[gesture] {mode_name} "
              f"模型={self._model_path} 摄像头={self.cfg.camera_index} "
              f"UDP={self.cfg.udp_host}:{self.cfg.udp_port} 自动截图目录={_capture_dir}")
        try:
            while self._running:
                loop_t = time.monotonic()
                ok, frame = self._cap.read()
                if not ok:
                    break
                # 采集端翻转后用于检测与显示，保证预览与操控方向一致
                disp_frame = cv2.flip(frame, 1) if self.cfg.mirror else frame
                state, actions = self.process_frame(frame)
                shown = self.draw_overlay(disp_frame, state)
                if display:
                    cv2.imshow("DrumBeat Gesture", shown)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("s"):
                        # 手动保存带骨架叠加的当前帧
                        path = str(_capture_dir / f"gesture_capture_{_now_ms()}.png")
                        try:
                            cv2.imwrite(path, shown)
                            print(f"[gesture] 已保存帧 {path}")
                        except Exception as exc:
                            print(f"[gesture] 保存帧失败 {exc}")
                    # 检测到手时每 6 秒自动截一帧，省去手动按键，便于事后定位
                    now_cap = _now_ms()
                    if state.get("state") != "NO_HAND" and now_cap - last_auto_cap >= 6000:
                        path = _capture_dir / f"gesture_auto_{now_cap}.png"
                        try:
                            cv2.imwrite(str(path), shown)
                            print(f"[gesture] 自动截图 {path}")
                            last_auto_cap = now_cap
                        except Exception as exc:
                            print(f"[gesture] 自动截图失败 {exc}")
                for action in actions:
                    self.sink.send(action)
                    print("[gesture] ACTION", action["action"],
                          "conf", action["confidence"], "params", action["params"])
                now = _now_ms()
                if now - self._last_state_emit >= 1000 // max(1, self.cfg.state_hz):
                    self.sink.send(state)
                    self._last_state_emit = now
                remain = interval - (time.monotonic() - loop_t)
                if remain > 0:
                    time.sleep(remain)
        finally:
            self.stop()

    def stop(self) -> None:
        self._running = False
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        cv2.destroyAllWindows()
        self.sink.close()


def build_sinks(cfg: GestureConfig, jsonl: str | None, udp: bool) -> list:
    sinks: list = []
    if jsonl:
        sinks.append(JsonlSink(jsonl))
    if udp:
        sinks.append(UdpSink(cfg.udp_host, cfg.udp_port))
    return sinks


def main() -> int:
    ap = argparse.ArgumentParser(description="摄像头手势击鼓控制器")
    ap.add_argument("--camera", type=int, default=0, help="摄像头序号")
    ap.add_argument("--display", action="store_true", help="显示 AR 叠加预览窗")
    ap.add_argument("--jsonl", default=None, help="把事件追加写入 JSONL 文件")
    ap.add_argument("--udp", action="store_true", help="启用 UDP JSON 输出")
    ap.add_argument("--udp-host", default="127.0.0.1")
    ap.add_argument("--udp-port", type=int, default=9977)
    ap.add_argument("--config", default=None, help="JSON 配置文件，覆盖默认阈值")
    ap.add_argument("--model", default=None, help="hand_landmarker.task 路径")
    ap.add_argument("--confidence", type=float, default=None, help="手部检测置信度阈值（默认 0.3）")
    ap.add_argument("--tracking-confidence", type=float, default=None,
                    help="VIDEO 模式跟踪置信度阈值（默认 0.2）")
    ap.add_argument("--no-mirror", action="store_true", help="不翻转画面（默认采集端翻转修正镜像）")
    ap.add_argument("--single-hand", action="store_true", help="退回单手模式（默认双手）")
    ap.add_argument("--stick-track", action="store_true",
                    help="真实鼓棒追踪：无标记线段检测双棒 + 位移量敲击判定（跳过 MediaPipe）")
    ap.add_argument("--fingertip-track", action="store_true",
                    help="食指尖位移判定：MediaPipe 取食指尖，EMA 基线偏移超阈即敲（骨架可视化保留）")
    ap.add_argument("--tap-mode", action="store_true",
                    help="回退旧戳击映射（食指位移=敲击 + R-L-R/RR/LL/RL 序列）；默认为连续姿态控制")
    ap.add_argument("--walk-offset", type=float, default=None,
                    help=f"姿态控制：走位 x 偏移阈值 px（默认 {GestureConfig.walk_offset_px}）")
    ap.add_argument("--jump-up", type=float, default=None,
                    help=f"姿态控制：双手上扬跳阈值 px（默认 {GestureConfig.jump_up_px}）")
    ap.add_argument("--crouch-down", type=float, default=None,
                    help=f"姿态控制：双手下压蹲阈值 px（默认 {GestureConfig.crouch_down_px}）")
    ap.add_argument("--disp-threshold", type=float, default=None,
                    help=f"棒尖向下偏移触发阈值 px（默认 {GestureConfig.disp_threshold_px}）")
    ap.add_argument("--baseline-tau", type=float, default=None,
                    help=f"EMA 基线时间常数秒（默认 {GestureConfig.baseline_tau_s}）")
    ap.add_argument("--disp-rearm", type=float, default=None,
                    help=f"回弹到基线附近多少 px 重新武装（默认 {GestureConfig.disp_rearm_px}）")
    ap.add_argument("--contact-rearm", type=float, default=None,
                    help=f"骨架接触点回弹重置像素（默认 {GestureConfig.contact_rearm_px}）")
    ap.add_argument("--hit-line-ratio", type=float, default=None,
                    help=f"命中线相对鼓面中心的位置（ry 比例，负=上移；默认 {GestureConfig.hit_line_ratio}≈鼓面上沿，0=中心线）")
    ap.add_argument("--legacy-tip", action="store_true",
                    help="退回最早的指尖速度/行程/回弹判定（不画立体鼓）")
    ap.add_argument("--drum-y", type=float, default=None,
                    help="鼓面中心 y 占画面高度比例（默认 0.90，贴合手自然落点）")
    ap.add_argument("--drum-depth", type=float, default=None,
                    help=f"立体鼓身厚度像素（默认 {GestureConfig.drum_depth_px}）")
    args = ap.parse_args()

    cfg = GestureConfig.from_json(args.config) if args.config else GestureConfig()
    cfg.camera_index = args.camera
    cfg.udp_host, cfg.udp_port = args.udp_host, args.udp_port
    if args.confidence is not None:
        cfg.min_confidence = args.confidence
    if args.tracking_confidence is not None:
        cfg.min_tracking_confidence = args.tracking_confidence
    if args.no_mirror:
        cfg.mirror = False
    if args.single_hand:
        cfg.two_hands = False
    if args.stick_track:
        cfg.stick_track_mode = True
    if args.fingertip_track:
        cfg.fingertip_track_mode = True
    if args.tap_mode:
        cfg.pose_mode = False
    if args.walk_offset is not None:
        cfg.walk_offset_px = args.walk_offset
    if args.jump_up is not None:
        cfg.jump_up_px = args.jump_up
    if args.crouch_down is not None:
        cfg.crouch_down_px = args.crouch_down
    if args.disp_threshold is not None:
        cfg.disp_threshold_px = args.disp_threshold
    if args.baseline_tau is not None:
        cfg.baseline_tau_s = args.baseline_tau
    if args.disp_rearm is not None:
        cfg.disp_rearm_px = args.disp_rearm
    if args.contact_rearm is not None:
        cfg.contact_rearm_px = args.contact_rearm
    if args.hit_line_ratio is not None:
        cfg.hit_line_ratio = args.hit_line_ratio
    if args.legacy_tip:
        cfg.legacy_tip_mode = True
    if args.drum_y is not None:
        cfg.ellipse_cy_ratio = args.drum_y
    if args.drum_depth is not None:
        cfg.drum_depth_px = args.drum_depth

    controller = GestureController(
        cfg=cfg,
        sinks=build_sinks(cfg, args.jsonl, args.udp),
        model_path=args.model,
    )
    try:
        controller.run(display=args.display)
    except KeyboardInterrupt:
        controller.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
