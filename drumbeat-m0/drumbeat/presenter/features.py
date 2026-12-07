"""特征补齐：把后端给的原始观测补成识别器要用的派生量。

**为什么需要它**：判据只写在 Presenter 一处。后端（MediaPipe 几何 / 分类器）
只负责给关键点和标签；派生量谁算都行，但算法必须只有一份实现
（`gesture.shapes`），否则采集器、分析器、运行时三边会漂移——这一轮已经踩过一次。

已经带派生量的输入（采集日志回放、合成自测）会被原样放行，不重算，
所以重构前后逐帧结果一致。
"""
from __future__ import annotations

from ..gesture import shapes
from ..model.hand_source import PALM_IDX


def ensure(hand, frame, params: dict):
    """就地补齐 `hand` 的派生量，返回它本身。已有值的字段不动。"""
    lm = hand.lm
    world = hand.world

    if not hand.ratios:
        use_3d = bool(params.get("fist_use_3d", True))
        ratios = shapes.ratios_3d(world) if (use_3d and world) else None
        if ratios is None and lm:
            ratios = shapes.ratios_2d(lm, frame.frame_w, frame.frame_h)
        if ratios:
            hand.ratios = list(ratios)
            hand.has_3d = bool(use_3d and world)

    if not hand.angles and world:
        hand.angles = list(shapes.curl_angles_3d(world) or [])

    if hand.palm_down is None and world:
        hand.palm_down = shapes.palm_down_features(
            world, hand.side, bool(params.get("palmdown_flip_left", True)))

    if not hand.x and not hand.y and lm:
        n = len(PALM_IDX)
        hand.x = sum(lm[k][0] for k in PALM_IDX) / n * frame.frame_w
        hand.y = sum(lm[k][1] for k in PALM_IDX) / n * frame.frame_h
    return hand


def ensure_frame(frame, params: dict):
    for hand in frame.hands.values():
        ensure(hand, frame, params)
    return frame


def palm_center_norm(hand) -> tuple:
    """掌心归一化坐标 (x, y)，给拍手距离 / 横甩速度用（与分辨率无关）。"""
    lm = hand.lm
    if lm and len(lm) >= 21:
        n = len(PALM_IDX)
        return (sum(lm[k][0] for k in PALM_IDX) / n,
                sum(lm[k][1] for k in PALM_IDX) / n)
    w = 640
    h = 480
    return (hand.x / w, hand.y / h)


def is_open_palm(hand, open_ratio: float) -> bool:
    """四指都伸直（张开手）。横甩要求张开手，避免握拳走位时被判成突进。"""
    r = hand.ratios
    return bool(r) and len(r) >= 4 and all(v >= open_ratio for v in r[:4])
