"""三类识别器（+ 上举跳跃 + 一个已弃用的手面朝下）。"""
from __future__ import annotations

from .base import Recognizer, ShapeState, step_shape
from .clap import ClapRecognizer
from .lift import BothHandsLiftRecognizer
from .palm_down import PalmDownRecognizer
from .static_gesture import StaticGestureRecognizer
from .swipe import SwipeRecognizer


def default_recognizers(params: dict) -> list:
    """标准识别器组合。顺序不影响结果——仲裁器按优先级决定谁生效。

    `ClapRecognizer` 仍在组合里，但默认关闭（`enable_clap=false`）：
    它照样算掌心距/合拢速度给 Debug HUD 看，只是不产出跳跃候选——
    跳跃的判据已经换成 `BothHandsLiftRecognizer`（双手同时上举）。
    """
    return [
        StaticGestureRecognizer(params),
        BothHandsLiftRecognizer(params),
        ClapRecognizer(params),
        SwipeRecognizer(params),
        PalmDownRecognizer(params),
    ]


__all__ = [
    "BothHandsLiftRecognizer",
    "ClapRecognizer",
    "PalmDownRecognizer",
    "Recognizer",
    "ShapeState",
    "StaticGestureRecognizer",
    "SwipeRecognizer",
    "default_recognizers",
    "step_shape",
]
