"""Model 层：后端数据源。

只暴露契约与适配器；具体后端实现按需 import（避免拉起 cv2 / mediapipe）。
"""
from __future__ import annotations

from .hand_source import HandData, HandFrame, HandSource, frame_from_sample

__all__ = ["HandData", "HandFrame", "HandSource", "frame_from_sample"]
