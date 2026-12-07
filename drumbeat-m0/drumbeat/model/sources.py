"""后端工厂：按名字造 `HandSource`。

换后端只改一个字符串（`gesture_params.json` 的 `hand_source`，或运行时按 F7），
Presenter 与 View 都不动——这是「后端替换」在代码里的落点。

| 名字 | 实现 | 手型来源 |
| --- | --- | --- |
| `mp_geometric` | `GeometricSource` | Presenter 用 3D 比值算（采集数据定阈值） |
| `mp_gesture` | `GestureRecognizerSource` | 预训练模型给标签 |
| `keyboard` | 游戏原有的 `InputManager` | 键盘 / 手柄（不走摄像头） |
"""
from __future__ import annotations

from .hand_source import HandSource

KINDS = ("mp_geometric", "mp_gesture")


def make_source(kind: str, params: dict) -> HandSource:
    if kind == "mp_geometric":
        from .mp_geometric import GeometricSource

        return GeometricSource(params)
    if kind == "mp_gesture":
        from .mp_gesture import GestureRecognizerSource

        return GestureRecognizerSource(params)
    raise ValueError(f"未知的手势后端：{kind}（可选 {KINDS}）")


def next_kind(kind: str) -> str:
    """F7 轮换用。"""
    if kind not in KINDS:
        return KINDS[0]
    return KINDS[(KINDS.index(kind) + 1) % len(KINDS)]
