"""手势输入层：摄像头姿态 → 游戏动作语义。

分层（2026-12-07 起，动作规则已迁到 `drumbeat.presenter`）：

* `params`  —— 参数表（`data/gesture_params.json` 覆盖默认值）
* `shapes`  —— 关键点 → 判据派生量（纯函数；采集器/分析器/Presenter 共用**唯一一份**）
* `mapping` —— **兼容门面**：旧 `PoseSample` → `HandFrame` → `ActionPipeline` → 旧事件
* `tracker` —— 摄像头线程 + MediaPipe 手部关键点，只生产「姿态样本」
* `service` —— 把样本喂给流水线，再把动作注入游戏的 `InputFrame`
* `preview` —— 独立预览窗（标定用，画在 cv2 窗口里，不占游戏 HUD）

关键契约：手势注入只产生 `held` 与 `Press`，`Press` 的时间戳仍然是**音频时钟**
（由游戏线程把 perf_counter 换算回去），因此「按键帧锚点」判定链路完全不变。

**为什么导出是惰性的**：`presenter.features` / `presenter.recognizers` 需要 `shapes`，
而 `mapping` 又需要 `presenter`。如果这里 eagerly import `mapping`，两条链会互相卡在
半初始化状态（`ImportError: cannot import name 'ActionPipeline'`）。
PEP 562 的模块级 `__getattr__` 让包初始化变成零成本，循环自然消失。
"""
from __future__ import annotations

import importlib

_LAZY = {
    "GestureEvent": ".mapping",
    "HandPose": ".mapping",
    "PoseMapper": ".mapping",
    "PoseSample": ".mapping",
    "PoseService": ".service",
    "load_params": ".params",
}

__all__ = [
    "GestureEvent",
    "HandPose",
    "PoseMapper",
    "PoseSample",
    "PoseService",
    "load_params",
]


def __getattr__(name: str):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(mod, __name__), name)


def __dir__() -> list:
    return sorted(__all__)
