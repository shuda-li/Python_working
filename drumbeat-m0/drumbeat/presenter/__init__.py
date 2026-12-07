"""Presenter 层：动作规则、仲裁、游戏流程。

* `actions`     —— 动作枚举、候选 `Detection`、结果 `ActionFrame`
* `features`    —— 关键点 → 判据要用的派生量（唯一一份实现）
* `recognizers` —— 三类识别器（静态 / 动态双手 / 动态单手）
* `arbitrator`  —— 优先级、冷却、按住重复、屏蔽规则、被拒原因
* `pipeline`    —— `HandFrame` → `ActionFrame` 的入口

View 只消费 `ActionFrame`；Model 只生产 `HandFrame`。两层互不认识。
"""
from __future__ import annotations

from .actions import (EDGE, HOLD, PRIORITY, Action, ActionEvent, ActionFrame,
                      Detection)
from .arbitrator import ActionArbitrator
from .pipeline import ActionPipeline

__all__ = [
    "Action",
    "ActionArbitrator",
    "ActionEvent",
    "ActionFrame",
    "ActionPipeline",
    "Detection",
    "EDGE",
    "HOLD",
    "PRIORITY",
]
