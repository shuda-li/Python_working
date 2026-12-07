"""动作语义（Presenter 层的通用语汇）。

View 只认这里的 `Action`；识别器只产出 `Detection`；仲裁器把 `Detection`
变成 `ActionFrame`（边沿事件 + 持续状态 + 被拒清单）。三层之间不传裸字符串。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Action(str, Enum):
    """动作枚举。值与 `inputs.ACTIONS` 对齐，注入游戏时不用再翻译一遍。"""

    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"
    JUMP = "jump"
    ATTACK = "attack"
    FINISHER = "finisher"
    DASH_LEFT = "dash_left"
    DASH_RIGHT = "dash_right"

    def __str__(self) -> str:          # 日志/HUD 里直接打印时不要带 "Action."
        return self.value


# 优先级：数值大者先。**动态动作 > 组合动作 > 静态动作**，与设计文档一致。
# 动态内部再细分：跳跃（双手）> 突进（单手）——拍手时两只手必然快速内收，
# 如果突进优先，一次拍手会顺带甩出两次突进。
PRIORITY: dict = {
    Action.JUMP: 90,
    Action.DASH_LEFT: 85,
    Action.DASH_RIGHT: 85,
    Action.FINISHER: 70,
    Action.ATTACK: 60,
    Action.DOWN: 50,
    Action.LEFT: 40,
    Action.RIGHT: 40,
    Action.UP: 40,
}

EDGE = "edge"     # 边沿触发：这一帧刚成立（跳跃 / 突进这类一次性动作）
HOLD = "hold"     # 持续状态：这一帧仍然成立（走位 / 按住连击 / 按住重复）


@dataclass
class Detection:
    """识别器的原始输出——「我看到什么」，不保证最终生效。"""

    action: Action
    kind: str                 # EDGE / HOLD
    t: float
    reason: str = ""
    side: str = ""            # 触发手侧（可为空）


@dataclass
class ActionEvent:
    """仲裁后真正下发的一次触发。"""

    action: Action
    t: float
    reason: str = ""


@dataclass
class ActionFrame:
    """仲裁结果。`rejected` 是给 Debug HUD 看的——被拒动作与原因。"""

    t: float
    events: list = field(default_factory=list)      # list[ActionEvent]
    held: dict = field(default_factory=dict)        # dict[Action, bool]
    rejected: list = field(default_factory=list)    # list[(str, str)] 动作值 + 原因
    detections: list = field(default_factory=list)  # list[Detection] 原始候选（调试用）
