"""识别器公共部分：协议 + 手型状态机。

**三类识别器**（对应设计文档的动作分类）：

| 识别器 | 类别 | 动作 |
| --- | --- | --- |
| `StaticGestureRecognizer` | 静态单/双手势 | 握拳走位、比耶攻击、双拳满堂彩 |
| `ClapRecognizer` | 动态双手势 | 拍手 → 跳跃 |
| `SwipeRecognizer` | 动态单手势 | 张开手横甩 → 左右突进 |
| `PalmDownRecognizer` | 静态（**已弃用**） | 手面朝下 → 下蹲 |

识别器只回答「我看到了什么」，产出 `Detection`；**是否生效、什么时候重复触发、
被谁屏蔽，全部由 `ActionArbitrator` 决定**。这条边界让「加一个手势」变成
「加一个识别器」，不用碰仲裁器和 View。
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..actions import Detection


@runtime_checkable
class Recognizer(Protocol):
    name: str

    def update(self, frame) -> list:
        """吃一帧观测，吐候选 `Detection`（不保证最终生效）。"""

    def reset(self) -> None:
        """清空内部时序状态（重开一局 / 换后端时调用）。"""

    def debug(self) -> dict:
        """给 Debug HUD 与离线验证用的内部状态快照。"""


class ShapeState:
    """单只手的手型状态机：严格进入 + 宽松退出 + 进入/退出保持时间。

    握拳、比耶、手面朝下共用——判据不同，但「防抖 + 滞回」的时序逻辑完全一样。
    这就是设计文档里「置信度过滤：连续 N 帧才生效」的落地形态：
    进入要连续满足 `enter_s`，退出要连续不满足 `exit_s`。
    """

    __slots__ = ("on", "raw_since", "loose_since", "since", "last_seen")

    def __init__(self) -> None:
        self.on = False
        self.raw_since: float | None = None    # 严格判据开始连续成立
        self.loose_since: float | None = None  # 宽松判据开始连续不成立
        self.since = 0.0                       # 本次确认时刻
        self.last_seen = -99.0

    def reset(self) -> None:
        self.__init__()


def step_shape(st: ShapeState, present: bool, raw: bool, loose: bool, t: float,
               enter_s: float, exit_s: float, lost_s: float) -> None:
    """推进一只手的手型状态机。`present`=这一帧有没有检测到这只手。"""
    if present:
        st.last_seen = t
        if not st.on:
            if raw:
                if st.raw_since is None:
                    st.raw_since = t
                if t - st.raw_since >= enter_s:
                    st.on = True
                    st.since = st.raw_since      # 事件时间戳回溯到真正成立那一刻
                    st.loose_since = None
            else:
                st.raw_since = None
        else:
            if loose:
                st.loose_since = None
            else:
                if st.loose_since is None:
                    st.loose_since = t
                if t - st.loose_since >= exit_s:
                    st.on = False
                    st.raw_since = None
                    st.loose_since = None
    else:
        # 手不在画面：超过容忍窗口就退出（否则手一离开角色就一直走/一直砍）
        if t - st.last_seen > lost_s:
            st.reset()
        else:
            st.raw_since = None
            st.loose_since = None


__all__ = ["Recognizer", "ShapeState", "step_shape", "Detection"]
