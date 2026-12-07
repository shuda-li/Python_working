"""姿态样本 → 动作语义（**兼容门面**：真正的实现在 `presenter/`）。

2026-12-07 起，动作规则已经迁到 Presenter 层：

    HandFrame ─▶ ActionPipeline（三类识别器 + 仲裁器）─▶ ActionFrame

这个文件保留下来只做两件事：
1. 旧数据结构（`HandPose` / `PoseSample` / `GestureEvent`）与旧调用点
   （`service.py`、`preview.py`、`tools/*`）继续可用；
2. `PoseMapper` 变成一层薄适配：旧样本 → `HandFrame` → 流水线 → 旧事件。

**为什么留门面而不是一次性改完**：采集日志回放、合成自测、预览窗、JSONL 记录
都建立在旧结构上。门面让重构可以分步做，并且能用「重构前后离线验证数字完全一致」
来证明没有改坏行为——这正是报告里「系统开发」章节需要的证据。

⚠ 新代码请直接用 `presenter.ActionPipeline`，不要再往这里加规则。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..model.hand_source import frame_from_sample
from ..presenter.actions import Action
from ..presenter.pipeline import ActionPipeline


@dataclass
class HandPose:
    """单只手的姿态样本。坐标是**镜像后**的摄像头像素坐标。"""

    side: str                 # "left" / "right"，按玩家解剖学左右
    x: float
    y: float
    fist: bool = False        # 单帧原始判据（未去抖、未滞回）
    fist_ratio: float = 2.0   # 四指比值均值（越小越蜷），调试/提示用
    confidence: float = 1.0
    ratios: list[float] = field(default_factory=list)   # 四指比值（3D 优先）
    has_3d: bool = False
    angles: list[float] = field(default_factory=list)   # 四指弯曲角（度）
    normal_y: float | None = None                        # 掌心法向量 y（未校正符号）
    # 手面朝下判据用的 (ny, |nz|)，ny 已按手侧校正；world 缺失时为 None
    palm_down: tuple[float, float] | None = None
    # 以下为新流水线用的原始观测（旧调用点可以不填）
    lm: list = field(default_factory=list)               # 21 点归一化 (x, y, z)
    world: list | None = None                            # 21 点 world（米制）
    label: str = ""                                      # 模型后端给的手型标签
    label_score: float = 0.0


@dataclass
class PoseSample:
    """一帧姿态。`hands` 里没有的 key = 这一帧没检测到那只手。"""

    t: float
    hands: dict[str, HandPose] = field(default_factory=dict)
    frame_w: int = 640
    frame_h: int = 480


@dataclass
class GestureEvent:
    """一次边沿触发（攻击 / 满堂彩 / 跳跃 / 突进）。"""

    action: str
    t: float
    reason: str = ""


# `held` 对外暴露的键：与 `inputs.ACTIONS` 对齐，游戏侧已经在消费这些名字。
# 突进（dash_left / dash_right）暂不进 held——Stage 4 接入时再决定是映射成
# 方向还是单独的动作，避免现在就给游戏塞一个它不认识的键。
_HELD_KEYS = {
    "left": Action.LEFT,
    "right": Action.RIGHT,
    "up": Action.UP,
    "down": Action.DOWN,
    "jump": Action.JUMP,
    "attack": Action.ATTACK,
}


class PoseMapper:
    """旧接口的门面：样本进、事件出，持续状态写在 `held` / `debug`。"""

    def __init__(self, params: dict) -> None:
        self.p = dict(params)
        self.pipeline = ActionPipeline(self.p)
        self.held: dict[str, bool] = {k: False for k in _HELD_KEYS}
        self.last_t: float | None = None
        self.debug: dict = {}

    # ------------------------------------------------------------------ 外部控制
    def recenter(self) -> None:
        """旧版用来重定静息原点；手型判据没有原点，这里只清状态。"""
        self.reset()

    def reset(self) -> None:
        self.pipeline.reset()
        self.held = {k: False for k in _HELD_KEYS}
        self.last_t = None
        self.debug = {}

    # ------------------------------------------------------------------ 主入口
    def feed(self, sample: PoseSample) -> list[GestureEvent]:
        """喂一帧姿态，返回本帧新触发的边沿事件；持续状态写在 `self.held`。"""
        self.last_t = float(sample.t)
        out = self.pipeline.feed(frame_from_sample(sample))
        self.held = {k: bool(out.held.get(a, False)) for k, a in _HELD_KEYS.items()}
        self.debug = self.pipeline.debug
        return [GestureEvent(e.action.value, e.t, e.reason) for e in out.events]
