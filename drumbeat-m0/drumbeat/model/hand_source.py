"""后端契约层（Model）。

**这一层只吐「观测数据」，不认识任何动作语义。**
它不知道什么是「走」「攻击」「满堂彩」——那是 Presenter 的事。
一个后端 = 一个 `HandSource` 实现，换后端不需要改 Presenter 和 View：

| 实现 | 说明 | 状态 |
| --- | --- | --- |
| `mp_geometric` | HandLandmarker + 3D world 几何量 | 现役（已用采集数据定阈值） |
| `mp_gesture` | Gesture Recognizer 预训练模型，给手型标签 | Stage 3 接入 |

**为什么 `HandData` 允许带派生量（`ratios` / `angles` / `palm_down`）**：
派生量只是「关键点的函数」，后端顺手算好并不越界——它仍然不含任何动作判断。
允许预计算是为了兼容两条既有链路（采集日志回放、合成自测用例只存派生量），
缺失时由 `presenter.features.ensure()` 统一补齐，**只有一份算法实现**，不会两边漂移。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

PALM_IDX = (0, 5, 9, 13, 17)


@dataclass
class HandData:
    """单只手的观测。`side` 是**玩家解剖学左右**（已按镜像补偿过）。"""

    side: str                                   # "left" / "right"
    # --- 原始观测 ---
    lm: list = field(default_factory=list)      # 21 点归一化 (x, y, z)
    world: list | None = None                   # 21 点 world 坐标（米制），缺失为 None
    score: float = 1.0                          # 检测置信度
    label: str = ""                             # 模型后端给的手型标签，如 "Closed_Fist"
    label_score: float = 0.0                    # 标签置信度
    raw_fist: bool = False                      # 后端若已给单帧握拳标志（原样透传，兜底用）
    # --- 可选派生量（后端可预计算，缺失由 Presenter 补齐）---
    ratios: list = field(default_factory=list)  # 四指比值（3D 优先）
    has_3d: bool = False
    angles: list = field(default_factory=list)  # 四指弯曲角（度）
    palm_down: tuple | None = None              # (ny, |nz|)，ny 已按手侧校正
    x: float = 0.0                              # 掌心像素 x
    y: float = 0.0                              # 掌心像素 y


@dataclass
class HandFrame:
    """一帧观测。`hands` 里没有的 key = 这一帧没检测到那只手。"""

    t: float
    hands: dict = field(default_factory=dict)   # dict[str, HandData]
    frame_w: int = 640
    frame_h: int = 480


@runtime_checkable
class HandSource(Protocol):
    """后端协议。三个方法，Presenter 只认这三个。"""

    def start(self) -> bool:
        """打开设备/加载模型。失败返回 False，并把原因写进 `error`。"""

    def stop(self) -> None:
        """释放设备。允许重复调用。"""

    def poll(self) -> HandFrame | None:
        """取一帧观测；暂时没有新数据时返回 None（不要阻塞）。"""


def frame_from_sample(sample) -> HandFrame:
    """旧 `PoseSample`（`gesture.mapping`）→ `HandFrame`。

    采集日志回放与合成自测还在用旧结构，这里做**单向适配**：
    旧结构里的派生量原样搬过来，`presenter.features.ensure()` 见到就不会重算，
    因此重构前后判据结果逐帧一致（回归验证就是靠这一点）。
    """
    hands: dict = {}
    for side, hp in getattr(sample, "hands", {}).items():
        hands[side] = HandData(
            side=side,
            lm=list(getattr(hp, "lm", []) or []),
            world=getattr(hp, "world", None),
            score=float(getattr(hp, "confidence", 1.0) or 1.0),
            label=str(getattr(hp, "label", "") or ""),
            label_score=float(getattr(hp, "label_score", 0.0) or 0.0),
            raw_fist=bool(getattr(hp, "fist", False)),
            ratios=list(getattr(hp, "ratios", []) or []),
            has_3d=bool(getattr(hp, "has_3d", False)),
            angles=list(getattr(hp, "angles", []) or []),
            palm_down=getattr(hp, "palm_down", None),
            x=float(getattr(hp, "x", 0.0) or 0.0),
            y=float(getattr(hp, "y", 0.0) or 0.0),
        )
    return HandFrame(t=float(sample.t), hands=hands,
                     frame_w=int(getattr(sample, "frame_w", 640) or 640),
                     frame_h=int(getattr(sample, "frame_h", 480) or 480))
