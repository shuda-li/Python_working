"""状态条表现特效：缓动追随、下降残影、受击白闪、抖动与粒子。

纯表现，不改数值（对应 T-B03 的显示部分）。"""
from __future__ import annotations

import math
from .theme import BAR_EASE_S, BAR_FINISHER_S, BAR_FLASH_S, BAR_GHOST_S, BAR_HEAL_S, BAR_PARTICLE_GAIN, BAR_PARTICLE_S, BAR_SHAKE_S, GREEN, WHITE


class BarFx:
    """单条资源条的纯表现状态：记录目标值、缓动显示值与各类变化特效计时。

    只依赖外部传入的归一化目标值与帧时间，不读取玩法对象、不使用随机数，
    因此同一输入序列在冒烟测试与实机中表现一致。
    """

    def __init__(self, kind: str, scale: float = 100.0) -> None:
        self.kind = kind                  # "hp" 或 "energy"
        self.scale = float(scale)         # 满值对应的点数，用于增量阈值判断
        self.reset()

    def reset(self) -> None:
        self.prev: float | None = None
        self.shown = 0.0
        self.ghost_from = 0.0
        self.ghost_t = 0.0
        self.ghost_duration = BAR_GHOST_S
        self.flash_t = 0.0
        self.flash_duration = BAR_FLASH_S
        self.flash_color = WHITE
        self.sweep = False
        self.shake_t = 0.0
        self.particle_t = 0.0
        self.decay = False
        self.clock = 0.0

    def update(self, target: float, dt: float = 0.0) -> None:
        """推进一步；dt 为渲染帧间隔（秒），测试可传 0 得到静态画面。"""
        target = max(0.0, min(1.0, float(target)))
        dt = max(0.0, min(0.25, float(dt)))
        self.clock += dt
        for name in ("ghost_t", "flash_t", "shake_t", "particle_t"):
            setattr(self, name, max(0.0, getattr(self, name) - dt))

        if self.prev is None:
            self.prev = target
            self.shown = target
            return

        delta = target - self.prev
        if self.kind == "hp":
            if delta < -1e-4:
                # 掉血：白闪 + 残影 + 轻震
                self.ghost_from = self.prev
                self.ghost_t = self.ghost_duration = BAR_GHOST_S
                self.flash_t = self.flash_duration = BAR_FLASH_S
                self.flash_color = WHITE
                self.sweep = False
                self.shake_t = BAR_SHAKE_S
            elif delta > 1e-4:
                # 回血（当前版本无来源，预留）：绿色扫光
                self.flash_t = self.flash_duration = BAR_HEAL_S
                self.flash_color = GREEN
                self.sweep = True
        else:
            points = delta * self.scale
            if self.prev >= 1.0 - 1e-6 and target <= 1e-6:
                # 满堂彩消耗：白色横扫 + 长残影，与自然衰减明确区分
                self.ghost_from = self.prev
                self.ghost_t = self.ghost_duration = BAR_FINISHER_S
                self.flash_t = self.flash_duration = BAR_FINISHER_S
                self.flash_color = WHITE
                self.sweep = True
                self.decay = False
            elif points < -1e-3:
                # 脱战衰减：平滑后退、琥珀边缘、无粒子
                self.decay = True
            elif points >= BAR_PARTICLE_GAIN:
                self.particle_t = BAR_PARTICLE_S
                self.decay = False
            elif points > 1e-3:
                self.decay = False

        self.prev = target
        if dt > 0.0:
            k = 1.0 - math.exp(-dt / BAR_EASE_S)
            self.shown += (target - self.shown) * k
