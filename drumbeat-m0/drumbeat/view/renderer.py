"""渲染器装配：按职责组合各绘制器。

绘制逻辑按「特效 / 世界 / 角色 / Boss / 界面」拆成五个 Painter，
Renderer 只负责持有资源与状态（素材、状态条特效、尘土粒子）。"""
from __future__ import annotations

from ..assets import Assets
from ..boss_art import alpha_mask
from .bar_fx import BarFx
from .camera import Camera
from .theme import load_font
import pygame
from .painters.actors import ActorPainter
from .painters.boss import BossPainter
from .painters.effects import EffectsPainter
from .painters.hud import HudPainter
from .painters.world import WorldPainter


class Renderer(EffectsPainter, WorldPainter, ActorPainter, BossPainter, HudPainter):
    def __init__(self) -> None:
        self.font_s = load_font(16)
        self.font_m = load_font(20)
        self.font_l = load_font(30)
        self.font_xl = load_font(46)
        self.cam = Camera()
        self.assets = Assets()
        self._sky: pygame.Surface | None = None
        self._sky_key: float | None = None
        # 天空渐变按 zoom 档缓存多份：逐行画 560 条约 7ms，
        # 变焦来回跨档时若只留一份会反复重画，形成单帧尖峰。
        self._sky_cache: dict[float, pygame.Surface] = {}
        self._layers: dict[str, tuple | None] = {}
        # 素材裁剪框只算一次：get_bounding_rect 对 1360x760 RGBA 约 3ms，
        # 变焦跨档若重算会在同一帧叠加多层造成可见卡顿。
        self._layer_crops: dict[str, tuple | None] = {}
        self._anim_dist = 0.0
        self._last_px = 0.0
        self._idle_t = 0.0             # 待机动画计时（4 帧循环）
        self._atk_rate = 1.0           # 本刀的攻击动画播放速率（表现抖动，判定无关）
        self._hp_fx = BarFx("hp")
        self._energy_fx = BarFx("energy")
        self._dust: list[dict] = []        # 坠地冲击尘土 / 火星
        self._halo_surf: pygame.Surface | None = None   # 登场光晕画布
        self._spot_surf: pygame.Surface | None = None   # 登场聚光压暗画布
        self._pit_ramp: pygame.Surface | None = None    # 坑洞压暗的 1px alpha 斜坡
        self._pit_shades: dict[tuple[int, int], pygame.Surface] = {}
        # 机关的开合插值：鼓门开合、开关按下都要有个 0.1s 的过程，
        # 否则「门突然消失」会被玩家读成判定错误。按 id 存一份平滑值。
        self._geo_anim: dict[str, float] = {}
        # 预热素材轮廓：首领坠地时要实时算贴地深度，提前读好避免关键时刻卡顿
        try:
            alpha_mask()
        except Exception:                   # pragma: no cover - 缺素材时静默降级
            pass

