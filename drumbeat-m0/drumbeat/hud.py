"""兼容入口：渲染层已按职责拆到 `drumbeat.view`。

历史导入路径（`from .hud import Renderer, Camera, BarFx, GOLD, load_font`）
保持可用，新代码请直接从 `drumbeat.view` 导入。
"""
from __future__ import annotations

from .view.bar_fx import BarFx
from .view.camera import Camera
from .view.renderer import Renderer
from .view.theme import (BAR_EASE_S, BAR_EN_FULL, BAR_EN_HIGH, BAR_EN_LOW, BAR_EN_MID,
                         BAR_FINISHER_S, BAR_FLASH_S, BAR_FULL_SWEEP_S, BAR_GHOST_S,
                         BAR_HEAL_S, BAR_HP_DARK, BAR_HP_EMPTY, BAR_HP_HIGH, BAR_HP_LOW,
                         BAR_HP_MID, BAR_PARTICLE_GAIN, BAR_PARTICLE_S, BAR_SHAKE_PX,
                         BAR_SHAKE_S, BLUE, DARK, DIM, GOLD, GREEN, GREY,
                         GROUND_SCREEN_Y, HUD_STATUS_BAND_H, HUD_STATUS_Y, HUD_TOP_BAND_H,
                         INK, ORANGE, PLAY_SAFE_RECT, RED, WHITE, load_font)
from .view.parallax import FOG_COLOR, PARALLAX_LAYERS, RUN_FRAME_COUNT

__all__ = [
    "BarFx", "Camera", "Renderer", "load_font",
    "RED", "DARK", "INK", "WHITE", "GOLD", "GREY", "DIM", "ORANGE", "BLUE", "GREEN",
    "GROUND_SCREEN_Y", "PLAY_SAFE_RECT", "HUD_TOP_BAND_H", "HUD_STATUS_BAND_H",
    "HUD_STATUS_Y", "FOG_COLOR", "PARALLAX_LAYERS", "RUN_FRAME_COUNT",
]
