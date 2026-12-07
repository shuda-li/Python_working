"""特效绘制：落地尘土、打击火花与状态条特效重置。"""
from __future__ import annotations

import math
import pygame
from ...config import SCREEN_H, SCREEN_W


class EffectsPainter:
    def reset_bar_fx(self) -> None:
        """重开一局时清空特效状态，避免上一局的残影/抖动跨局残留。"""
        self._hp_fx.reset()
        self._energy_fx.reset()
        self._dust.clear()
        self._geo_anim.clear()
        self._atk_rate = 1.0

    # ------------------------------------------------------------------ 冲击特效
    def spawn_impact(self, wx: float, wy: float, strength: float = 1.0) -> None:
        """首领坠地冲击：扬起环形尘土并迸出火星。"""
        n = 16
        for i in range(n):
            k = i / max(1, n - 1)
            ang = math.pi * (0.06 + 0.88 * k)
            side = 1 if i % 2 == 0 else -1
            spd = (2.0 + 1.8 * ((i * 37) % 7) / 7.0) * strength
            self._dust.append({
                "x": float(wx), "y": float(wy),
                "vx": math.cos(ang) * spd * side,
                "vy": abs(math.sin(ang)) * spd * 0.75,
                "life": 0.45 + 0.3 * ((i * 13) % 5) / 5.0,
                "age": 0.0,
                "r": (5.0 + 5.0 * ((i * 11) % 5) / 5.0) * strength,
                "spark": (i % 3 == 0),
            })

    def _update_dust(self, dt: float) -> None:
        dt = max(0.0, min(0.1, float(dt)))
        for p in self._dust:
            p["age"] += dt
            p["x"] += p["vx"] * dt
            p["y"] += p["vy"] * dt
            p["vy"] -= (11.0 if p["spark"] else 2.0) * dt
            p["vx"] *= (1.0 - 2.2 * dt)
        self._dust = [p for p in self._dust if p["age"] < p["life"]]

    def _draw_dust(self, surf: pygame.Surface) -> None:
        """落地尘土与火星：整层画在半透明层上，避免出现生硬的描边圆圈。"""
        if not self._dust:
            return
        layer = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        for p in self._dust:
            k = 1.0 - max(0.0, min(1.0, p["age"] / max(1e-6, p["life"])))
            x, y = self.cam.to_screen(p["x"], p["y"])
            if p["spark"]:
                a = int(235 * k)
                if a <= 0:
                    continue
                pygame.draw.circle(layer, (255, 176, 74, a), (x, y), max(1, int(p["r"] * 0.5)))
                pygame.draw.circle(layer, (255, 244, 214, a), (x, y), 1)
            else:
                # 尘土：三层递减的实心圆叠出柔和的团块
                base_a = int(105 * k * k)
                if base_a <= 0:
                    continue
                for f, mul in ((1.0, 1.0), (0.68, 0.72), (0.38, 0.45)):
                    r = max(1, int(p["r"] * (1.0 + (1.0 - k) * 2.4) * f))
                    pygame.draw.circle(layer, (206, 190, 164, int(base_a * mul)), (x, y), r)
        surf.blit(layer, (0, 0))
