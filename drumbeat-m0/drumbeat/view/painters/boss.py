"""Boss 绘制：本体、光环、聚光、残影与火花。"""
from __future__ import annotations

import pygame
from ...assets import BOSS_ANCHOR
from ...boss_art import BOSS_RENDER_SCALE, effective_rotation, light_bands, rotated_anchor_px
from ...config import DATA, SCREEN_H, SCREEN_W
from ..theme import GOLD, ORANGE, RED, WHITE


class BossPainter:
    # ------------------------------------------------------------------ 首领与投射物
    def _draw_boss(self, surf: pygame.Surface, boss) -> None:
        """按素材锚点绘制灯笼魇；死亡第 5 帧起整体压暗（素材本身已熄灯）。

        战败坠地时绕自身锚点缓慢旋转（boss.death_rot_deg），坠地拖尾残影
        画在本体下方；锚点位置用 boss_art 的同一套公式回算，保证旋转后
        灯笼边缘仍然贴地。

        登场演出时：灯笼自下而上逐段点亮（未点亮处压暗），并从 scale_from
        缓慢长到正常大小；血条与名字牌在演出结束后才出现。
        """
        x, anchor_y = self.cam.to_screen(boss.x, boss.y)
        entrance = getattr(boss, "entrance_state", "idle") == "running"
        scale = BOSS_RENDER_SCALE * self.cam.zoom   # 512px 源 → 约 317px 显示（随镜头变焦）
        rot = float(getattr(boss, "death_rot_deg", 0.0)) if boss.dead else 0.0
        if boss.dead:
            self._draw_boss_trail(surf, boss)
        spr = self.assets.boss(boss.anim_name, boss.frame)
        tint = (255, 255, 255) if boss.white_flash_t > 0 else (
            (150, 20, 20) if boss.hit_flash_t > 0 else None)
        drawn = False
        if spr is not None:
            base = self.assets.scaled(spr, int(spr.get_width() * scale), int(spr.get_height() * scale))
            if boss.facing < 0:
                base = self.assets.flipped(base)
            if entrance:
                # 登场：灯笼逐段点亮，未点亮的部分压暗成剪影
                ent = DATA.boss.get("entrance", {})
                base = light_bands(base, float(boss.entrance_lit),
                                   bands=int(ent.get("light_bands", 5)),
                                   dim=float(ent.get("light_dim", 0.22)))
            if abs(rot) > 0.01:
                eff = effective_rotation(rot, boss.facing)
                img = pygame.transform.rotate(base, eff)
                ax, ay = rotated_anchor_px(base.get_width(), base.get_height(),
                                           img.get_size(), eff, flipped=boss.facing < 0)
            else:
                img = base
                ax = BOSS_ANCHOR[0] * img.get_width()
                ay = BOSS_ANCHOR[1] * img.get_height()
            if tint is not None:
                img = self.assets.tinted(img, tint)
            if boss.dead:
                # 熄灯定格：整体压暗到约三成亮度，强化「熄灭」观感
                img = img.copy()
                img.fill((70, 70, 85), special_flags=pygame.BLEND_RGB_MULT)
            if entrance:
                # 登场：由小长到正常大小（锚点按新尺寸回算，位置不跳）
                esc = float(boss.entrance_scale)
                if abs(esc - 1.0) > 0.005:
                    nw = max(1, int(img.get_width() * esc))
                    nh = max(1, int(img.get_height() * esc))
                    img = pygame.transform.scale(img, (nw, nh))
                    ax = BOSS_ANCHOR[0] * nw
                    ay = BOSS_ANCHOR[1] * nh
            surf.blit(img, (x - ax, anchor_y - ay))
            drawn = True
        if not drawn:
            self._draw_boss_fallback(surf, boss, x, anchor_y)

        if boss.dead:
            self._draw_boss_sparks(surf, boss)     # 余烬火星画在灯笼之前
            return                          # 击败坠地后：熄灭定格，血条/护盾条/前摇警示全部移除

        if entrance:
            self._draw_boss_halo(surf, x, anchor_y, float(boss.entrance_lit))
            return                          # 登场演出中：血条/名字牌暂不出现

        # 灯笼主体血条（阶段分段）+ 上方白色护盾条
        bw = 220
        by = anchor_y - int(2.9 * self.cam.ppu)
        if boss.max_shield > 0.0 and not boss.shield_broken:
            sy = by - 12
            pygame.draw.rect(surf, (70, 70, 78), pygame.Rect(x - bw // 2, sy, bw, 6))
            shield_w = int(bw * max(0.0, boss.shield / boss.max_shield))
            if shield_w > 0:
                pygame.draw.rect(surf, WHITE, pygame.Rect(x - bw // 2, sy, shield_w, 6))
            pygame.draw.rect(surf, (200, 200, 205), pygame.Rect(x - bw // 2, sy, bw, 6), 1)
        pygame.draw.rect(surf, (40, 20, 20), pygame.Rect(x - bw // 2, by, bw, 8))
        pygame.draw.rect(surf, RED, pygame.Rect(x - bw // 2, by, int(bw * max(0.0, boss.hp / boss.max_hp)), 8))
        pygame.draw.rect(surf, GOLD, pygame.Rect(x - bw // 2, by, bw, 8), 1)
        lab = self.font_s.render(f"{boss.name} · {boss.phase_name}", True, GOLD)
        plate_w = lab.get_width() + 12
        name_plate = pygame.Surface((plate_w, lab.get_height() + 4), pygame.SRCALPHA)
        name_plate.fill((0, 0, 0, 120))
        surf.blit(name_plate, (x - plate_w // 2, by - 24))
        surf.blit(lab, (x - lab.get_width() // 2, by - 22))

        # 前摇警示：与巡逻兵一致，蓄力条满即命中
        if boss.is_attacking and boss.startup_s > 0.0:
            prog = max(0.0, min(1.0, boss.t / boss.startup_s))
            pygame.draw.rect(surf, ORANGE, pygame.Rect(x - 24, by - 10, int(48 * prog), 4))
            pygame.draw.circle(surf, ORANGE, (x, by - 18), 5)

    # ------------------------------------------------------------------ 登场演出
    @staticmethod
    def _radial_rings(surf: pygame.Surface, cx: float, cy: float,
                      r0: float, r1: float, a0: int, a1: int,
                      color=(0, 0, 0), steps: int = 28) -> None:
        """用同心环铺出径向渐变。

        环与环互不重叠，因此每圈的 alpha 不会被叠加，可以得到干净的衰减：
        a0 → a1 为半径 r0 → r1 处的 alpha 变化。
        """
        span = max(1.0, r1 - r0)
        step = span / max(1, steps)
        for i in range(steps):
            ra = r0 + i * step
            t = i / max(1, steps - 1)
            a = int(round(a0 + (a1 - a0) * t))
            if a <= 0:
                continue
            pygame.draw.circle(surf, (color[0], color[1], color[2], a),
                               (int(cx), int(cy)), int(ra + step),
                               max(1, int(step) + 1))

    def _halo_surface(self, r: int) -> pygame.Surface:
        """复用的光晕画布（半透明），避免每帧新建大表面。"""
        if self._halo_surf is None or self._halo_surf.get_width() != r * 2:
            self._halo_surf = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
        return self._halo_surf

    def _spot_surface(self) -> pygame.Surface:
        """复用的聚光压暗画布（整屏半透明）。"""
        if self._spot_surf is None:
            self._spot_surf = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        return self._spot_surf

    def _draw_boss_halo(self, surf: pygame.Surface, cx: int, cy: int, lit: float) -> None:
        """灯笼点亮时的暖色光晕：由中心向外衰减。"""
        if lit <= 0.02:
            return
        r = 240
        layer = self._halo_surface(r)
        layer.fill((0, 0, 0, 0))
        self._radial_rings(layer, r, r, 10.0, float(r), int(150 * lit), 0,
                           color=(255, 168, 74), steps=26)
        surf.blit(layer, (cx - r, cy - r))

    def _spot_strength(self, boss) -> float:
        """聚光强度：推镜时淡入，尾声时淡出。"""
        ent = DATA.boss.get("entrance", {})
        dur = max(0.1, float(ent.get("duration_s", 2.6)))
        t = float(getattr(boss, "entrance_t", 0.0))
        fade_in = min(1.0, t / 0.35)
        fade_out = min(1.0, max(0.0, (dur - t) / 0.80))
        return fade_in * fade_out

    def _draw_spotlight(self, surf: pygame.Surface, boss) -> None:
        """登场聚光：四周压暗，把视线压到首领身上。

        性能：外圈 alpha 恒定，改为一次整屏矩形填充；只有内圈的渐变
        需要 26 个同心环（实测省掉外圈 26 环后约省 1.3ms/帧）。
        """
        ent = DATA.boss.get("entrance", {})
        if not ent.get("spotlight", True):
            return
        strength = self._spot_strength(boss)
        if strength <= 0.01:
            return
        radius = float(ent.get("spot_radius", 430))
        alpha = int(float(ent.get("spot_alpha", 150)) * strength)
        layer = self._spot_surface()
        layer.fill((0, 0, 0, 0))
        x, y = self.cam.to_screen(boss.x, boss.y)
        # 内圈：亮度由中心向外爬升（14 环足够平滑）；
        # 外圈：alpha 恒定，12 个大环即可铺到屏幕四角（原来是 26 环，实测多耗 1.3ms）。
        self._radial_rings(layer, x, y, radius * 0.34, radius, 0, alpha,
                           color=(0, 0, 0), steps=14)
        far = max(radius * 2.0, 1700.0)
        self._radial_rings(layer, x, y, radius, far, alpha, alpha,
                           color=(0, 0, 0), steps=12)
        surf.blit(layer, (0, 0))

    def _draw_boss_trail(self, surf: pygame.Surface, boss) -> None:
        """坠地拖尾：沿坠落轨迹留下渐隐的灯笼残影（余烬色）。

        采样之间的角度差很小（每秒约 18°），因此整串残影共用同一张旋转图，
        只改 alpha，既看不出差别也省下逐帧旋转的开销。
        """
        trail = getattr(boss, "death_trail", None)
        if not trail:
            return
        fx = DATA.boss.get("death_fx", {})
        life = max(0.05, float(fx.get("trail_life_s", 0.45)))
        spr = self.assets.boss("death", boss.frame)
        if spr is None:
            return
        scale = BOSS_RENDER_SCALE
        base = self.assets.scaled(spr, int(spr.get_width() * scale), int(spr.get_height() * scale))
        if boss.facing < 0:
            base = self.assets.flipped(base)
        eff = effective_rotation(float(trail[-1]["rot"]), boss.facing)
        img = pygame.transform.rotate(base, eff)
        # 余烬化：加色叠一层暖光，形成熄灭灯笼的余温拖尾
        img = img.copy()
        img.fill((96, 42, 14), special_flags=pygame.BLEND_RGB_ADD)
        ax, ay = rotated_anchor_px(base.get_width(), base.get_height(),
                                   img.get_size(), eff, flipped=boss.facing < 0)
        for s in trail:
            k = 1.0 - max(0.0, min(1.0, float(s["age"]) / life))
            alpha = int(120 * k * k)
            if alpha <= 3:
                continue
            img.set_alpha(alpha)
            gx, gy = self.cam.to_screen(float(s["x"]), float(s["y"]))
            surf.blit(img, (gx - ax, gy - ay))
        img.set_alpha(None)

    def _draw_boss_sparks(self, surf: pygame.Surface, boss) -> None:
        """坠落余烬：画在灯笼之前，形成从身上甩出的火星拖尾。"""
        for s in getattr(boss, "death_sparks", ()) or ():
            k = 1.0 - max(0.0, min(1.0, float(s["age"]) / max(1e-6, float(s["life"]))))
            x, y = self.cam.to_screen(float(s["x"]), float(s["y"]))
            r = max(1, int(float(s["r"]) * (0.4 + 0.6 * k)))
            if r >= 2:
                pygame.draw.circle(surf, (255, 168, 62), (x, y), r)
            pygame.draw.circle(surf, (255, 240, 205), (x, y), 1)

    def _draw_boss_fallback(self, surf, boss, x: int, y: int) -> None:
        """缺图回退：红色圆灯 + 金环，保证功能可验收。"""
        r = int(1.0 * self.cam.ppu)
        col = (90, 18, 24) if boss.dead else ((220, 40, 50) if boss.hit_flash_t <= 0 else (255, 120, 120))
        pygame.draw.circle(surf, col, (x, y - r), r)
        pygame.draw.circle(surf, GOLD, (x, y - r), r, 3)
        pygame.draw.circle(surf, ORANGE, (x, y - r), r // 3)
