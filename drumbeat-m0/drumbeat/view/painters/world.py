"""世界绘制：天空、视差层、地形、机关与节拍平台。"""
from __future__ import annotations

import math
import pygame
from ...config import PIXELS_PER_UNIT as BASE_PPU
from ...config import DATA, SCREEN_H, SCREEN_W
from ..parallax import FOG_COLOR, PARALLAX_LAYERS
from ..theme import GOLD, GROUND_SCREEN_Y, ORANGE, RED


class WorldPainter:
    # ------------------------------------------------------------------ 世界
    def draw_world(self, surf: pygame.Surface, level, player, combat,
                   ultimate_dim: float = 0.0, debug: bool = False,
                   dt: float = 0.0) -> None:
        surf.fill((16, 14, 18))                       # 兜底底色：地平线以下与关卡范围外不留黑
        surf.blit(self._sky_surface(), (0, 0))
        for cfg in PARALLAX_LAYERS:
            self._blit_layer(surf, self._prep_layer(*cfg))

        # 背景压暗 15%（ratio=0.15）：只作用于天空与视差层，
        # 地形与角色在其后绘制，因此不受影响。
        self._dim_overlay(surf, float(DATA.boss["dim"]["background_ratio"]))

        self._draw_tiled_solids(surf, level.ground_rects + level.platform_rects)
        self._draw_pits(surf, level)
        for r in getattr(level, "ladders", ()):
            self._draw_ladder(surf, r)
        for r in getattr(level, "one_way_rects", ()):
            self._draw_one_way(surf, r)
        self._update_geo(dt, level)
        for e in getattr(level, "beat_platforms", ()):
            self._draw_beat_platform(surf, level, e)
        for pad in getattr(level, "bounces", ()):
            self._draw_bounce(surf, pad, player)
        for r in level.low_wall_rects:
            self._draw_obstacle(surf, r)
        for b in getattr(level, "breakables", ()):
            if not b.broken:
                self._draw_breakable(surf, b)
        for e in getattr(level, "beat_gates", ()):
            self._draw_beat_gate(surf, level, e, dt)
        for g in getattr(level, "gates", ()):
            if g.kind == "locked":
                self._draw_locked_gate(surf, g, not level.switch_pressed(g.unlock), dt)
        for sw in getattr(level, "switches", {}).values():
            self._draw_switch(surf, sw, level)
        for r in level.hazard_rects:
            self._draw_spikes(surf, r, level)
        self._draw_bombs(surf, level)

        # 终点
        gx, gy = self.cam.to_screen(level.goal_x, 0.0)
        pygame.draw.rect(surf, GOLD, pygame.Rect(gx - 6, gy - 180, 12, 180))
        pygame.draw.polygon(surf, RED, [(gx + 6, gy - 180), (gx + 66, gy - 156), (gx + 6, gy - 132)])

        for e in level.enemies:
            self._draw_enemy(surf, e)
        boss = getattr(level, "boss", None)
        entrance = boss is not None and getattr(boss, "entrance_state", "idle") == "running"
        if boss is not None and not entrance:
            self._draw_boss(surf, boss)
        self._draw_player(surf, player, combat, debug, dt)
        for fb in getattr(level, "fireballs", ()):
            self._draw_fireball(surf, fb)
        if entrance:
            # 登场聚光：四周压暗，首领随后重新画在暗幕之上（不被压暗）
            self._draw_spotlight(surf, boss)
            self._draw_boss(surf, boss)

        # 坠地冲击尘土（画在角色之上，形成前扬感）
        self._update_dust(dt)
        self._draw_dust(surf)

        # 大招 30% 暗化：叠加在 15% 背景暗化之上，覆盖整个世界（含玩家），
        # HUD 在 draw_hud 中绘制于其后，不受影响。
        if ultimate_dim > 0.0:
            ratio = float(DATA.boss["dim"]["ultimate_ratio"])
            self._dim_overlay(surf, ratio * min(1.0, max(0.0, ultimate_dim)))

    @staticmethod
    def _dim_overlay(surf: pygame.Surface, ratio: float) -> None:
        """以黑色半透明层实现亮度降低，ratio 为降低比例。"""
        if ratio <= 0.0:
            return
        layer = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        layer.fill((0, 0, 0, int(255 * min(1.0, ratio))))
        surf.blit(layer, (0, 0))

    # ------------------------------------------------------------------ 背景
    def _sky_surface(self) -> pygame.Surface:
        """用天空素材的取色生成整屏竖直渐变（素材本身只有中间一条带）。

        第二层优化：消除天空与背景的割裂。渐变底端不再取素材最底部的粉紫色，
        而是在中景（mid）顶部之前过渡到中景顶部色，使天空与背景在交接处颜色连续。
        """
        sky_key = round(self.cam.zoom / 0.05) * 0.05
        cached = self._sky_cache.get(sky_key)
        if cached is not None:
            self._sky, self._sky_key = cached, sky_key
            return cached
        h = int(GROUND_SCREEN_Y) + 4
        s = pygame.Surface((SCREEN_W, h))
        base = self.assets.env("sky")
        if base is None:
            s.fill((30, 30, 36))
            self._sky = s
            self._sky_key = sky_key
            self._sky_cache[sky_key] = s
            return s
        box = self._layer_crop_box("sky", base)
        top = self._row_color(base, box.top + 3, box)
        mid_col = self._row_color(base, box.bottom - 3, box)   # 素材底端色（粉紫/晚霞）
        horizon = self._horizon_color()                          # 中景顶部最亮色，用于衔接
        horizon_y = self._mid_top_y()                            # 中景顶部所在 y（割裂发生处）
        # 渐变：顶部蓝 → 中段晚霞粉紫（延续到 85%）→ 最后 15% 快速过渡到中景顶部色。
        # 把「粉紫 → 青灰」这段脏中间色压缩到紧贴树冠顶部的很窄一带，
        # 视觉上变成树冠上方的薄雾，而非横贯天空的灰绿色带。
        for y in range(h):
            if horizon_y > 0 and y < horizon_y:
                t = y / max(1, horizon_y)
                if t < 0.85:
                    col = self._lerp(top, mid_col, t / 0.85)
                else:
                    col = self._lerp(mid_col, horizon, (t - 0.85) / 0.15)
            else:
                col = horizon
            pygame.draw.line(s, col, (0, y), (SCREEN_W, y))
        self._sky = s
        self._sky_key = sky_key
        self._sky_cache[sky_key] = s
        return s

    def _mid_top_y(self) -> int:
        """计算中景（mid）层顶部的屏幕 y 坐标，与 _prep_layer 的 ground 锚点公式一致。"""
        mid = self.assets.env("mid")
        if mid is None:
            return int(GROUND_SCREEN_Y * 0.3)
        box = self._layer_crop_box("mid", mid)
        scale = 1.15 * self.cam.zoom
        param = 0.35
        tile_h = int(box.height * scale)
        return int(GROUND_SCREEN_Y - tile_h + param * self.cam.ppu)

    def _horizon_color(self) -> tuple[int, int, int]:
        """取中景（mid）顶部「最亮的一带」颜色，作为天空与背景的衔接色。

        中景顶部通常带一层向天空的透明渐隐（低 alpha 的天光），往下才是树冠、
        建筑等较暗内容。若直接采第一个高 alpha 行，会采到树冠的暗青灰色，
        把天空底端染暗、与粉紫晚霞跳变。因此改取顶部区域内平均亮度最高的行，
        它正是地平线附近明亮的天光色，与天空底端和暖色场景都更协调。
        """
        cached = self._layer_crops.get("horizon_color")
        if cached is not None:
            return cached
        mid = self.assets.env("mid")
        if mid is None:
            return (251, 246, 242)   # 默认米白兜底
        box = self._layer_crop_box("mid", mid)
        best = None
        best_lum = -1
        limit = min(box.bottom, box.top + 40)
        for y in range(box.top, max(box.top + 1, limit)):
            col = self._row_color(mid, y, box)
            lum = col[0] + col[1] + col[2]
            if lum > best_lum:
                best_lum = lum
                best = col
        result = best if best is not None else (251, 246, 242)
        self._layer_crops["horizon_color"] = result
        return result

    @staticmethod
    def _lerp(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
        return (int(a[0] + (b[0] - a[0]) * t),
                int(a[1] + (b[1] - a[1]) * t),
                int(a[2] + (b[2] - a[2]) * t))

    @staticmethod
    def _row_color(surf: pygame.Surface, y: int, box: pygame.Rect) -> tuple[int, int, int]:
        n = 5
        r = g = b = 0
        for i in range(n):
            x = box.left + int((i + 0.5) * box.width / n)
            c = surf.get_at((x, y))
            r += c[0]
            g += c[1]
            b += c[2]
        return (r // n, g // n, b // n)

    def _layer_crop_box(self, key: str, src: pygame.Surface) -> pygame.Rect:
        """素材的可见内容框（不随 zoom 变化），只算一次。

        get_bounding_rect 逐像素扫描整张 RGBA，1360x760 约 3ms；
        天空取色与视差裁剪都要用，缓存后变焦跨档不再重复扫描。
        """
        cached = self._layer_crops.get(f"box:{key}")
        if cached is not None:
            return cached
        box = src.get_bounding_rect(1)
        self._layer_crops[f"box:{key}"] = box
        return box

    def _layer_crop(self, key: str):
        """取素材裁剪结果（不随 zoom 变化），结果永久缓存。"""
        if key in self._layer_crops:
            return self._layer_crops[key]
        src = self.assets.env(key)
        crop = None
        if src is not None:
            if key.startswith("far"):
                # 远景层是带透明天空的整幅背景，保留原画布位置，避免裁剪后变成浮空横条
                crop = src
            else:
                box = self._layer_crop_box(key, src)
                crop = src.subsurface(box) if box.width > 0 and box.height > 0 else None
        self._layer_crops[key] = crop
        return crop

    def _prep_layer(self, key: str, factor: float, scale: float, mode: str, param: float,
                    spacing=None, fog: float = 0.0, lock_zoom: bool = False):
        """裁剪到内容范围并按需缩放，按 zoom 档位缓存（不再跨档清空）。

        第七参 fog 为雾强度：>0 时对贴图叠加雾色（大气透视）。
        第八参 lock_zoom：远景等带雾大图层锁定焦距，避免变焦跨档重烘焙。

        性能约束（Boss 变焦会连续跨 0.88~1.45 共 12 档）：
        1. 裁剪只算一次（见 _layer_crop），跨档不再扫描大图；
        2. 各档缓存全部保留，来回变焦时不重复 scaled/fogged；
           档位有限，最多 12 张/层，内存可控。
        """
        zq = 1.0 if lock_zoom else round(self.cam.zoom / 0.05) * 0.05
        cache_key = f"{key}@{zq:.2f}@{mode}@{param}@{spacing}@{fog}@{lock_zoom}"
        if cache_key in self._layers:
            return self._layers[cache_key]
        rec = None
        crop = self._layer_crop(key)
        if crop is not None and crop.get_width() > 0 and crop.get_height() > 0:
            zs = scale * zq
            tile = self.assets.scaled(crop, max(1, int(crop.get_width() * zs)),
                                      max(1, int(crop.get_height() * zs)))
            if fog > 0.0:
                tile = self.assets.fogged(tile, FOG_COLOR, fog)
            if mode == "top":
                y = int(param * SCREEN_H)
            else:
                y = int(GROUND_SCREEN_Y - tile.get_height() + param * self.cam.ppu)
            step = int(float(spacing) * zq) if spacing else tile.get_width()
            # 锁定焦距层的滚动也用固定 ppu，避免变焦时远景视差速度突变
            rec = (tile, y, factor, max(1, step), 1.0 if lock_zoom else 0.0)
        self._layers[cache_key] = rec
        return rec

    def _blit_layer(self, surf: pygame.Surface, rec) -> None:
        """按视差滚动绘制背景层。

        相邻瓦片左右镜像拼接：拼接处两列像素来自同一图像数据，内容连续，因此看不出接缝。
        镜像奇偶用「世界锚定的瓦片序号」判断，保证镜头移动时不会突然翻转。
        """
        if rec is None:
            return
        if len(rec) == 5:
            tile, y, factor, step, lock = rec
        else:
            tile, y, factor, step = rec
            lock = 0.0
        if tile.get_width() < 1:
            return
        flip = self.assets.flipped(tile)
        ppu = BASE_PPU if lock else self.cam.ppu
        off = self.cam.x * ppu * factor               # 该层对应的世界坐标偏移
        x = int((-off) % step) - step
        while x < SCREEN_W:
            k = math.floor((off + x) / step)
            surf.blit(flip if k % 2 else tile, (x, y))
            x += step

    def _draw_tiled_solids(self, surf: pygame.Surface, rects) -> None:
        tile = self.assets.env("ground")
        for r in rects:
            x, y = self.cam.to_screen(r.x, r.y + r.h)
            w = int(r.w * self.cam.ppu)
            h = int(r.h * self.cam.ppu)
            if w <= 0 or h <= 0:
                continue
            if tile is None:
                pygame.draw.rect(surf, (54, 48, 44), pygame.Rect(x, y, w, h))
                pygame.draw.rect(surf, (86, 76, 66), pygame.Rect(x, y, w, h), 2)
                continue
            tw = max(1, int(tile.get_width() * h / tile.get_height()))
            t = self.assets.scaled(tile, tw, h)
            clip = surf.get_clip()
            surf.set_clip(pygame.Rect(x, y, w, h))
            tx = x
            while tx < x + w:
                surf.blit(t, (tx, y))
                tx += tw
            surf.set_clip(clip)
            pygame.draw.rect(surf, (96, 120, 140), pygame.Rect(x, y, w, 3))

    def _rect(self, surf, wx, wy, ww, wh, fill, edge) -> None:
        x, y = self.cam.to_screen(wx, wy + wh)
        pygame.draw.rect(surf, fill, pygame.Rect(x, y, int(ww * self.cam.ppu), int(wh * self.cam.ppu)))
        pygame.draw.rect(surf, edge, pygame.Rect(x, y, int(ww * self.cam.ppu), int(wh * self.cam.ppu)), 2)

    def _draw_spikes(self, surf, r, level) -> None:
        """普通地刺整图上下位移做伸缩：extend=0 藏入地下，1 完全伸出。

        素材是三根金色尖刺 + 底座。整张图随 extend 上下移动，超出地面
        的部分用 clip 裁掉，于是看起来像从地里长出来又缩回去。
        """
        spr = self.assets.trap("spike", 0)
        x, ground = self.cam.to_screen(r.x, r.y)
        w = max(4, int(round(r.w * self.cam.ppu)))
        h = max(4, int(round(spr.get_height() * w / max(1, spr.get_width())))) if spr else 0
        if spr is None:
            # 缺图回退：三角形随伸出高度变化
            extend = getattr(level, "spike_extend", 1.0)
            n = max(2, int(r.w / 0.4))
            step = r.w / n
            for i in range(n):
                x0, y0 = self.cam.to_screen(r.x + i * step, r.y)
                x1, y1 = self.cam.to_screen(r.x + (i + 0.5) * step, r.y + r.h * extend)
                x2, y2 = self.cam.to_screen(r.x + (i + 1) * step, r.y)
                pygame.draw.polygon(surf, ORANGE, [(x0, y0), (x1, y1), (x2, y2)])
            return
        extend = getattr(level, "spike_extend", 1.0)
        img = self.assets.scaled(spr, w, h)
        # 完全伸出时底边距地面 0；完全收起时下沉 82% 高度，露出一点底座
        # 让玩家能识别陷阱位置（真全藏会让地面看起来干净，玩家踩上去措手不及）
        bottom = ground + int(round((1.0 - extend) * h * 0.82))
        rect = img.get_rect(midbottom=(x + w // 2, bottom))
        clip = surf.get_clip()
        surf.set_clip(pygame.Rect(clip.left, clip.top, clip.width, max(0, ground - clip.top)))
        surf.blit(img, rect)
        surf.set_clip(clip)

    def _draw_bombs(self, surf, level) -> None:
        """炸弹陷阱：按状态机帧绘制。引信燃烧时轻微跳动提示，爆炸帧放大。"""
        for b in getattr(level, "bombs", []):
            if not b.visible:
                continue
            spr = self.assets.trap("bomb", b.frame)
            if spr is None:
                continue
            x, ground = self.cam.to_screen(b.rect.x, b.rect.y)
            w = max(4, int(round(b.rect.w * self.cam.ppu)))
            h = max(4, int(round(spr.get_height() * w / max(1, spr.get_width()))))
            img = self.assets.scaled(spr, w, h)
            rect = img.get_rect(midbottom=(x + w // 2, ground))
            surf.blit(img, rect)
            # 引信燃烧阶段画红色警示圈，随倒计时闪烁提示即将爆炸
            if b.state == "fuse":
                phase = (b.t / max(1e-6, b.fuse_s)) * 4.0
                if int(phase) % 2 == 0:
                    pygame.draw.ellipse(surf, (255, 60, 40),
                                        pygame.Rect(rect.left - 4, ground - 6, rect.width + 8, 12), 2)

    def _draw_obstacle(self, surf, r) -> None:
        """祠堂石墙：按碰撞矩形宽度平铺贴图，视觉与地面碰撞盒一致。"""
        spr = self.assets.trap("stone_wall", 0)
        if spr is None:
            self._rect(surf, r.x, r.y, r.w, r.h, (120, 44, 40), (190, 70, 60))
            return
        x, bottom = self.cam.to_screen(r.x, r.y)
        w = max(4, int(round(r.w * self.cam.ppu)))
        h = max(4, int(round(r.h * self.cam.ppu)))
        tile_h = max(6, int(round(spr.get_height() * w / max(1, spr.get_width()))))
        y = bottom - h
        while y < bottom:
            th = min(tile_h, bottom - y)
            surf.blit(self.assets.scaled(spr, w, th), (x, y))
            y += th
        pygame.draw.rect(surf, (58, 60, 66), pygame.Rect(x, bottom - h, w, h), 2)

    def _draw_pits(self, surf, level) -> None:
        """坑洞内壁：沿用地面砖纹 + 按深度压暗，避免「地面断口 → 纯色块」的穿帮。"""
        rects = sorted(level.ground_rects, key=lambda r: r.x)
        tile = self.assets.env("ground")
        for a, b in zip(rects, rects[1:]):
            gap = b.left - a.right
            if gap <= 0.02:
                continue
            x0, ground = self.cam.to_screen(a.right, a.y + a.h)
            x1, _ = self.cam.to_screen(b.left, b.y + b.h)
            w = x1 - x0
            depth = SCREEN_H - ground
            if w <= 0 or depth <= 0 or x1 < 0 or x0 > SCREEN_W:
                continue
            if tile is not None:
                th = max(1, int(round(3.0 * self.cam.ppu)))
                tw = max(1, int(tile.get_width() * th / tile.get_height()))
                t = self.assets.scaled(tile, tw, th)
                clip = surf.get_clip()
                surf.set_clip(pygame.Rect(x0, ground, w, depth))
                ty = ground
                while ty < SCREEN_H:
                    tx = x0
                    while tx < x0 + w:
                        surf.blit(t, (tx, ty))
                        tx += tw
                    ty += th
                surf.set_clip(clip)
            else:
                surf.fill((46, 50, 60), pygame.Rect(x0, ground, w, depth))
            # 越深越暗：单张 1px 宽的 alpha 斜坡拉伸平铺，避免硬色带
            surf.blit(self._pit_shade(w, depth), (x0, ground))
            # 两侧受光切面 + 内侧阴影：让断口像石壁而不是被裁掉的画面
            pygame.draw.rect(surf, (96, 104, 116), pygame.Rect(x0, ground, 3, depth))
            pygame.draw.rect(surf, (30, 30, 36), pygame.Rect(x0 + 3, ground, 6, depth))
            pygame.draw.rect(surf, (54, 56, 62), pygame.Rect(x1 - 3, ground, 3, depth))
            pygame.draw.rect(surf, (30, 30, 36), pygame.Rect(x1 - 9, ground, 6, depth))

    def _pit_shade(self, w: int, h: int) -> pygame.Surface:
        """按 (宽, 高) 缓存的坑内压暗层：顶部透明、底部近黑。"""
        key = (int(w), int(h))
        cached = self._pit_shades.get(key)
        if cached is not None:
            return cached
        if self._pit_ramp is None:
            ramp = pygame.Surface((1, 256), pygame.SRCALPHA)
            for y in range(256):
                t = y / 255.0
                # 顶部 30% 保留砖纹，往下迅速压到近黑：读作「深坑」而不是「矮墙」
                a = int(250 * min(1.0, t / 0.30))
                ramp.set_at((0, y), (0, 0, 0, a))
            self._pit_ramp = ramp
        if len(self._pit_shades) > 32:
            self._pit_shades.clear()
        cached = pygame.transform.scale(self._pit_ramp, key)
        self._pit_shades[key] = cached
        return cached

    def _draw_one_way(self, surf, r) -> None:
        """单向平台：石板 + 顶面高光。顶面高光是「此处可站」的视觉引导。"""
        x, bottom = self.cam.to_screen(r.x, r.y)
        w = max(4, int(round(r.w * self.cam.ppu)))
        h = max(4, int(round(r.h * self.cam.ppu)))
        top = bottom - h
        pygame.draw.rect(surf, (58, 54, 50), pygame.Rect(x, top, w, h))
        hi = max(2, h // 3)
        pygame.draw.rect(surf, (182, 166, 136), pygame.Rect(x, top, w, hi))
        pygame.draw.rect(surf, (26, 24, 22), pygame.Rect(x, bottom - 3, w, 3))
        # 板缝：按世界单位等距，缩放时不会忽密忽疏
        seam = max(14, int(round(1.2 * self.cam.ppu)))
        sx = x + seam
        while sx < x + w:
            pygame.draw.line(surf, (44, 42, 40), (sx, top), (sx, bottom))
            sx += seam

    def _draw_ladder(self, surf, r) -> None:
        """攀爬梯：两根立柱 + 等距横档，纯程序化绘制（无新素材）。"""
        x0, bottom = self.cam.to_screen(r.x, r.y)
        x1, top = self.cam.to_screen(r.x + r.w, r.y + r.h)
        w = max(3, x1 - x0)
        h = max(3, bottom - top)
        rail = max(2, int(round(0.16 * self.cam.ppu)))
        wood, light, dark = (108, 74, 46), (158, 116, 72), (58, 38, 24)
        pygame.draw.rect(surf, wood, pygame.Rect(x0, top, rail, h))
        pygame.draw.rect(surf, wood, pygame.Rect(x1 - rail, top, rail, h))
        step = max(8, int(round(0.55 * self.cam.ppu)))
        rung_h = max(2, int(round(0.1 * self.cam.ppu)))
        y = bottom - step
        while y > top:
            pygame.draw.rect(surf, light, pygame.Rect(x0, y, w, rung_h))
            pygame.draw.line(surf, dark, (x0, y + rung_h), (x0 + w, y + rung_h))
            y -= step
        pygame.draw.rect(surf, dark, pygame.Rect(x0, top, w, h), 1)

    # ------------------------------------------------------------------ 机关
    def _geo_anim_to(self, key: str, target: float, dt: float, rate: float = 9.0) -> float:
        """把某个机关的表现量一阶跟随到目标值（约 1/rate 秒到位）。

        开合必须有个过程：门瞬间消失会被读成「判定错了」，滑过去才是「我来晚了」。
        """
        cur = self._geo_anim.get(key)
        if cur is None:
            cur = target
        else:
            k = 1.0 - math.exp(-rate * max(0.0, min(0.1, dt)))
            cur += (target - cur) * k
        self._geo_anim[key] = cur
        return cur

    def _update_geo(self, dt: float, level) -> None:
        tick = getattr(level, "tick_switch_fx", None)
        if tick is not None:
            tick(dt)

    def _draw_beat_platform(self, surf, level, e) -> None:
        """节拍踏板：暖色石板 + 金色描边 + 随拍呼吸的光晕。

        与普通单向平台共用「暖石 + 顶光」这套可站立语言，靠光晕的呼吸区分：
        玩家必须一眼看出「这块板是活的、它有自己的节拍」。
        """
        st = level.beat_state(e.id)
        a = st.alpha
        if a <= 0.02:
            return
        # 预警不改板体透明度：降到半透会被读成「已经没了」，玩家就不敢踩了。
        # 改为让描边与光晕在金色与橙红之间跳——「这块板开始躁动」才是要传达的信息。
        warn = st.warn if st.solid else 0
        if warn:
            rate = 4.0 if warn >= 2 else 2.0     # 消失前 1 拍加快一倍
            hot = int(float(level.beat_pos) * rate) % 2 == 0
            edge = (255, 96, 40) if hot else (239, 159, 39)
            glow_k = 1.0 if hot else 0.4
        else:
            edge = (239, 159, 39)
            glow_k = 1.0 - 0.45 * (float(level.beat_pos) % 1.0)   # 每拍呼吸
        x, bottom = self.cam.to_screen(e.rect.x, e.rect.y)
        w = max(4, int(round(e.rect.w * self.cam.ppu)))
        h = max(4, int(round(e.rect.h * self.cam.ppu)))
        if x > SCREEN_W or x + w < 0:
            return
        m = max(4, int(round(0.16 * self.cam.ppu)))
        plate = pygame.Surface((w + m * 2, h + m * 2), pygame.SRCALPHA)
        for i in (3, 2, 1):
            g = i * max(2, m // 3)
            pygame.draw.rect(plate, edge + (int(44 * a * glow_k),),
                             pygame.Rect(m - g, m - g, w + g * 2, h + g * 2))
        body = pygame.Rect(m, m, w, h)
        pygame.draw.rect(plate, (58, 54, 50, int(255 * a)), body)
        pygame.draw.rect(plate, (182, 166, 136, int(255 * a)),
                         pygame.Rect(m, m, w, max(2, h // 2)))
        # 描边不能吃掉整个板体：板厚只有 0.4 单位（约 32px），边宽按板高比例取
        pygame.draw.rect(plate, edge + (int((160 + 90 * glow_k) * a),),
                         body, max(2, h // 8))
        surf.blit(plate, (x - m, bottom - h - m))

    def _draw_gate_frame(self, surf, r, ppu: float) -> tuple[int, int, int, int]:
        """牌坊式门框：两根立柱 + 横枋 + 瓦顶。返回门扇可用的内部矩形。

        为什么不做「门 + 上方一段砖」：独立的一段砖在街心看起来就是一根悬空的烟囱。
        牌坊自带立柱与瓦顶，孤零零站在巷子里也说得通，而且天然解释了「跳不过去」。
        """
        x, bottom = self.cam.to_screen(r.x, r.y)
        w = max(10, int(round(r.w * ppu)))
        vh = int(round(min(float(r.h), 4.6) * ppu))
        vtop = bottom - vh
        roof_h = max(5, int(round(0.42 * ppu)))
        over = max(3, int(round(0.22 * ppu)))
        pillar = max(3, int(round(0.30 * ppu)))
        beam_h = max(3, int(round(0.26 * ppu)))
        # 瓦顶：梯形，两端外挑
        pygame.draw.polygon(surf, (58, 52, 48), [
            (x - over, vtop + roof_h), (x + w + over, vtop + roof_h),
            (x + w - over // 2, vtop), (x + over // 2, vtop)])
        lip = max(2, roof_h // 3)
        pygame.draw.polygon(surf, (150, 34, 30), [
            (x - over, vtop + roof_h), (x + w + over, vtop + roof_h),
            (x + w + over, vtop + roof_h - lip), (x - over, vtop + roof_h - lip)])
        # 立柱
        for px in (x, x + w - pillar):
            pygame.draw.rect(surf, (86, 30, 26), pygame.Rect(px, vtop, pillar, vh))
            pygame.draw.rect(surf, (150, 34, 30), pygame.Rect(px, vtop, pillar, vh), 1)
        # 横枋 + 金线
        beam_y = vtop + roof_h
        pygame.draw.rect(surf, (150, 34, 30), pygame.Rect(x, beam_y, w, beam_h))
        pygame.draw.rect(surf, (184, 134, 11),
                         pygame.Rect(x, beam_y + beam_h - 2, w, 2))
        return (x + pillar, beam_y + beam_h,
                max(2, w - pillar * 2), max(2, bottom - beam_y - beam_h))

    def _draw_beat_gate(self, surf, level, e, dt: float) -> None:
        """鼓门：牌坊框 + 两扇上下对开的鼓板。按拍收起，闭合时挡路。"""
        st = level.beat_state(e.id)
        closed = self._geo_anim_to(f"gate:{e.id}", 1.0 if st.solid else 0.0, dt)
        dx, dy, dw, dh = self._draw_gate_frame(surf, e.rect, self.cam.ppu)
        if closed <= 0.01:
            return
        half = dh * closed / 2.0
        layer = pygame.Surface((dw, dh), pygame.SRCALPHA)
        face, frame = (96, 22, 22, 235), (150, 34, 30, 240)
        for y0, y1 in ((0.0, half), (dh - half, float(dh))):
            r = pygame.Rect(0, int(y0), dw, max(1, int(y1 - y0)))
            pygame.draw.rect(layer, face, r)
            pygame.draw.rect(layer, frame, r, max(1, dw // 10))
        if half > 2:
            # 门缝金线：闭合时最亮，是「门关上了」最直观的读数
            pygame.draw.rect(layer, (239, 159, 39, 215),
                             pygame.Rect(0, int(half) - 1, dw, 2))
            pygame.draw.rect(layer, (239, 159, 39, 215),
                             pygame.Rect(0, int(dh - half) - 1, dw, 2))
        surf.blit(layer, (dx, dy))

    def _draw_locked_gate(self, surf, g, locked: bool, dt: float) -> None:
        """锁门：同样的牌坊框，门板换成深色木门 + 金色鼓锁。

        锁门必须有可见形体和锁徽：没有视觉的「空气墙」会被玩家读成 bug。
        解锁只让门板与锁徽淡出，牌坊框留着——不能连门楼一起消失。
        """
        k = self._geo_anim_to(f"lock:{g.id}", 0.0 if locked else 1.0, dt, rate=6.0)
        dx, dy, dw, dh = self._draw_gate_frame(surf, g.rect, self.cam.ppu)
        a = 1.0 - k
        if a > 0.02:
            layer = pygame.Surface((dw, dh), pygame.SRCALPHA)
            pygame.draw.rect(layer, (48, 26, 22, int(245 * a)), pygame.Rect(0, 0, dw, dh))
            step = max(4, dw // 3)
            for i in (1, 2):
                pygame.draw.line(layer, (30, 16, 14, int(220 * a)),
                                 (i * step, 0), (i * step, dh), max(1, dw // 12))
            pygame.draw.rect(layer, (86, 80, 74, int(255 * a)), pygame.Rect(0, 0, dw, dh),
                             max(1, dw // 8))
            surf.blit(layer, (dx, dy))
        if a <= 0.02:
            return
        # 鼓锁：门中腰的金环，锁着时亮，解开后随门板一起暗下去
        r = max(4, int(round(0.26 * self.cam.ppu)))
        c = r * 2
        lock = pygame.Surface((r * 4, r * 4), pygame.SRCALPHA)
        pygame.draw.circle(lock, (239, 159, 39, int(90 * a)), (c, c), r + max(2, r // 3))
        pygame.draw.circle(lock, (184, 134, 11, int(235 * a)), (c, c), r, max(1, r // 4))
        pygame.draw.line(lock, (30, 24, 16, int(200 * a)),
                         (c, c - r // 2), (c, c + r // 2), max(1, r // 5))
        surf.blit(lock, (dx + dw // 2 - c, dy + dh // 2 - c))

    def _draw_switch(self, surf, sw, level) -> None:
        """机关：从地基吊起的一枚鼓环。

        做成「地面上的一坨」会被站在上面的角色完全挡住，玩家根本看不到交互物；
        吊环悬在脚上方 0.85 单位，角色从旁边走过时始终可见，踩上去才重叠。
        """
        x, y = self.cam.to_screen(sw.cx, sw.cy)
        ppu = self.cam.ppu
        r = max(5, int(round(0.30 * ppu)))
        base_h = max(2, r // 3)
        ly = y - int(round(0.85 * ppu))              # 环心：脚上方 0.85 单位
        # 地基与吊索
        pygame.draw.rect(surf, (44, 40, 38), pygame.Rect(x - r, y - base_h, r * 2, base_h))
        pygame.draw.line(surf, (108, 74, 46), (x, y - base_h), (x, ly + r), max(2, r // 5))
        # 金环：未触发按拍慢闪，触发后常亮
        beat = float(getattr(level, "beat_pos", 0.0))
        k = 1.0 if sw.pressed else (1.0 if int(beat * 2.0) % 2 == 0 else 0.35)
        ring = (239, 159, 39) if sw.pressed else (184, 134, 11)
        c = r * 2
        layer = pygame.Surface((r * 4, r * 4), pygame.SRCALPHA)
        for i, ga in ((0, int(80 * k)), (1, int(44 * k))):
            pygame.draw.circle(layer, ring + (ga,), (c, c),
                               r + r // 2 + i * max(2, r // 3), max(1, r // 3))
        pygame.draw.circle(layer, ring + (int(240 * k),), (c, c), r, max(1, r // 4))
        # 触发余辉：向外扩散一圈，给「按下去了」一个瞬时反馈
        if sw.flash_t > 0.0:
            p = 1.0 - min(1.0, sw.flash_t / 0.6)
            pygame.draw.circle(layer, (239, 159, 39, int(210 * (1.0 - p))), (c, c),
                               r + int(r * 1.8 * p), max(1, r // 4))
        surf.blit(layer, (x - c, ly - c))

    def _draw_breakable(self, surf, b) -> None:
        """可破坏墙：石墙贴图 + 暖褐染色 + 裂缝 + 檐口。

        与不可破坏的石墙共用同一张贴图，靠「暖褐染色 + 始终有的裂纹 + 檐口」
        区分：玩家必须能一眼认出「这面可以砸」，否则它就是个装饰。
        """
        x, bottom = self.cam.to_screen(b.rect.x, b.rect.y)
        w = max(4, int(round(b.rect.w * self.cam.ppu)))
        h = max(4, int(round(b.rect.h * self.cam.ppu)))
        if x > SCREEN_W or x + w < 0:
            return
        top = bottom - h
        spr = self.assets.trap("stone_wall", 0)
        if spr is None:                                  # pragma: no cover - 缺素材回退
            pygame.draw.rect(surf, (86, 80, 74), pygame.Rect(x, top, w, h))
        else:
            tile_h = max(6, int(round(spr.get_height() * w / max(1, spr.get_width()))))
            y = top
            while y < bottom:
                th = min(tile_h, bottom - y)
                surf.blit(self.assets.scaled(spr, w, th), (x, y))
                y += th
        tint = pygame.Surface((w, h), pygame.SRCALPHA)
        tint.fill((104, 46, 20, 48))                     # 暖褐：旧墙、可砸
        surf.blit(tint, (x, top))
        # 裂缝：始终至少有 1 条，hp 越低越密
        r = b.hp_ratio
        n = 1 if r > 0.85 else (2 if r > 0.55 else (3 if r > 0.25 else 4))
        for i in range(n):
            cx = x + w // 2 + int((i - 1) * w * 0.16)
            y0 = top + int(h * (0.10 + 0.20 * i))
            dx = w // 5 if i % 2 == 0 else -(w // 5)
            pts = [(cx, y0), (cx + dx, y0 + int(h * 0.14)),
                   (cx - dx // 2, y0 + int(h * 0.26)),
                   (cx + dx // 3, y0 + int(h * 0.36))]
            pygame.draw.lines(surf, (28, 20, 16), False, pts, max(2, w // 14))
        # 檐口：让它看起来是砌起来的，而不是一根插在地上的方柱
        cap_h = max(4, int(round(0.16 * self.cam.ppu)))
        pygame.draw.rect(surf, (122, 98, 74), pygame.Rect(x - 3, top, w + 6, cap_h))
        pygame.draw.rect(surf, (58, 46, 34), pygame.Rect(x - 3, top + cap_h, w + 6, 2))
        if b.hit_flash_t > 0.0:
            fl = pygame.Surface((w, h), pygame.SRCALPHA)
            fl.fill((255, 245, 220, int(150 * min(1.0, b.hit_flash_t / 0.15))))
            surf.blit(fl, (x, top))
        pygame.draw.rect(surf, (26, 24, 22), pygame.Rect(x, top, w, h), 2)

    def _draw_bounce(self, surf, pad, player) -> None:
        """弹跳鼓：鼓面嵌在地面里，只露出鼓面与一圈金箍。

        鼓面中心正好落在触发面上——玩家踩的是「鼓面」而不是「鼓前面」，
        压扁动画也从这个面开始，读起来才是「鼓被踩下去了」。
        """
        x, gy = self.cam.to_screen(pad.rect.x, pad.rect.y + pad.rect.h)
        w = max(8, int(round(pad.rect.w * self.cam.ppu)))
        if x > SCREEN_W or x + w < 0:
            return
        squash = 0.0
        if player is not None and getattr(player, "bounce_t", 0.0) > 0.0:
            if abs(player.x - (pad.rect.x + pad.rect.w / 2)) <= pad.rect.w:
                squash = min(1.0, player.bounce_t / 0.28)
        k = 1.0 - 0.45 * squash
        # 鼓身：沉进地面的那一段
        body_h = max(3, int(round(0.18 * self.cam.ppu * k)))
        pygame.draw.rect(surf, (96, 34, 28), pygame.Rect(x, gy, w, body_h))
        # 鼓面：压扁的椭圆，中心落在触发面上
        fh = max(6, int(round(0.32 * self.cam.ppu * k)))
        face = pygame.Rect(x, gy - fh // 2, w, fh)
        pygame.draw.ellipse(surf, (198, 176, 142), face)
        pygame.draw.ellipse(surf, (184, 134, 11), face, max(2, fh // 5))
        # 鼓钉：沿鼓面上下缘各一排
        nail = max(2, int(round(0.07 * self.cam.ppu)))
        for i in range(6):
            nx = x + int(w * (i + 0.5) / 6.0) - nail // 2
            ny = face.top + (2 if i % 2 == 0 else fh - nail - 2)
            pygame.draw.rect(surf, (239, 159, 39), pygame.Rect(nx, ny, nail, nail))
