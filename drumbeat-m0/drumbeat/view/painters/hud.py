"""界面绘制：状态条、诊断面板、手感面板、菜单与按键提示。"""
from __future__ import annotations

import math
import pygame
from ...config import DATA, SCREEN_H, SCREEN_W
from ..bar_fx import BarFx
from ..theme import (BAR_EN_FULL, BAR_EN_HIGH, BAR_EN_LOW, BAR_EN_MID, BAR_FULL_SWEEP_S,
                     BAR_HP_DARK, BAR_HP_EMPTY, BAR_HP_HIGH, BAR_HP_LOW, BAR_HP_MID,
                     BAR_PARTICLE_S, BAR_SHAKE_PX, BAR_SHAKE_S, GOLD, GREY,
                     HUD_STATUS_BAND_H, HUD_STATUS_Y, RED, WHITE, _mix)


class HudPainter:
    # ------------------------------------------------------------------ HUD
    def draw_hud(self, surf, player, energy, combat, elapsed, level,
                 streak: int = 0, status: str = "", status_color=GOLD,
                 dt: float = 0.0) -> None:
        """常规 HUD：左上生命/鼓劲、右上统计、下沿唯一状态条。

        不接收 music / judgement：节拍与合拍结果只通过音频传达，
        中央游玩区不绘制任何界面元素。dt 驱动资源条特效，默认 0 兼容测试调用。
        """
        # 左上：常驻资源读数（颜色/特效由 BarFx 计算，数值本身完全不改动）
        self._energy_fx.scale = float(energy.max)
        self._bar(surf, 24, 24, 240, 16, self._hp_fx,
                  player.hp / float(DATA.combat["player_hp"]), "生命", dt)
        self._bar(surf, 24, 54, 240, 16, self._energy_fx, energy.ratio, "鼓劲", dt)

        # 右上：常驻统计（不再显示板式 / BPM / 拍相位）
        t1 = self.font_m.render(f"槌花 {combat.hit_count}   合拍连段 {streak}", True, WHITE)
        t2 = self.font_m.render(f"用时 {elapsed:5.1f}s / 目标 {level.target_time_s:.0f}s", True, GREY)
        plate_w = max(t1.get_width(), t2.get_width()) + 24
        plate = pygame.Surface((plate_w, 62), pygame.SRCALPHA)
        plate.fill((0, 0, 0, 115))
        surf.blit(plate, (SCREEN_W - 12 - plate_w, 16))
        surf.blit(t1, (SCREEN_W - 24 - t1.get_width(), 24))
        surf.blit(t2, (SCREEN_W - 24 - t2.get_width(), 54))

        self._draw_status(surf, status, status_color)

    @staticmethod
    def _bar_color(fx: BarFx, ratio: float) -> tuple[int, int, int]:
        """颜色只由当前值与内部动画时钟决定，与玩法数值无关。"""
        ratio = max(0.0, min(1.0, float(ratio)))
        if fx.kind == "hp":
            if ratio <= 1e-3:
                return BAR_HP_EMPTY
            if ratio > 0.60:
                return BAR_HP_HIGH
            if ratio > 0.30:
                return BAR_HP_MID
            hz = 5.0 if ratio <= 0.15 else 3.3
            wave = 0.5 + 0.5 * math.sin(2.0 * math.pi * hz * fx.clock)
            return _mix(BAR_HP_DARK, BAR_HP_LOW, 0.15 + 0.85 * wave)
        if ratio >= 1.0 - 1e-6:
            return BAR_EN_FULL
        if ratio >= 0.75:
            return BAR_EN_HIGH
        if ratio >= 0.25:
            return BAR_EN_MID
        return BAR_EN_LOW

    @staticmethod
    def _bar_sweep(ov: pygame.Surface, rect: pygame.Rect, clock: float,
                   period: float, color, max_alpha: int) -> None:
        """低透明度高光沿条面扫过；周期与相位完全由内部时钟决定。"""
        phase = (clock % max(0.01, period)) / max(0.01, period)
        sx = rect.left - 32 + int(phase * (rect.width + 64))
        clip = ov.get_clip()
        ov.set_clip(rect)
        for i, factor in enumerate((0.25, 0.6, 1.0)):
            a = int(max_alpha * factor)
            pygame.draw.rect(ov, (*color, a),
                             pygame.Rect(sx + i * 8, rect.top, 8, rect.height))
        ov.set_clip(clip)

    def _bar(self, surf, x, y, w, h, fx: BarFx, ratio: float,
             label: str, dt: float = 0.0) -> None:
        """绘制一条资源条：静态配色分层 + 事件驱动特效，全部约束在条外扩 4px 内。"""
        fx.update(ratio, dt)
        ratio = max(0.0, min(1.0, float(ratio)))
        color = self._bar_color(fx, ratio)

        shake_x = x
        if fx.shake_t > 0.0:
            amp = BAR_SHAKE_PX * fx.shake_t / BAR_SHAKE_S
            shake_x += int(round(amp * math.sin(fx.clock * 2.0 * math.pi * 28.0)))
        rect = pygame.Rect(shake_x, y, w, h)
        pygame.draw.rect(surf, (40, 40, 44), rect, border_radius=3)
        fill_w = int(w * max(0.0, min(1.0, fx.shown)))
        if fill_w > 0:
            pygame.draw.rect(surf, color, pygame.Rect(shake_x, y, fill_w, h), border_radius=3)
        pygame.draw.rect(surf, (90, 90, 96), rect, 1, border_radius=3)

        ov = pygame.Surface((w + 8, h + 8), pygame.SRCALPHA)
        bar_local = pygame.Rect(4, 4, w, h)
        ov.set_clip(bar_local)

        # 残影：旧值到新值之间正在收缩的一段，直观显示「掉了多少 / 消耗了多少」
        if fx.ghost_t > 0.0 and fx.ghost_from > ratio:
            hi = ratio + (fx.ghost_from - ratio) * (fx.ghost_t / fx.ghost_duration)
            gw = max(1, int((hi - ratio) * w))
            ghost_col = (70, 14, 22) if fx.kind == "hp" else (120, 66, 12)
            pygame.draw.rect(ov, (*ghost_col, 205),
                             pygame.Rect(4 + int(ratio * w), 4, gw, h))

        # 白闪 / 回血扫光 / 满堂彩横扫
        if fx.flash_t > 0.0:
            alpha = int(210 * fx.flash_t / fx.flash_duration)
            if fx.sweep:
                self._bar_sweep(ov, bar_local, fx.clock, max(0.05, fx.flash_duration),
                                fx.flash_color, alpha)
            else:
                pygame.draw.rect(ov, (*fx.flash_color, alpha), bar_local)

        # 满槽常驻高光扫过（1.2s 周期，alpha 140 以在明亮背景上仍清晰可见）
        if fx.kind == "energy" and ratio >= 1.0 - 1e-6:
            self._bar_sweep(ov, bar_local, fx.clock, BAR_FULL_SWEEP_S, (255, 240, 190), 140)

        # 大增量粒子：沿条面从边缘向后散出，全部裁剪在条内
        if fx.particle_t > 0.0:
            age = BAR_PARTICLE_S - fx.particle_t
            for i in range(3):
                px = 4 + fill_w - int(age * (46 + 18 * i))
                py = 4 + h * (0.25 + 0.25 * i) + 3.0 * math.sin(age * 26.0 + i)
                if bar_local.left <= px <= bar_local.right:
                    a = int(220 * max(0.0, 1.0 - age / BAR_PARTICLE_S))
                    pygame.draw.circle(ov, (255, 232, 150, a), (int(px), int(py)), 2)

        # 鼓劲领先边缘：主动获得为亮金，衰减为琥珀褐
        if fx.kind == "energy" and fill_w > 0:
            edge_w = min(6, w - max(0, fill_w - 6))
            edge_col = (150, 88, 20, 190) if fx.decay else (255, 215, 90, 210)
            pygame.draw.rect(ov, edge_col,
                             pygame.Rect(4 + max(0, fill_w - 6), 4, edge_w, h))
        ov.set_clip(None)

        # 低血警示描边 / 满槽双层脉冲描边（外扩不超过 4px）
        if fx.kind == "hp" and 0.0 < ratio <= 0.30:
            hz = 5.0 if ratio <= 0.15 else 3.3
            wave = 0.5 + 0.5 * math.sin(2.0 * math.pi * hz * fx.clock)
            pygame.draw.rect(ov, (*GOLD, int(90 + 150 * wave)),
                             pygame.Rect(2, 2, w + 4, h + 4), 2)
        if fx.kind == "energy" and ratio >= 1.0 - 1e-6:
            wave = 0.5 + 0.5 * math.sin(2.0 * math.pi * 2.0 * fx.clock)
            pygame.draw.rect(ov, (*BAR_EN_FULL, int(110 + 130 * wave)),
                             pygame.Rect(2, 2, w + 4, h + 4), 2)
            pygame.draw.rect(ov, (*BAR_EN_FULL, int(60 + 90 * wave)),
                             pygame.Rect(0, 0, w + 8, h + 8), 1)
        surf.blit(ov, (shake_x - 4, y - 4))

        lab = self.font_s.render(label, True, WHITE)
        surf.blit(lab, (x + w + 10, y))

    def _draw_status(self, surf, text: str, color) -> None:
        """下沿唯一状态条：瞬态消息、满堂彩提示与 Boss 提示共用，无内容时不绘制。"""
        if not text:
            return
        lab = self.font_m.render(text, True, color)
        box_w = min(SCREEN_W - 48, lab.get_width() + 32)
        x = (SCREEN_W - box_w) // 2
        plate = pygame.Surface((box_w, 34), pygame.SRCALPHA)
        plate.fill((0, 0, 0, 170))
        pygame.draw.rect(plate, (*color[:3], 210), pygame.Rect(0, 0, box_w, 34), 1)
        surf.blit(plate, (x, HUD_STATUS_Y))
        surf.blit(lab, (x + (box_w - lab.get_width()) // 2, HUD_STATUS_Y + 5))

    # ------------------------------------------------------------------ 面板
    def draw_debug_panel(self, surf, lines: list[str], title: str = "运行诊断面板 (F1)") -> None:
        pad = 10
        # 宽度按最长一行自适应：手势调试行（后端 / 标签 / 被拒原因）比节拍统计长得多，
        # 固定 470 会把后半截截到面板外面去。
        widest = max((self.font_s.size(ln)[0] for ln in lines), default=0)
        w = max(470, min(SCREEN_W - 32, widest + pad * 2))
        h = 24 + len(lines) * 20
        x = 16
        y = SCREEN_H - h - 16 - HUD_STATUS_BAND_H   # 不占用下沿状态条
        panel = pygame.Surface((w, h), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 185))
        surf.blit(panel, (x, y))
        t = self.font_m.render(title, True, GOLD)
        surf.blit(t, (x + pad, y + 4))
        for i, ln in enumerate(lines):
            s = self.font_s.render(ln, True, WHITE)
            surf.blit(s, (x + pad, y + 26 + i * 20))
        # 记录本帧面板的实际范围：报告截图要按它裁局部图，位置随行数变化，
        # 外部不要再自己算一遍（算错了会把最后几行「被拒」裁掉）。
        self.debug_panel_rect = pygame.Rect(x, y, w, h)

    def draw_feel_panel(self, surf, rows: list[tuple[str, str]], selected: int) -> None:
        w = 430
        h = 30 + len(rows) * 22
        x = SCREEN_W - w - 16
        y = 140
        panel = pygame.Surface((w, h), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 190))
        surf.blit(panel, (x, y))
        t = self.font_m.render("手感参数面板  [↑↓ 选择  ←→ 调整]", True, GOLD)
        surf.blit(t, (x + 10, y + 6))
        for i, (name, val) in enumerate(rows):
            col = WHITE if i == selected else GREY
            mark = "▶" if i == selected else " "
            s = self.font_s.render(f"{mark} {name:<22} {val}", True, col)
            surf.blit(s, (x + 10, y + 32 + i * 22))

    def draw_center_text(self, surf, main: str, sub: str = "", color=WHITE) -> None:
        m = self.font_xl.render(main, True, color)
        surf.blit(m, (SCREEN_W // 2 - m.get_width() // 2, SCREEN_H // 2 - 60))
        if sub:
            s = self.font_m.render(sub, True, GREY)
            surf.blit(s, (SCREEN_W // 2 - s.get_width() // 2, SCREEN_H // 2 + 6))

    def draw_help(self, surf, lines: list[str]) -> None:
        for i, ln in enumerate(lines):
            s = self.font_s.render(ln, True, GREY)
            surf.blit(s, (16, 150 + i * 20))

    # ------------------------------------------------------------------ 主菜单
    def draw_menu(self, surf, index: int, items: list[str], t: float) -> None:
        """绘制主菜单：标题 + 竖向菜单项 + 鼓点呼吸的选框。

        index 为当前选中项；t 为运行时间（秒），用于动画相位。
        """
        # 背景：墨色打底，向中心轻微提亮，制造舞台聚焦感
        base = pygame.Surface((SCREEN_W, SCREEN_H))
        cx, cy = SCREEN_W // 2, SCREEN_H // 2
        for y in range(SCREEN_H):
            d = abs(y - cy) / cy
            col = self._lerp((24, 22, 26), (8, 8, 10), max(0.0, min(1.0, d)))
            pygame.draw.line(base, col, (0, y), (SCREEN_W, y))
        surf.blit(base, (0, 0))

        # 舞台地面：底部一条红金横带，作为标题与菜单的视觉落点
        pygame.draw.rect(surf, (40, 20, 22), pygame.Rect(0, int(SCREEN_H * 0.80), SCREEN_W, int(SCREEN_H * 0.20)))
        pygame.draw.rect(surf, RED, pygame.Rect(0, int(SCREEN_H * 0.80), SCREEN_W, 4))

        # 标题：优先用像素字图；缺图时回退到程序渲染文字
        sub = "· Project Drumbeat ·  潮汕英歌舞"
        title_bottom = 0
        title_img = self.assets.ui("title")
        if title_img is not None:
            # 缩放到合适尺寸（保持像素风格，最近邻放大）
            tw = int(title_img.get_width() * 1.7)
            th = int(title_img.get_height() * 1.7)
            title_img = self.assets.scaled(title_img, tw, th)
            ty = int(SCREEN_H * 0.10)
            surf.blit(title_img, (cx - title_img.get_width() // 2, ty))
            title_bottom = ty + title_img.get_height()
        else:
            title = "踏   鼓"
            for dy in range(2, 5):
                ts = self.font_xl.render(title, True, (40, 6, 10))
                surf.blit(ts, (cx - ts.get_width() // 2 + dy, int(SCREEN_H * 0.18) + dy))
            ts = self.font_xl.render(title, True, RED)
            surf.blit(ts, (cx - ts.get_width() // 2, int(SCREEN_H * 0.18)))
            title_bottom = int(SCREEN_H * 0.18) + ts.get_height()

        # 副标题（紧贴标题下方）
        sub_y = title_bottom + 4
        ss = self.font_s.render(sub, True, GOLD)
        surf.blit(ss, (cx - ss.get_width() // 2, sub_y))

        # 标题下装饰横线（红金双线）
        deco_w = 320
        deco_y = sub_y + ss.get_height() + 6
        pygame.draw.line(surf, GOLD, (cx - deco_w // 2, deco_y), (cx + deco_w // 2, deco_y), 2)
        pygame.draw.line(surf, RED, (cx - deco_w // 2, deco_y + 6), (cx + deco_w // 2, deco_y + 6), 2)

        # 菜单项：竖向排列，选中项金色放大 + 左侧鼓点呼吸标记
        start_y = int(SCREEN_H * 0.55)
        gap = 46
        for i, name in enumerate(items):
            y = start_y + i * gap
            sel = (i == index)
            font = self.font_l if sel else self.font_m
            color = GOLD if sel else WHITE
            # 选中的呼吸：随鼓点节奏轻微缩放（1.0 ~ 1.08）
            scale = 1.0 + 0.08 * (0.5 + 0.5 * math.sin(t * 2.0 * math.pi * 2.0)) if sel else 1.0
            lab = font.render(name, True, color)
            if scale != 1.0:
                lab = pygame.transform.smoothscale(
                    lab, (int(lab.get_width() * scale), int(lab.get_height() * scale)))
            surf.blit(lab, (cx - lab.get_width() // 2, y - lab.get_height() // 2))
            # 选中标记：左侧鼓槌小红点（呼吸）
            if sel:
                r = 7 + 3 * (0.5 + 0.5 * math.sin(t * 2.0 * math.pi * 2.0))
                pygame.draw.circle(surf, GOLD, (cx - lab.get_width() // 2 - 26, y), int(r))
                pygame.draw.circle(surf, RED, (cx - lab.get_width() // 2 - 26, y), int(r), 2)

        # 底部操作提示
        hint = self.font_s.render("↑↓ 选择     回车 确认     Esc 返回     关闭窗口退出游戏", True, GREY)
        surf.blit(hint, (cx - hint.get_width() // 2, SCREEN_H - 44))

    # ------------------------------------------------------------------ 按键示意图
    def draw_keycap(self, surf, label: str, x: int, y: int, scale: float = 1.0,
                    color=WHITE, pressed: bool = False) -> tuple[int, int]:
        """绘制一个像素风键帽，返回 (宽, 高)。

        label 为按键名（如 "A"、"空格"、"J"、"Shift"）；pressed 时键帽下沉、变亮。
        """
        font = self.font_m
        # 先算文字尺寸决定键帽大小
        txt = font.render(label, True, color)
        pad_x, pad_y = 14, 8
        w = txt.get_width() + pad_x * 2
        h = txt.get_height() + pad_y * 2
        # 像素块尺寸（越大越"像素"）
        px = 3

        # 立体：底部深色阴影 + 侧面，模拟键帽厚度
        side = 4 if pressed else 6
        # 侧面（深色）
        pygame.draw.rect(surf, (24, 24, 28),
                         pygame.Rect(x, y + side, w, h))
        # 顶面（主体）
        top_col = (70, 70, 78) if not pressed else (96, 96, 106)
        pygame.draw.rect(surf, top_col, pygame.Rect(x, y, w, h))
        # 顶面高光（上边缘提亮）
        pygame.draw.rect(surf, (120, 120, 132), pygame.Rect(x + 3, y + 3, w - 6, 3))
        # 描边
        pygame.draw.rect(surf, (12, 12, 14), pygame.Rect(x, y, w, h), 1)
        # 按键文字（居中）
        surf.blit(txt, (x + (w - txt.get_width()) // 2,
                        y + side // 2 + (h - txt.get_height()) // 2))
        return w, h + side

    def draw_key_row(self, surf, labels: list[str], x: int, y: int, gap: int = 8,
                     scale: float = 1.0) -> None:
        """水平排列一串键帽（用于按键示意图）。"""
        cx = x
        for lab in labels:
            w, _ = self.draw_keycap(surf, lab, cx, y, scale)
            cx += w + gap

    # ------------------------------------------------------------------ 跟拍引导
    def draw_beat_hint(self, surf, beat_pos: float, bpm: float) -> None:
        """下沿细条：显示本拍推进，并在下一拍到来前 120ms 起亮金闪烁。

        只在手势模式里显示（键盘模式保持「音频单通道」的原始设计）。
        刻意压到 6px 高、贴着下沿状态带，不侵入中央游玩区。
        """
        if bpm <= 0.0:
            return
        period = 60.0 / bpm
        frac = float(beat_pos) - math.floor(float(beat_pos))
        w, h = 260, 6
        x = (SCREEN_W - w) // 2
        y = SCREEN_H - 74
        # 底板：半透明深色，避免亮背景下看不清
        plate = pygame.Surface((w + 10, h + 10), pygame.SRCALPHA)
        plate.fill((10, 10, 12, 120))
        surf.blit(plate, (x - 5, y - 5))
        pygame.draw.rect(surf, (58, 54, 48), pygame.Rect(x, y, w, h))
        lead = min(0.45, 0.12 / period)          # 提前量占一拍的比例
        near = frac >= 1.0 - lead
        if near:
            # 临近拍点：金色闪烁，越接近越亮
            k = (frac - (1.0 - lead)) / max(1e-6, lead)
            glow = (239, int(159 + 60 * (1.0 - k)), int(39 + 60 * (1.0 - k)))
            width = w - int(w * k)               # 剩余待走的格子
            pygame.draw.rect(surf, glow, pygame.Rect(x + w - width, y, width, h))
            pygame.draw.rect(surf, (255, 236, 190), pygame.Rect(x, y - 2, w, 1))
        else:
            pygame.draw.rect(surf, (150, 126, 60), pygame.Rect(x, y, int(w * frac), h))
        # 每拍四分的位置刻度，帮玩家感知小节
        for i in range(1, 4):
            tx = x + w * i // 4
            pygame.draw.rect(surf, (24, 22, 20), pygame.Rect(tx, y, 1, h))
