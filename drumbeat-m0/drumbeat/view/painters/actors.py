"""角色绘制：玩家、攻击动画、突进残影、敌人与火球。"""
from __future__ import annotations

import pygame
from ...assets import FACING_DIRECT_STATES, LEFT_NATIVE_STATES
from ...config import DATA, FRAME_MS
from ..parallax import RUN_FRAME_COUNT, _ATK_RNG
from ..theme import DARK, DIM, GOLD, ORANGE, RED, WHITE


class ActorPainter:
    # ------------------------------------------------------------------ 角色
    def _blit_actor(self, surf: pygame.Surface, spr, x: int, y: int,
                    facing: int = 1, yscale: float = 1.0, tint=None) -> bool:
        """以「脚底中心」对齐绘制角色贴图；返回是否成功（False 表示缺图，需回退）。"""
        if spr is None:
            return False
        img = spr
        if yscale != 1.0:
            img = self.assets.scaled(img, img.get_width(), int(img.get_height() * yscale))
        if abs(self.cam.zoom - 1.0) > 1e-3:
            img = self.assets.scaled(img, max(1, int(img.get_width() * self.cam.zoom)),
                                     max(1, int(img.get_height() * self.cam.zoom)))
        if facing < 0:
            img = self.assets.flipped(img)
        if tint is not None:
            img = self.assets.tinted(img, tint)
        surf.blit(img, img.get_rect(midbottom=(x, y)))
        return True

    def begin_attack_anim(self) -> None:
        """每一刀开始时重抽一次表现速率（判定完全不受影响，见 feel_params.anim）。"""
        j = float(DATA.anim.get("atk_rate_jitter", 0.0))
        self._atk_rate = 1.0 if j <= 0.0 else 1.0 + _ATK_RNG.uniform(-j, j)

    def _attack_frame(self, combat) -> int:
        """按招式当前所处阶段与段内进度，取攻击素材的源帧号。

        三段独立采样：startup / active / recovery 各自用自己的帧区间，
        active 的起始帧就是命中帧，所以「画面砸中」与「判定生效」永远同一帧。
        """
        a = DATA.attacks.get(combat.attack_id or "")
        if not a:
            return 0
        anim = a.get("anim")
        if not anim:
            return 0
        s = float(a["startup_f"]) * FRAME_MS / 1000.0
        act_raw = a["active_f"]
        act = None if act_raw == "until_land" else float(act_raw) * FRAME_MS / 1000.0
        r = max(1e-6, float(a["recovery_f"]) * FRAME_MS / 1000.0)
        t = combat.t
        if t < s:
            lo, hi = anim["startup"]
            p = t / max(1e-6, s)
        elif act is None:
            if combat.land_t is None:
                lo, hi = anim["active"]
                p = 0.0
            else:
                lo, hi = anim["recovery"]
                p = (t - combat.land_t) / r
        elif t < s + act:
            lo, hi = anim["active"]
            p = (t - s) / max(1e-6, act)
        else:
            lo, hi = anim["recovery"]
            p = (t - s - act) / r
        p = min(1.0, max(0.0, p * self._atk_rate))
        return int(lo + round((hi - lo) * p))

    def _player_state(self, player, combat, dt: float = 0.0) -> tuple[str | None, int]:
        """返回（动作名, 帧号）；左右待机/下蹲帧自带朝向，不再叠加翻转。"""
        if player.dead:
            return "death", 0
        if combat.attack_id == "crouch_atk":
            # 3 帧按起手/命中/收招推进：crouch_atk_0/1/2
            p = combat.phase
            f = 0 if p == "startup" else (1 if p == "active" else 2)
            return "crouch_atk", f
        if combat.attack_id:
            return "atk", self._attack_frame(combat)
        if not player.on_ground:
            return "air", 0
        if player.sliding:
            return ("run_l" if player.facing < 0 else "run"), 0
        if getattr(player, "crouching", False):
            return ("crouch_l" if player.facing < 0 else "crouch"), 0
        self._anim_dist += abs(player.x - self._last_px)
        self._last_px = player.x
        if abs(player.vx) > 0.4:
            # 全新 24 帧顺序循环：按「移动距离」推进（脚步与位移绑定、不滑步），
            # 左右素材自带朝向，直接按 facing 选帧集、不做二次翻转。
            # 距离按一个完整循环取模，避免长时间奔跑后浮点累积漂移；
            # 用 round 而非截断，消除 0.3/0.3=0.9999 造成的重复帧/跳帧。
            dist = float(DATA.assist.get("run_frame_dist", 0.30))
            self._anim_dist %= dist * RUN_FRAME_COUNT
            frame = int(round(self._anim_dist / dist)) % RUN_FRAME_COUNT
            return ("run_l" if player.facing < 0 else "run"), frame
        # 静止待机：按朝向取左右素材，4 帧循环（每帧 0.16s）
        self._idle_t += max(0.0, dt)
        frame = int(self._idle_t / 0.16) % 4
        return ("idle_l" if player.facing < 0 else "idle"), frame

    def _draw_dash_trail(self, surf: pygame.Surface, player, x: int, y: int) -> None:
        """抢步闪行光轨：沿弹道反方向的渐隐残影，纯表现、基于 dash 计时。"""
        m = DATA.motion
        total = max(1e-6, float(m["dash_duration_ms"]) / 1000.0)
        prog = 1.0 - max(0.0, player.dash_t) / total     # 0→1
        f = 1 if player.facing > 0 else -1
        # 新跑帧自带左右朝向，按 facing 直接取帧集，残影不再二次翻转
        spr = self.assets.player("run_l" if player.facing < 0 else "run", 0)
        if spr is None:
            w = int(player.WIDTH * self.cam.ppu)
            h = int(player.STAND_H * self.cam.ppu)
        for i in range(1, 5):
            back = i * int(0.28 * self.cam.ppu)        # 身后每 11px 一段
            tx = x - f * back
            alpha = int(150 * (1.0 - i / 5.0) * (1.0 - 0.35 * prog))
            if alpha <= 0:
                continue
            if spr is not None:
                img = self.assets.tinted(spr, (60, 150, 190))
                img = self.assets.scaled(img, spr.get_width(), spr.get_height())
                img = img.copy()
                img.set_alpha(alpha)
                rect = img.get_rect(midbottom=(tx, y))
                surf.blit(img, rect)
            else:
                ghost = pygame.Surface((w, h), pygame.SRCALPHA)
                pygame.draw.rect(ghost, (120, 210, 240, alpha),
                                 pygame.Rect(0, 0, w, h), border_radius=4)
                surf.blit(ghost, (tx - w // 2, y - h))

    def _draw_player(self, surf: pygame.Surface, player, combat, debug: bool = False,
                     dt: float = 0.0) -> None:
        x, y = self.cam.to_screen(player.x, player.y)
        state, frame = self._player_state(player, combat, dt)
        spr = self.assets.player(state, frame) if state else None
        tint = (70, 55, 0) if player.invincible else None
        yscale = 0.55 if player.sliding else 1.0
        # idle/idle_l 等素材自带朝向，避免二次翻转；攻击素材原生朝左，
        # 朝右时才翻转；其余按 player.facing 翻转。
        if state in LEFT_NATIVE_STATES:
            draw_facing = -1 if player.facing > 0 else 1
        else:
            draw_facing = 1 if state in FACING_DIRECT_STATES else player.facing
        if player.dash_t > 0.0:
            self._draw_dash_trail(surf, player, x, y)
        if not self._blit_actor(surf, spr, x, y, draw_facing, yscale, tint):
            self._draw_player_fallback(surf, player)

        # 攻击判定框只在调试面板打开时绘制，常规游玩不叠加任何东西在角色上
        if debug and combat.attack_id and combat.phase in ("active", "startup"):
            box = combat.hitbox(player)
            bx, by = self.cam.to_screen(box.x, box.y + box.h)
            color = GOLD if combat.phase == "active" else DIM
            pygame.draw.rect(surf, color, pygame.Rect(bx, by, int(box.w * self.cam.ppu), int(box.h * self.cam.ppu)), 2)

    def _draw_player_fallback(self, surf: pygame.Surface, player) -> None:
        x, y = self.cam.to_screen(player.x, player.y + player.height)
        w = int(player.WIDTH * self.cam.ppu)
        h = int(player.height * self.cam.ppu)
        body = WHITE
        if player.invincible:
            body = (255, 230, 160) if int(player.invincible_t * 20) % 2 == 0 else WHITE
        pygame.draw.rect(surf, body, pygame.Rect(x - w // 2, y, w, h), border_radius=4)
        pygame.draw.rect(surf, DARK, pygame.Rect(x - w // 2, y, w, h), 2, border_radius=4)
        pygame.draw.rect(surf, RED, pygame.Rect(x - w // 2, y, w, int(h * 0.22)))
        f = 1 if player.facing > 0 else -1
        pygame.draw.circle(surf, GOLD, (x + f * int(w * 0.22), y + int(h * 0.38)), 3)

    def _draw_fireball(self, surf: pygame.Surface, fb) -> None:
        x, y = self.cam.to_screen(fb.x, fb.y)
        # 紧凑火球素材：去掉透明留白后按可见尺寸放大，普通 300px / 巨型 500px。
        # 素材亮头（顶部）朝 +x，按弹道角旋转，使「中心→顶部」连线指向目标。
        spr = self.assets.boss_fireball_tight(fb.frame)
        if spr is not None and spr.get_width() > 0 and spr.get_height() > 0:
            visible = max(1, int(fb.render_px * self.cam.zoom))
            scale = visible / max(spr.get_width(), spr.get_height())
            w = max(1, int(round(spr.get_width() * scale)))
            h = max(1, int(round(spr.get_height() * scale)))
            img = self.assets.scaled(spr, w, h)
            if fb.owner == "player":
                img = self.assets.tinted(img, (0, 70, 80))
            if fb.state == "dying":
                k = max(0.0, 1.0 - fb.die_t / 0.08)
                img = self.assets.scaled(img, max(1, int(w * k)), max(1, int(h * k)))
            img = self.assets.rotated(img, fb.angle_deg)
            surf.blit(img, img.get_rect(center=(x, y)))
            return
        # 缺图回退
        col = (90, 200, 210) if fb.owner == "player" else ORANGE
        base_r = max(6, int(fb.radius * self.cam.ppu))
        radius = base_r if fb.state != "dying" else max(2, int(base_r * max(0.0, 1.0 - fb.die_t / 0.08)))
        pygame.draw.circle(surf, col, (x, y), radius)
        pygame.draw.circle(surf, GOLD, (x, y), max(2, radius // 2))

    def _draw_enemy(self, surf: pygame.Surface, e) -> None:
        x, y = self.cam.to_screen(e.x, e.y)
        if e.dead:
            if e.death_t > 0.8:
                return
            self._blit_actor(surf, self.assets.enemy("defeat", int(e.death_t / 0.12)), x, y, e.facing)
            return

        state = {"patrol": "walk", "chase": "walk", "startup": "attack1", "active": "attack2",
                 "recovery": "attack1", "stun": "block", "launched": "attack2"}.get(e.state)
        tint = (255, 255, 255) if e.white_flash_t > 0 else (
            (140, 20, 20) if e.hit_flash_t > 0 else None)
        if not self._blit_actor(surf, self.assets.enemy(state) if state else None, x, y, e.facing, 1.0, tint):
            self._draw_enemy_fallback(surf, e)

        w = int(e.w * self.cam.ppu)
        # 血条
        bw = w + 12
        pygame.draw.rect(surf, (60, 20, 20), pygame.Rect(x - bw // 2, y - 160, bw, 5))
        pygame.draw.rect(surf, RED, pygame.Rect(x - bw // 2, y - 160, int(bw * e.hp / e.max_hp), 5))
        # 攻击前摇警示
        if e.state == "startup":
            prog = e.t / max(1e-6, e.startup_s)
            pygame.draw.rect(surf, ORANGE, pygame.Rect(x - 16, y - 186, int(32 * prog), 4))
            pygame.draw.circle(surf, ORANGE, (x, y - 196), 5)
        elif e.state == "active":
            hb = e.attack_hitbox()
            hx, hy = self.cam.to_screen(hb.x, hb.y + hb.h)
            pygame.draw.rect(surf, ORANGE, pygame.Rect(hx, hy, int(hb.w * self.cam.ppu), int(hb.h * self.cam.ppu)), 2)

    def _draw_enemy_fallback(self, surf: pygame.Surface, e) -> None:
        x, y = self.cam.to_screen(e.x, e.y + e.h)
        w = int(e.w * self.cam.ppu)
        h = int(e.h * self.cam.ppu)
        col = (255, 255, 255) if e.white_flash_t > 0 else (
            (200, 60, 60) if e.hit_flash_t > 0 else (168, 168, 172))
        if e.state == "stun":
            col = (120, 120, 200)
        pygame.draw.rect(surf, col, pygame.Rect(x - w // 2, y, w, h), border_radius=4)
        pygame.draw.rect(surf, DARK, pygame.Rect(x - w // 2, y, w, h), 2, border_radius=4)
