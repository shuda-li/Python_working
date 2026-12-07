"""摄像机：跟随、边界、动态变焦与震屏。"""
from __future__ import annotations

import math
from ..config import PIXELS_PER_UNIT as BASE_PPU
from ..config import DATA, SCREEN_W
from .theme import GROUND_SCREEN_Y


class Camera:
    """镜头：死区跟随 + 指数阻尼 + 朝向前瞻 + 边界钳制 + 动态变焦。

    世界坐标 → 屏幕坐标只经由 `to_screen()` / `ppu`，因此变焦时地形、角色、
    火球与视差层一起缩放；HUD 走另一套屏幕坐标，完全不随镜头变化。
    """

    def __init__(self) -> None:
        self.x = 0.0
        self.zoom = 1.0
        self.target_zoom = 1.0
        self.world_min_x = -4.0
        self.world_max_x = 64.0
        self.shake_t = 0.0          # 剩余震动时长
        self.shake_dur = 0.0        # 本次震动的总时长
        self.shake_amp = 0.0        # 震动幅度（像素）
        self.shake_rot = 0.0        # 微旋转幅度（度）
        self.shake_clock = 0.0      # 震动计时（决定抖动相位）
        # 爆炸专用频率：None 表示沿用 camera.json 的全局 shake 频率；
        # 由 explosion_shake() 写入，clear_shake() 复位。
        self.shake_freq_x: float | None = None
        self.shake_freq_y: float | None = None
        self.shake_freq_rot: float | None = None
        self.script_x: float | None = None   # 脚本镜头位置（演出用；None = 跟随玩家）
        # 分区相机边界：过门时在 zone_blend_s 内从旧边界插值到新边界，避免硬跳
        self.bounds_from: tuple[float, float] | None = None
        self.bounds_to: tuple[float, float] | None = None
        self.bounds_t = 0.0
        self.bounds_dur = 0.0

    @property
    def ppu(self) -> float:
        """当前每世界单位对应的屏幕像素数（变焦后的有效值）。"""
        return BASE_PPU * self.zoom

    def set_bounds(self, level) -> None:
        """用关卡实心地形范围锁定镜头，避免贴墙走时露出地图外的黑底。

        v2 关卡（有 zones）改为取当前 zone 的 cam_bounds，并立即生效（不做插值），
        用于开局 / 重开 / 切关这类「镜头本来就要重置」的场合。
        """
        if getattr(level, "has_zones", False) and getattr(level, "current_zone", None):
            z = level.current_zone
            self.world_min_x = float(z.cam_x)
            self.world_max_x = float(z.cam_x + z.cam_w)
            self.bounds_from = None
            self.bounds_to = None
            return
        solids = list(getattr(level, "ground_rects", ()) or ())
        if not solids:
            return
        self.world_min_x = min(float(s.x) for s in solids)
        self.world_max_x = max(float(s.x + s.w) for s in solids)

    def set_zone_bounds(self, x: float, w: float, dur: float | None = None) -> None:
        """切换到新 zone 的相机边界，在 dur 秒内平滑过渡。"""
        if dur is None:
            dur = float(DATA.camera.get("zone_blend_s", 0.2))
        lo, hi = float(x), float(x) + float(w)
        if abs(lo - self.world_min_x) < 1e-6 and abs(hi - self.world_max_x) < 1e-6:
            return
        self.bounds_from = (self.world_min_x, self.world_max_x)
        self.bounds_to = (lo, hi)
        self.bounds_t = 0.0
        self.bounds_dur = max(0.0, float(dur))

    def _advance_bounds(self, dt: float) -> None:
        if self.bounds_to is None:
            return
        self.bounds_t += max(0.0, float(dt))
        k = 1.0 if self.bounds_dur <= 1e-6 else min(1.0, self.bounds_t / self.bounds_dur)
        e = k * k * (3.0 - 2.0 * k)          # smoothstep：起止都无速度突变
        a = self.bounds_from or self.bounds_to
        self.world_min_x = a[0] + (self.bounds_to[0] - a[0]) * e
        self.world_max_x = a[1] + (self.bounds_to[1] - a[1]) * e
        if k >= 1.0:
            self.world_min_x, self.world_max_x = self.bounds_to
            self.bounds_from = None
            self.bounds_to = None

    def _clamp_x(self, x: float) -> float:
        half = SCREEN_W / (2.0 * max(1e-3, self.ppu))
        lo = self.world_min_x + half
        hi = self.world_max_x - half
        if hi <= lo:                       # 地图比视野还窄：居中显示
            return (self.world_min_x + self.world_max_x) * 0.5
        return max(lo, min(hi, x))

    def update(self, player, dt: float = 0.0, level=None) -> None:
        """推进一步。第二参兼容旧调用（旧版传 lookahead ratio，0 时静止）。"""
        cfg = DATA.camera
        dt = max(0.0, min(0.1, float(dt)))
        tau_z = max(1e-3, float(cfg["zoom_tau_s"]))
        self.zoom += (self.target_zoom - self.zoom) * (1.0 - math.exp(-dt / tau_z))
        if level is not None:
            # 分区关卡由 app 在过门时调用 set_zone_bounds，这里不再每帧重置
            if not getattr(level, "has_zones", False):
                self.set_bounds(level)
        self._advance_bounds(dt)
        self.x = self._clamp_x(self.x)
        if dt <= 0.0:
            return

        if self.script_x is not None:
            target = float(self.script_x)
            tau = max(1e-3, float(cfg["script_tau_s"]))
        else:
            s = self.ppu
            dead_w = float(cfg["dead_zone_px"]["w"])
            look = float(cfg["look_ahead_px"]) * (1.0 if player.facing >= 0 else -1.0)
            # 镜头中心提前到角色前方 → 角色落在画面中心「后方」，前方留出视野
            center = SCREEN_W / 2.0 - look
            sx = (float(player.x) - self.x) * s + SCREEN_W / 2.0
            left, right = center - dead_w / 2.0, center + dead_w / 2.0
            target = self.x                        # 在死区内：背景不动
            if sx > right:
                target = float(player.x) - (right - SCREEN_W / 2.0) / s
            elif sx < left:
                target = float(player.x) - (left - SCREEN_W / 2.0) / s
            tau = max(1e-3, float(cfg["follow_tau_s"]))

        target = self._clamp_x(target)
        self.x += (target - self.x) * (1.0 - math.exp(-dt / tau))
        self.x = self._clamp_x(self.x)

    def to_screen(self, wx: float, wy: float) -> tuple[int, int]:
        s = self.ppu
        return int((wx - self.x) * s + SCREEN_W / 2), int(GROUND_SCREEN_Y - wy * s)

    # ------------------------------------------------------------------ 震动
    def shake(self, amp_px: float, dur_s: float, rot_deg: float = 0.0) -> None:
        """强触发（首领坠地）：取较强值，不叠加，避免连续触发无限放大。"""
        self.shake_amp = max(self.shake_amp, float(amp_px))
        self.shake_rot = max(self.shake_rot, abs(float(rot_deg)))
        self.shake_dur = max(self.shake_dur, float(dur_s))
        self.shake_t = max(self.shake_t, float(dur_s))
        self.shake_clock = 0.0

    def add_shake(self, amp_px: float, dur_s: float, rot_deg: float = 0.0) -> None:
        """命中叠加：连续命中时震动值累加（有上限），让连段更有冲击。"""
        cfg = DATA.camera["shake"]
        self.shake_amp = min(float(cfg["max_amp_px"]),
                             self.shake_amp + float(amp_px))
        self.shake_rot = min(float(cfg["max_rot_deg"]),
                             self.shake_rot + abs(float(rot_deg)))
        self.shake_dur = max(self.shake_dur, float(dur_s))
        self.shake_t = max(self.shake_t, float(dur_s))
        self.shake_clock = 0.0

    def explosion_shake(self, amp_px: float, dur_s: float, rot_deg: float,
                        freq_x: float, freq_y: float, freq_rot: float) -> None:
        """炸弹爆炸专用震动：幅度、时长、三轴频率全部由调用方（配置）指定。

        与 shake() 的区别：覆盖本次三轴频率，令爆炸抖动明显区别于普通受击；
        参数校验保证 0 时长或 0 幅度不会残留半截状态。
        """
        amp = max(0.0, float(amp_px))
        dur = max(0.0, float(dur_s))
        if amp <= 0.0 or dur <= 0.0:
            self.clear_shake()
            return
        self.shake_amp = max(self.shake_amp, amp)
        self.shake_rot = max(self.shake_rot, abs(float(rot_deg)))
        self.shake_dur = max(self.shake_dur, dur)
        self.shake_t = max(self.shake_t, dur)
        self.shake_clock = 0.0
        self.shake_freq_x = max(0.0, float(freq_x))
        self.shake_freq_y = max(0.0, float(freq_y))
        self.shake_freq_rot = max(0.0, float(freq_rot))

    def clear_shake(self) -> None:
        """立即停止震动并归零回正（重开局、震动结束时调用）。"""
        self.shake_t = 0.0
        self.shake_dur = 0.0
        self.shake_amp = 0.0
        self.shake_rot = 0.0
        self.shake_clock = 0.0
        self.shake_freq_x = None
        self.shake_freq_y = None
        self.shake_freq_rot = None

    def tick(self, dt: float) -> None:
        """推进震动计时；结束后清零，保证画面回到原始角度与位置。"""
        if self.shake_t <= 0.0:
            return
        self.shake_t = max(0.0, self.shake_t - float(dt))
        self.shake_clock += float(dt)
        if self.shake_t <= 0.0:
            self.clear_shake()

    def shake_offset(self) -> tuple[float, float, float] | None:
        """当前 (dx, dy, 旋转角度°)；未震动返回 None，渲染层直接走原样。"""
        if self.shake_t <= 0.0 or self.shake_amp <= 0.0:
            return None
        cfg = DATA.camera["shake"]
        k = self.shake_t / max(1e-6, self.shake_dur)
        k2 = k * k                         # 平方衰减：起手最猛，迅速收住
        amp = self.shake_amp * k2
        t = self.shake_clock
        # 爆炸震动带独立频率；其余震动沿用全局配置（对现有调用零影响）
        fx = self.shake_freq_x if self.shake_freq_x is not None else float(cfg["freq_x"])
        fy = self.shake_freq_y if self.shake_freq_y is not None else float(cfg["freq_y"])
        fr = self.shake_freq_rot if self.shake_freq_rot is not None else float(cfg["freq_rot"])
        dx = amp * math.sin(t * 2.0 * math.pi * fx)
        dy = amp * 0.55 * math.sin(t * 2.0 * math.pi * fy + 1.2)
        rot = self.shake_rot * k2 * math.sin(t * 2.0 * math.pi * fr + 0.7)
        return (dx, dy, rot)
