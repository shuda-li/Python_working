"""手感调节：参数表构建、读写与面板按键。"""
from __future__ import annotations

import pygame
from ..config import DATA
from .feel_param import FeelParam


class FeelMixin:
    # ------------------------------------------------------------------ 手感参数
    def _build_feel_params(self) -> list[FeelParam]:
        m = DATA.motion
        a = DATA.assist
        j = DATA.judgement
        c = DATA.combat

        def rejump() -> None:
            self.player.gravity, self.player.jump_v = DATA.jump_physics()

        def sync_judge() -> None:
            self.judgement.perfect_ms = float(j["perfect_ms"])
            self.judgement.good_ms = float(j["good_ms"])

        def num(d: dict, key: str, step: float, after=None, floor: float = 0.0):
            def f(delta: float) -> None:
                d[key] = max(floor, d[key] + delta * step)
                if after is not None:
                    after()
            return f

        def set_anchor(delta: float) -> None:
            opts = j["anchor_options"]
            i = opts.index(j["anchor"]) if j["anchor"] in opts else 0
            i = (i + (1 if delta > 0 else -1)) % len(opts)
            j["anchor"] = opts[i]
            self.judgement.set_anchor(opts[i])

        return [
            FeelParam("最大移速 (单位/秒)", lambda: m["max_speed"], num(m, "max_speed", 0.5, rejump), 1),
            FeelParam("加速度 (单位/秒²)", lambda: m["acceleration_per_s2"], num(m, "acceleration_per_s2", 2.0), 1),
            FeelParam("摩擦力 (单位/秒²)", lambda: m["friction_per_s2"], num(m, "friction_per_s2", 2.0), 1),
            FeelParam("跳跃高度 (单位)", lambda: m["jump_height_units"], num(m, "jump_height_units", 0.2, rejump, floor=0.5), 1),
            FeelParam("滞空时间 (ms)", lambda: m["air_time_ms"], num(m, "air_time_ms", 20.0, rejump, floor=100.0), 1, "{:.0f}"),
            FeelParam("抢步速度 (单位/秒)", lambda: m["dash_speed"], num(m, "dash_speed", 1.0), 1),
            FeelParam("抢步无敌 (ms)", lambda: m["dash_invincible_ms"], num(m, "dash_invincible_ms", 20.0), 1, "{:.0f}"),
            FeelParam("起跳缓冲 (ms)", lambda: a["jump_buffer_ms"], num(a, "jump_buffer_ms", 20.0), 1, "{:.0f}"),
            FeelParam("土狼时间 (ms)", lambda: a["coyote_ms"], num(a, "coyote_ms", 20.0), 1, "{:.0f}"),
            FeelParam("命中停顿上限 (ms)", lambda: a["hitstop_max_ms"], num(a, "hitstop_max_ms", 10.0), 1, "{:.0f}"),
            FeelParam("对击窗口 (ms)", lambda: c["parry_window_ms"], num(c, "parry_window_ms", 10.0), 1, "{:.0f}"),
            FeelParam("完美合拍窗口 (ms)", lambda: j["perfect_ms"], num(j, "perfect_ms", 5.0, sync_judge), 1, "{:.0f}"),
            FeelParam("合拍窗口 (ms)", lambda: j["good_ms"], num(j, "good_ms", 5.0, sync_judge), 1, "{:.0f}"),
            FeelParam("判定锚点", lambda: j["anchor"], set_anchor, 1),
            FeelParam("用户校准偏移 (ms)", lambda: j["user_offset_ms"], self._set_offset, 5, "{:.0f}"),
        ]

    def _set_offset(self, delta: float) -> None:
        v = max(-150.0, min(150.0, float(DATA.judgement["user_offset_ms"]) + delta * 5))
        DATA.judgement["user_offset_ms"] = v
        self.judgement.set_offset_ms(v)

    def _sync_params_from_data(self) -> None:
        self.judgement.perfect_ms = float(DATA.judgement["perfect_ms"])
        self.judgement.good_ms = float(DATA.judgement["good_ms"])
        self.judgement.anchor = DATA.judgement["anchor"]
        self.player.gravity, self.player.jump_v = DATA.jump_physics()

    def _feel_keys(self) -> None:
        keys = pygame.key.get_pressed()
        if self._key_edge(pygame.K_UP):
            self.feel_sel = (self.feel_sel - 1) % len(self.feel_params)
        if self._key_edge(pygame.K_DOWN):
            self.feel_sel = (self.feel_sel + 1) % len(self.feel_params)
        if self._key_edge(pygame.K_LEFT):
            self.feel_params[self.feel_sel].setter(-1)
        if self._key_edge(pygame.K_RIGHT):
            self.feel_params[self.feel_sel].setter(1)
        if self._key_edge(pygame.K_o):
            self._sync_params_from_data()
