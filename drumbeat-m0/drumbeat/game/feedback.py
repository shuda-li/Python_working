"""反馈：提示语、命中/装备/破墙反馈、顿帧与事件消费。"""
from __future__ import annotations

import random
from ..config import DATA
from ..view.theme import GOLD, ORANGE, WHITE


class FeedbackMixin:
    def _say(self, text: str, seconds: float, color=GOLD) -> None:
        """设置下沿状态条的瞬态消息；同帧后来者覆盖前者。"""
        self.message = text
        self.message_t = max(0.0, float(seconds))
        self.message_color = color

    def _hit_feedback(self, hits, t: float) -> None:
        """命中反馈：轻微击退 + 叠加震动 + 每次随机 ±10% 变速变调的打击音。"""
        if not hits:
            return
        for target in hits:
            if hasattr(target, "nudge"):
                target.nudge(self.player.facing, 0.3)
        cfg = DATA.camera["shake"]
        self.renderer.cam.add_shake(float(cfg["hit_amp_px"]), float(cfg["hit_dur_s"]),
                                    float(cfg["hit_rot_deg"]))
        spread = float(DATA.camera["sfx"]["hit_pitch_range"])
        rate = 1.0 + random.uniform(-spread, spread)
        self.audio.schedule(t, self.bank.feedback["hit"], 0.8, rate=rate)

    def _gear_feedback(self, p, t: float) -> None:
        """弹跳鼓 / 机关 / 锁门 / 破墙的即时反馈。

        集中在一处，因为它们的触发源分属 motion、level 与 combat 三个模块，
        分散写会变成「有的有反馈有的没有」。
        """
        pad = getattr(p, "bounce_pad", None)
        if pad is not None:
            p.bounce_pad = None
            sample = self.bank.samples.get("咚")
            if sample is not None:
                try:
                    self.audio.schedule(t, sample, 1.0)
                except Exception:          # pragma: no cover - 音频不可用时静默降级
                    pass
            self.renderer.cam.shake(2.0, 0.10)

        for sid in self.level.update_switches(p.aabb()):
            sw = self.level.switches.get(sid)
            self._say("机关启动", 0.9, GOLD)
            self.renderer.cam.shake(1.6, 0.12)
            if sw is not None:
                self.renderer.spawn_impact(sw.cx, sw.cy, 0.7)

    def _gear_hints(self, p, dt: float) -> None:
        """贴到锁门 / 可破坏墙时给一次文字提示。

        没有提示时玩家会以为是自己走错了路，而不是「缺个条件」。
        """
        self.gear_hint_cd = max(0.0, self.gear_hint_cd - dt)
        if self.gear_hint_cd > 0.0:
            return
        g = self.level.locked_gate_at(p.aabb())
        if g is not None:
            self._say("鼓锁未开 · 先按机关", 1.1, ORANGE)
            self.gear_hint_cd = 2.5
            return
        if not self._wall_hinted:
            for b in getattr(self.level, "breakables", ()):
                if b.broken:
                    continue
                if abs(p.x - (b.rect.x + b.rect.w / 2.0)) < 2.5:
                    self._say("鼓石墙 · 出槌可碎", 1.4, ORANGE)
                    self._wall_hinted = True
                    self.gear_hint_cd = 2.5
                    return

    def _broken_feedback(self, walls, t: float) -> None:
        """墙体破开：石屑 + 震动 + 一次打击音。"""
        if not walls:
            return
        for w in walls:
            self.renderer.spawn_impact(w.rect.x + w.rect.w / 2.0,
                                       w.rect.y + w.rect.h * 0.5, 1.4)
        self.renderer.cam.shake(4.0, 0.16)
        self._say("石墙破开", 0.8, ORANGE)
        self.audio.schedule(t, self.bank.feedback["hit"], 0.9)

    def _jittered_hitstop(self, ms: float) -> float:
        """命中顿帧时长 ±jitter（秒）。

        只影响画面停顿的长短：`_step` 在顿帧期间整帧 return、`elapsed` 不前进，
        判定用的是音频时间戳，所以这里怎么抖都不会改变判定档位或通关计时。
        """
        j = float(DATA.anim.get("hitstop_jitter_ms", 0.0))
        if j > 0.0:
            ms += random.uniform(-j, j)
        return max(0.0, ms) / 1000.0

    def _consume_events(self, ev: dict) -> None:
        if not ev:
            return
        if ev.get("judge") is not None:
            # 合拍结果只走音频反馈，不再弹出等级文字或闪烁判定圈
            self.audio.schedule(self.audio.audio_time(), self.bank.feedback[ev["judge"].grade], 0.9)
        if ev.get("parry"):
            self._say("合拍弹反！" if ev.get("parry_perfect") else "对击！", 0.9)
            self.audio.schedule(self.audio.audio_time(), self.bank.feedback["parry"], 0.9)
            self._apply_parry_perk(ev)
        if ev.get("parry_fail"):
            self._say("对击过早", 0.7, ORANGE)
            self.audio.schedule(self.audio.audio_time(), self.bank.feedback["off"], 0.7)
        if ev.get("reflect"):
            grade = ev["judge"].grade
            self._say({"perfect": "完美反弹！", "good": "火球反弹！", "off": "勉强拨开"}[grade], 0.9)
        if ev.get("hits") and not ev.get("parry"):
            self._hit_feedback(ev["hits"], self.audio.audio_time())
        elif ev.get("sfx") == "hit" and not ev.get("parry"):
            spread = float(DATA.camera["sfx"]["hit_pitch_range"])
            self.audio.schedule(self.audio.audio_time(), self.bank.feedback["hit"], 0.8,
                                rate=1.0 + random.uniform(-spread, spread))
        if ev.get("finisher"):
            self._say("满堂彩！", 1.5)
        if ev.get("hitstop_ms"):
            self.hitstop_t = max(self.hitstop_t, float(ev["hitstop_ms"]) / 1000.0)

    def _status_line(self) -> tuple[str, tuple[int, int, int]]:
        """下沿状态条内容：瞬态消息 > 满堂彩就绪 > Boss 破灯提示。"""
        if self.message_t > 0.0:
            return self.message, self.message_color
        if self.energy.can_finish(self.judgement.streak):
            return "满堂彩就绪 — 按 F", GOLD
        boss = self.level.boss
        if boss is not None and not boss.dead:
            if not boss.shield_broken:
                return "白灯护体 — 先破护盾", WHITE
            if boss.vulnerable:
                return "破灯时机！全力出槌", GOLD
            return "灯火护体 — 待其虚弱", ORANGE
        return "", GOLD

    def _update_message(self, dt: float) -> None:
        if self.message_t > 0.0:
            self.message_t = max(0.0, self.message_t - dt)
