"""行装词条与拾取：命中/弹反/擦弹/突进触发效果与通关奖励。"""
from __future__ import annotations

from .. import profile as user_profile
from ..items import ITEMS
from ..view.theme import GOLD


class PerkMixin:
    # ------------------------------------------------------------------ 节奏特效
    def _perk_shock(self, knock: float, radius: float, t: float,
                    damage: float = 0.0, label: str = "") -> None:
        """共鸣 / 破阵共用的范围冲击。`damage=0` 时只击退不动血（共鸣的口径）。"""
        p = self.player
        touched = 0
        for e in self.level.hit_targets:
            if e.dead or abs(e.x - p.x) > radius:
                continue
            box = e.aabb()
            if box.y > p.y + p.height + 1.0:     # 高处的目标不参与，避免隔层命中
                continue
            if damage > 0.0:
                e.take_damage(damage, grade="perfect", source="perk")
            if knock > 0.0 and not e.dead and getattr(e, "knockbackable", False):
                e.launch(p.facing)
            touched += 1
        if touched:
            self.renderer.cam.shake(4.5, 0.16)
            self.hitstop_t = max(self.hitstop_t, 0.035)
            if label:
                self._say(label, 0.6, GOLD)

    def _apply_hit_perks(self, ev: dict) -> None:
        """on_hit / on_perfect。

        `combat.py` 只负责算判定与伤害，装备收益在这里落地——判定层不认识
        items，装备也改不动判定窗口（ADR-001 的边界）。
        """
        if not ev.get("hits"):
            return
        grade = self.combat.grade or "off"
        extra = self.loadout.perk("on_hit", {"grade": grade})
        if grade == "perfect":
            extra.update(self.loadout.perk("on_perfect", {"grade": grade}))
        if not extra:
            return
        if extra.get("keep_streak"):
            self.judgement.keep_off_streak = True
        if extra.get("bonus_energy"):
            self.energy.add_bonus(float(extra["bonus_energy"]))
        if extra.get("shock_knock"):
            self._perk_shock(float(extra["shock_knock"]),
                             float(extra.get("shock_radius", 3.0)),
                             self.audio.audio_time(), label="共鸣")

    def _apply_parry_perk(self, ev: dict) -> None:
        """on_parry：蓄势——弹反成功额外延长眩晕。"""
        extra = self.loadout.perk("on_parry", {"perfect": bool(ev.get("parry_perfect"))})
        if not extra.get("stun_bonus_s"):
            return
        target = ev.get("target")
        if target is None:
            return
        cur = float(getattr(target, "stun_t", 0.0))
        target.stun(cur + float(extra["stun_bonus_s"]))

    def _apply_graze_perk(self) -> None:
        """on_graze：贴刃——擦弹回血。"""
        extra = self.loadout.perk("on_graze", {})
        if not extra.get("heal"):
            return
        p = self.player
        before = p.hp
        p.hp = min(p.max_hp, p.hp + float(extra["heal"]))
        if p.hp > before + 1e-6:
            self._say(f"贴刃 +{p.hp - before:.0f}", 0.6, GOLD)

    def _apply_dash_perk(self) -> None:
        """on_dash_start：破阵——抢步起步的范围伤害。"""
        extra = self.loadout.perk("on_dash_start", {})
        if not extra.get("shock_damage"):
            return
        self._perk_shock(0.0, float(extra.get("shock_radius", 2.2)),
                         self.audio.audio_time(),
                         damage=float(extra["shock_damage"]), label="")

    def _grant_clear_reward(self) -> None:
        """通关必得一件（定案 #4）：按权重抽，第 6 箱保底出绝，入包并落档。"""
        pity = int(self.profile.get("chest_since_mythic", 0) or 0)
        try:
            item, rarity, counter = ITEMS.roll_drop(self._drop_rng, pity)
        except ValueError as exc:
            print(f"[warn] 掉落失败（不影响通关）：{exc}")
            return
        is_new = user_profile.add_item(self.profile, item.id)
        self.profile["chest_since_mythic"] = counter
        user_profile.save(self.profile)
        self._last_grant = {"item": item, "rarity": rarity, "is_new": is_new}
        self._push_pickup(item)
        self._say(f"获得{'新品 ' if is_new else ''}{item.name}", 1.8,
                  ITEMS.rarity_color(item.rarity))

    def _push_pickup(self, item, seconds: float = 1.4) -> None:
        self.pickup_cards.append({"item": item, "t": float(seconds), "t0": float(seconds)})
        del self.pickup_cards[:-4]      # 最多同时挂 4 张，避免刷屏叠字

    def _update_pickup_cards(self, dt: float) -> None:
        for c in self.pickup_cards:
            c["t"] = max(0.0, c["t"] - dt)
        self.pickup_cards = [c for c in self.pickup_cards if c["t"] > 0.0]
