"""Boss 流程：事件消费、入场、落地与镜头分区。"""
from __future__ import annotations

from ..config import DATA
from ..view.theme import ORANGE, RED, WHITE


class BossFlowMixin:
    def _consume_boss_events(self, ev: dict, t: float) -> None:
        if not ev:
            return
        if ev.get("spawn_fireballs"):
            for spec in ev["spawn_fireballs"]:
                self.level.spawn_fireball(spec)
        if ev.get("dim_start"):
            self._say("灯笼魇 · 焰息", 0.8, ORANGE)
        if ev.get("boss_down"):
            self._say("灯火已熄", 2.0)
            self.audio.schedule(t, self.bank.feedback["parry"], 0.9)
        if ev.get("shield_break"):
            stun = float(DATA.boss["shield"]["break_stun_s"])
            self._say(f"护盾击破！灯笼魇眩晕 {stun:.0f} 秒", 2.0, WHITE)
        if ev.get("shield_restored"):
            self._say("灯笼魇 · 护盾重燃", 1.2, WHITE)
        elif ev.get("shield_hit") and ev.get("boss_damage"):
            self._say("白灯护体", 0.4, WHITE)
        elif ev.get("boss_damage") and ev.get("guarded"):
            self._say("灯火护体 · 待其虚弱", 0.6, ORANGE)
        if ev.get("hunter_cast"):
            self._say("灯笼魇 · 狂焰锁定！", 1.0, RED)
        if ev.get("dim_full"):
            self._pending_boss_layer = "extreme"
        if ev.get("boss_landed"):
            self._boss_landed(t)
        if ev.get("entrance_done"):
            self._say("灯笼魇 · 现阵", 1.4, RED)

    # ------------------------------------------------------------------ 登场演出
    def _start_boss_entrance(self, t: float) -> None:
        """首领登场演出：镜头推进 + 灯笼逐段点亮 + 专属战鼓 intro。

        演出期间玩家输入锁定，首领无敌且不行动；镜头由脚本接管。
        """
        boss = self.level.boss
        if boss is None:
            return
        ent = DATA.boss.get("entrance", {})
        boss.begin_entrance()
        self._cinematic_lock = (float(ent.get("push_s", 0.75))
                                + float(ent.get("hold_s", 1.05)))
        self._say("灯笼魇 · 现阵", 1.8, RED)
        for d in ent.get("drum", []):
            sample = self.bank.samples.get(str(d.get("sample", "咚")))
            if sample is None:
                continue
            try:
                self.audio.schedule(t + float(d.get("t", 0.0)), sample,
                                    float(d.get("gain", 0.9)))
            except Exception:              # pragma: no cover - 音频不可用时静默降级
                pass

    def _boss_landed(self, t: float) -> None:
        """首领坠地：全画面轻微震动 0.5 秒 + 地面尘土 + 闷响。"""
        fx = DATA.boss.get("death_fx", {})
        self.renderer.cam.shake(float(fx.get("shake_px", 7.0)), float(fx.get("shake_s", 0.5)),
                                float(DATA.camera["shake"]["land_rot_deg"]))
        boss = self.level.boss
        if boss is not None:
            self.renderer.spawn_impact(boss.x, self.level.ground_top_at(boss.x))
        try:
            self.audio.schedule(t, self.bank.samples["咚"], 1.0)
        except Exception:                      # pragma: no cover - 音频不可用时静默降级
            pass
        self._say("灯笼魇 · 倒地", 1.4)

    def _sync_camera_zone(self) -> None:
        """过门：相机边界在 zone_blend_s 内插值到新分区，并给一次轻震作为穿过感。"""
        zid = self.level.current_zone_id
        if zid == self._cam_zone_id:
            return
        prev, self._cam_zone_id = self._cam_zone_id, zid
        zone = self.level.current_zone
        if zone is None:
            return
        cam = self.renderer.cam
        cam.set_zone_bounds(zone.cam_x, zone.cam_w)
        if not prev:                      # 开局/切关：只切边界，不播过门反馈
            return
        gate = self.level.gate_between(prev, zid) or self.level.gate_between(zid, prev)
        if gate is not None and gate.kind == "walk":
            cam.shake(float(DATA.camera.get("zone_shake_px", 2.0)),
                      float(DATA.camera.get("zone_shake_s", 0.15)))
        self._say(zone.name or zid, 1.0)
