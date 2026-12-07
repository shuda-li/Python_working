"""单帧推进：物理与判定、受伤、敌人落地与镜头更新。"""
from __future__ import annotations

from ..config import DATA
from ..motion import Rect
from ..view.theme import RED


class StepMixin:
    # ------------------------------------------------------------------ 步进
    def _step(self, dt: float, t: float) -> None:
        if self.hitstop_t > 0.0:
            self.hitstop_t = max(0.0, self.hitstop_t - dt)
            self.music.update(self.player.speed)
            return

        self.elapsed += dt
        p = self.player
        # 装备数值每帧刷新（last_stand 依赖实时血量），必须早于 p.step——
        # 否则这一帧的移速还是上一帧的装备状态。
        self._sync_loadout()
        # 节拍地形：时钟只认 MusicDirector 的拍位（不用 dt 累加），
        # 本帧的实体状态要先刷好，玩家才走在这一帧真实存在的平台上。
        self.level.update_beat(self.music.beat_pos, self.music.bpm)
        trap_events = self.level.update_traps(dt, p.aabb())   # 地刺伸缩 + 炸弹状态机
        held = self.inputs.frame.held
        dir_x = (1.0 if held.get("right") else 0.0) - (1.0 if held.get("left") else 0.0)
        jump = bool(held.get("jump"))
        if self._cinematic_lock > 0.0:
            # 演出期间玩家定住：镜头在首领身上，不接受移动输入
            self._cinematic_lock = max(0.0, self._cinematic_lock - dt)
            dir_x = 0.0
            jump = False
        p.step(dt, dir_x, jump, bool(held.get("down")), self.combat.busy,
               bool(held.get("up")))
        # 机关 / 弹跳鼓 / 锁门提示：都要在玩家位移之后结算
        self._gear_feedback(p, t)
        self._gear_hints(p, dt)
        # 分区推进：只在这里更新，敌人/炸弹的冻结与相机过门都以它为准
        self.level.update_zone(p.x)

        ev = self.combat.update(dt, p, self.level, t)
        if ev.get("judge") is not None:
            self.audio.schedule(t, self.bank.feedback[ev["judge"].grade], 0.9)
        if ev.get("hits"):
            self._hit_feedback(ev["hits"], t)
            self._apply_hit_perks(ev)
        elif ev.get("sfx") == "hit":
            self.audio.schedule(t, self.bank.feedback["hit"], 0.75)
        if ev.get("broken"):
            self._broken_feedback(ev["broken"], t)
        if ev.get("hitstop_ms"):
            self.hitstop_t = max(self.hitstop_t, self._jittered_hitstop(ev["hitstop_ms"]))

        for e in self.level.enemies:
            if not self.level.is_active(e):   # 非活动 zone 冻结：AI/计时器一起停
                continue
            e_ev = e.update(dt, p, t)
            if e_ev.get("hit_player"):
                self._hurt_player(e_ev["hit_player"], t, "受击")
            if e_ev.get("enemy_landed"):
                self._enemy_landed(e_ev["enemy_landed"], t)

        # 陷阱
        box = p.aabb()
        if self.level.spike_active:      # 刺收起时不造成伤害
            for hz in self.level.hazard_rects:
                if box.overlaps(hz):
                    self._hurt_player(15.0, t, "尖刺")
        for ev in trap_events:           # 炸弹：爆炸演出独立于命中；伤害沿远离炸弹方向击飞
            if ev["type"] == "bomb_explode":
                cfg = DATA.camera["explosion_shake"]
                self.renderer.cam.explosion_shake(
                    float(cfg["amp_px"]), float(cfg["dur_s"]), float(cfg["rot_deg"]),
                    float(cfg["freq_x"]), float(cfg["freq_y"]), float(cfg["freq_rot"]))
            elif ev["type"] == "bomb_blast":
                center_x = ev["rect"].x + ev["rect"].w / 2.0
                vx = 7.0 if p.x >= center_x else -7.0
                self._hurt_player(float(ev["damage"]), t, "炸弹", launch=(vx, 7.5))

        # Boss 触发与更新
        if not self.level.boss_engaged and p.x >= self.level.boss_trigger_x:
            if self.level.engage_boss():
                self._start_boss_entrance(t)
        boss = self.level.boss
        if boss is not None:
            # Boss 战不限制玩家活动范围：可在全地图自由移动
            b_ev = boss.update(dt, p, t)
            self._consume_boss_events(b_ev, t)
            # 爪击命中请求：用与 hud 一致的判定盒，复用现有事件反馈
            req = b_ev.get("melee_request")
            if req is not None:
                hb = Rect(req["box"].x + req["box"].w - req["reach"],
                          req["box"].y + req["low"], req["reach"], req["high"] - req["low"])
                if hb.overlaps(p.aabb()):
                    self._hurt_player(req["damage"], t, "魇爪")

        # 火球更新（落地优先于命中玩家，见 fireball.py）
        for fb in list(self.level.fireballs):
            f_ev = fb.update(dt, self.level, p, t)
            if f_ev.get("hit_player"):
                c = DATA.combat
                direction = 1.0 if fb.vx >= 0.0 else -1.0
                self._hurt_player(
                    f_ev["hit_player"], t, "焰弹",
                    launch=(direction * float(c["fireball_launch_vx"]),
                            float(c["fireball_launch_vy"])))
            if f_ev.get("graze"):
                self.energy.add_graze()
                self._say("擦弹 +5", 0.5)
                self._apply_graze_perk()
            if f_ev.get("hit_boss") and boss is not None and not boss.dead:
                dmg_ev = boss.take_damage(f_ev["hit_boss"], grade="perfect", source="reflect")
                self._consume_boss_events(dmg_ev, t)
                stun_s = float(f_ev.get("hit_boss_stun_s", 0.0))
                if stun_s > 0.0:
                    boss.stun(stun_s)
                self._hit_feedback([boss], t)
            if f_ev.get("consumed"):
                pass
        self.level.fireballs = [fb for fb in self.level.fireballs if fb.state != "dead"]

        # 鼓劲
        self.energy.add_run(dt, p.speed)
        self.energy.update(dt)

        # 音乐推进（板式由移速驱动；Boss 高潮段由事件请求极板）
        self.music.update(p.speed)
        if self._pending_boss_layer is not None:
            self.music.force_layer(self._pending_boss_layer)
            self._pending_boss_layer = None

        if p.dead:
            self._finish_run(cleared=False)
            self.state = "dead"
            self.death_t = 0.0
        elif (self.level.boss_engaged and boss is not None and boss.landed
              and p.x >= self.level.goal_x):
            # 两段式通关：Boss 已坠地熄灭，且玩家走到旗杆位置才胜利；
            # Boss 未击败时到达旗杆无任何效果
            self._finish_run(cleared=True)
            self.state = "cleared"

    # ------------------------------------------------------------------ 受击 / Boss 反馈
    def _hurt_player(self, amount: float, t: float, label: str,
                     launch: tuple[float, float] | None = None) -> None:
        """统一受击入口：扣血、击退、闪白、hitstop、受击加鼓劲。

        launch 非空时用给定的（水平、上抛）速度击飞，供火球命中使用。
        """
        p = self.player
        if not p.take_damage(float(amount)):
            return                      # 无敌 / 死亡：不扣血、不加鼓劲
        cfg = DATA.boss["combat"]
        if launch is not None:
            p.vx = float(launch[0])
            p.vy = max(p.vy, float(launch[1]))
            p.on_ground = False
            p.jumps_used = max(p.jumps_used, 1)
        else:
            p.vx += (-cfg["hurt_knockback"] if p.facing > 0 else cfg["hurt_knockback"])
        p.hurt_flash_t = float(cfg["hurt_flash_s"])
        self.hitstop_t = max(self.hitstop_t, float(cfg["hurt_hitstop_ms"]) / 1000.0)
        self.energy.add_hurt()
        self.audio.schedule(t, self.bank.feedback["hurt"], 0.8)
        self._say(label, 0.5, RED)

    def _enemy_landed(self, info: dict, t: float) -> None:
        """蹲姿挥槌击飞的小怪落地：全屏轻微震动 + 落地鼓点。伤害已在 Enemy 内结算。"""
        cfg = DATA.enemy
        self.renderer.cam.shake(float(cfg["land_shake_px"]), float(cfg["land_shake_s"]))
        try:
            self.audio.schedule(t, self.bank.samples["咚"], 0.7)
        except Exception:                      # pragma: no cover - 音频不可用时静默降级
            pass

    def _update_camera(self, dt: float = 0.0) -> None:
        """镜头：死区跟随；Boss 登场/战斗/处决按档位变焦，演出期间脚本接管焦点。"""
        cam = self.renderer.cam
        # 渲染帧也推进一次分区与节拍：截图/演出等不走 _step 的场合，
        # 镜头边界与平台显隐同样正确（否则截图会拍到「消失的踏板」）。
        self.level.update_zone(self.player.x)
        self.level.update_beat(self.music.beat_pos, self.music.bpm)
        self._sync_camera_zone()
        boss = self.level.boss
        ent = DATA.boss.get("entrance", {})
        z = DATA.camera["zoom"]
        cam.script_x = None
        cam.target_zoom = float(z["normal"])

        if boss is not None and getattr(boss, "entrance_state", "idle") == "running":
            push = float(ent.get("push_s", 0.75))
            hold = float(ent.get("hold_s", 1.05))
            focus = boss.x - float(ent.get("focus_lead", 2.2))
            cam.script_x = focus if float(boss.entrance_t) < push + hold else self.player.x
            cam.target_zoom = float(z["boss_entrance"])
        elif boss is not None and boss.dead:
            # 处决：坠全过程 + 落地后短暂停留推近，再自动回常规焦距
            after = float(z["execution_hold_after_land_s"])
            limit = float(DATA.boss["death_fx"].get("fall_max_s", 2.2)) + after
            if float(getattr(boss, "death_t", 0.0)) <= limit:
                cam.script_x = boss.x
                cam.target_zoom = float(z["boss_execution"])
        elif boss is not None and self.level.boss_engaged:
            cam.target_zoom = float(z["boss_combat"])

        cam.update(self.player, dt, self.level)
