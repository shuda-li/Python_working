"""整帧绘制：场景与界面合成、调试信息与日志导出。"""
from __future__ import annotations

import csv
import os
import pygame
from .. import records as run_records
from ..config import DATA, SCREEN_H, SCREEN_W, app_dir
from ..items import ITEMS
from ..view.theme import GOLD, GREY, RED
from .constants import MENU_ITEMS


class RenderMixin:
    # ------------------------------------------------------------------ 渲染
    def _render(self, t: float, dt: float = 0.0) -> None:
        s = self.screen
        if self.state == "menu":
            if self.show_level_menu:
                self._render_level_menu(s)
            elif self.show_records_menu:
                self._render_records_menu(s)
            elif self.show_char_menu:
                self._render_char_menu(s)
            elif self.show_loadout_menu:
                self._render_loadout_menu(s)
            elif self.show_help_menu:
                self._render_help_menu(s)
            else:
                self.renderer.draw_menu(s, self.menu_index, list(MENU_ITEMS), self.menu_t)
            return
        self._update_camera(dt)
        self.renderer.cam.tick(dt)
        # 世界层单独渲染到缓冲；震动/旋转只作用于这块缓冲，
        # HUD、菜单与调试面板直接画到屏幕，永不跟随镜头抖动。
        if self._shake_buf is None:
            self._shake_buf = pygame.Surface((SCREEN_W, SCREEN_H))
        world = self._shake_buf
        target = s
        boss = self.level.boss
        ultimate = boss.ultimate_dim if boss is not None and not boss.dead else 0.0
        self.renderer.draw_world(world, self.level, self.player, self.combat,
                                 ultimate_dim=ultimate, debug=self.show_debug, dt=dt)
        # 先贴世界，再画 HUD：两者分离，震动不会波及任何界面元素
        offset = self.renderer.cam.shake_offset()
        s.fill((16, 14, 18))
        if offset is None:
            s.blit(world, (0, 0))
        else:
            dx, dy, rot = offset
            if abs(rot) < 0.01:
                s.blit(world, (int(round(dx)), int(round(dy))))
            else:
                over = float(DATA.camera["shake"]["overscan"])
                ww, hh = int(SCREEN_W * over), int(SCREEN_H * over)
                tilted = pygame.transform.rotate(world, rot)
                tilted = pygame.transform.smoothscale(tilted, (ww, hh))
                s.blit(tilted, ((SCREEN_W - ww) // 2 + int(round(dx)),
                                (SCREEN_H - hh) // 2 + int(round(dy))))
        status, status_color = self._status_line()
        self.renderer.draw_hud(target, self.player, self.energy, self.combat, self.elapsed, self.level,
                               streak=self.judgement.streak, status=status, status_color=status_color,
                               dt=dt)

        if self.state == "dead":
            extra = "本局已记入未通关记录" if self._last_record else ""
            self.renderer.draw_center_text(
                target, "落阵",
                "1.5 秒后自动重开（按 R 立即重开；Esc 返回菜单）" + (" · " + extra if extra else ""),
                RED)
        elif self.state == "cleared":
            st = self.judgement.stats()
            self.renderer.draw_center_text(target, "收阵", "", GOLD)
            rank_txt = ""
            if self._last_record is not None:
                md = run_records.medal(self._last_rank)
                rank_txt = (f"本局 {md}牌第 {self._last_rank} 名" if md
                            else "本局已记入通关记录")
            best = run_records.personal_best(self.record_rows, self._last_record.get("level_id")
                                             if self._last_record else None)
            best_txt = "个人前三快：" + ("  /  ".join(
                f"{run_records.medal(i)} {r['duration_s']:.2f}s" for i, r in enumerate(best, 1))
                if best else "暂无")
            lines = [
                f"用时 {self.elapsed:.1f}s（目标 {self.level.target_time_s:.0f}s）" +
                ("    " + rank_txt if rank_txt else ""),
                best_txt,
                f"合拍率 {st['perfect_rate'] * 100:.0f}% 完美 / {st['good_rate'] * 100:.0f}% 合拍 / {st['off_rate'] * 100:.0f}% 未合拍",
                f"最高合拍连段 {st['best_streak']}   最高槌花 {self.combat.hit_count}   满堂彩 {self.finisher_count} 次",
            ]
            # 携装标记（§4.6）：带装备通关要点出来，否则玩家会拿携装成绩跟净装榜比
            if not self.loadout.is_empty():
                lines.append("本次为携装通关 — 成绩计入「携装」榜，净装榜只收空装备栏")
            if self._last_grant is not None:
                gi = self._last_grant["item"]
                lines.append(f"获得 {gi.name}（{ITEMS.rarity_name(gi.rarity)}）"
                             + ("  新品" if self._last_grant.get("is_new") else "  重复"))
            lines.append("按 R 重开   Esc 返回菜单")
            self.renderer.draw_help(target, lines)
        elif self.paused:
            self.renderer.draw_center_text(target, "暂停", "按 P 继续", GREY)

        if self.show_help:
            self.renderer.draw_help(target, [
                "A/D 移动  空格 跳跃   J 攻击（合拍）   L 抢步   S+J 蹲姿挥槌   F 满堂彩",
                "用耳朵听鼓声：大鼓重拍出槌即为合拍，画面不再提供任何节奏提示",
                "F1 运行诊断面板   F2 手感参数面板   F3 操作说明   P 暂停   R 重开",
                "1/2/3/4 强制板式：慢板 / 中板 / 快板 / 极板   Esc 返回主菜单",
                "F5 手势控制（摄像头）  F4 跟拍引导  F6 手势原点归中",
            ])

        # 跟拍引导：只在手势模式里出现——键盘玩家仍按「音频单通道」的设计走。
        # 手势延迟高、且看不到手，未合拍率长期 70%，这一条是提分最直接的杠杆。
        if (self.pose is not None and self.pose.enabled and self.pose_beat_hint
                and self.state == "playing" and not self.paused):
            self.renderer.draw_beat_hint(target, self.music.beat_pos, self.music.bpm)

        if self.show_feel:
            rows = [(p.label, p.value_str()) for p in self.feel_params]
            self.renderer.draw_feel_panel(target, rows, self.feel_sel)

        if self.show_debug:
            self.renderer.draw_debug_panel(target, self._debug_lines(t))

        if self.pickup_cards:
            self._render_pickup_cards(target)

    def _debug_lines(self, t: float) -> list[str]:
        st = self.judgement.stats()
        last = self.judgement.last
        anchor = "按键帧" if DATA.judgement["anchor"] == "keydown" else "命中生效帧"
        lines = [
            f"音频时钟 {t:8.3f}s   设备输出延迟 {self.audio.output_latency * 1000:.0f}ms",
            f"FPS {self.fps:5.0f}   输入轮询 {self.poll_hz:5.0f}Hz   帧率无关判定: 是",
            f"判定样本 {st['total']}   实时拍点不在界面显示",
        ]
        if last is not None:
            lines.append(f"上次判定 {last.grade:7s} Δt {last.dt_ms:+7.1f}ms   连段 {st['streak']}")
        lines.append(f"完美 {st['perfect_rate'] * 100:4.0f}%  合拍 {st['good_rate'] * 100:4.0f}%  未合拍 {st['off_rate'] * 100:4.0f}%  (样本 {st['total']})")
        lines.append(f"Δt 均值 {st['mean_dt_ms']:+6.1f}ms   标准差 {st['std_dt_ms']:5.1f}ms   （OQ-1：均值应接近 0）")
        lines.append(f"判定锚点 {anchor}   用户偏移 {DATA.judgement['user_offset_ms']:+.0f}ms   完美/合拍窗口 {DATA.judgement['perfect_ms']:.0f}/{DATA.judgement['good_ms']:.0f}ms")
        lines.append(f"移速 {self.player.speed:4.1f}   鼓劲 {self.energy.value:5.1f}/100   槌花 {self.combat.hit_count}   满堂彩 {self.finisher_count}")
        lines.append(f"赛段进度 x={self.player.x:5.1f}/{self.level.goal_x:.0f}   敌人 {self.level.killed_enemies}/{self.level.total_enemies}")
        if self.pose is not None and self.pose.enabled:
            snap = self.pose.snapshot()
            d = snap["debug"]
            fist = d.get("fist", {})
            peace = d.get("peace", {})
            down = d.get("palm_down", {})
            tight = d.get("tightness", {})
            lines.append(
                f"手势 手 {d['hands']} 拳 {d['fists']}  "
                f"L {'拳' if fist.get('left') else ('耶' if peace.get('left') else ('蹲' if down.get('left') else '-'))} "
                f"松紧{tight.get('left', 0.0):.2f}  "
                f"R {'拳' if fist.get('right') else ('耶' if peace.get('right') else ('蹲' if down.get('right') else '-'))} "
                f"松紧{tight.get('right', 0.0):.2f}  "
                f"({snap['fps']:.0f}fps {snap['latency_ms']:.0f}ms)")
            lines.append(
                f"手势走位 {'←' if d.get('held_left') else ''}"
                f"{'→' if d.get('held_right') else ''}"
                f"{'  双拳=满堂彩' if d.get('both_fist') else ''}"
                f"{'  比耶=攻击' if d.get('attack') else ''}"
                f"{'  手面朝下=下蹲' if d.get('crouch') else ''}"
                f"   阈值 比值<{self.pose.p.get('fist_ratio_threshold', 1.15)}"
                f" ×{self.pose.p.get('fist_min_fingers', 4)}指"
                f" 保持{self.pose.p.get('fist_enter_ms', 150):.0f}ms")
            acts = " ".join(self.pose.recent[-5:]) or "—"
            lines.append(f"手势动作 {acts}   轨迹 logs/")
            lines.extend(self._pose_debug_lines(snap))
        return lines

    # ------------------------------------------------------------------ 手势调试
    # 演示视频里「算法逻辑有多严谨」全靠这几行：后端是谁、模型标签是什么、
    # 动态量离阈值还差多少、仲裁器为什么把候选拒掉。
    _SOURCE_NAME = {"mp_geometric": "几何(3D比值)", "mp_gesture": "预训练模型(标签)"}

    def _pose_debug_lines(self, snap: dict) -> list[str]:
        d = snap.get("debug", {}) or {}
        p = self.pose.p
        out: list[str] = []

        # 1) 后端与手型来源
        src = self._SOURCE_NAME.get(snap.get("source", ""), snap.get("source", "?"))
        labels = d.get("labels", {}) or {}
        used = d.get("label_used", {}) or {}
        lab = "  ".join(
            f"{'L' if s == 'left' else 'R'} {labels.get(s) or '—'}"
            f"{'' if used.get(s) else '(仅显示)'}"
            for s in ("left", "right"))
        out.append(f"后端 {src}  手型来源 {p.get('static_backend', 'auto')}  标签 {lab}")

        # 上挥是跳跃的现役判据（握拳也认，不看手型）：两只手各自的上升量 / 速度
        li = "  ".join(
            f"{'L' if s == 'left' else 'R'} dy{float(d.get(f'lift_dy_{s}', 0.0)):+.2f}"
            f" v{float(d.get(f'lift_v_{s}', 0.0)):+.2f}"
            for s in ("left", "right"))
        need = "任一只手" if p.get("lift_any_hand", True) else "双手同时"
        out.append(f"上挥 {li}  阈值 dy<-{float(p.get('lift_min_dy', 0.18)):.2f}"
                   f" v>{float(p.get('lift_speed_threshold', 1.0)):.2f}"
                   f"（{need}）  {'[已启用]' if p.get('enable_jump') else '[未启用]'}")

        cdist = d.get("clap_dist")
        clap = ("双手未同时入镜" if cdist is None else
                f"距 {cdist:.2f} 合拢<{float(p.get('clap_close_threshold', 0.16)):.2f}"
                f" 速度 {float(d.get('clap_speed', 0.0)):.2f}")
        # 「膛」= 张开过、允许下一次合拢击发；连拍时它应当在每一下之间重新点亮
        armed = "膛" if d.get("clap_armed") else "空"
        out.append(f"拍手(旧) {clap} {armed}"
                   f"  {'[已启用]' if p.get('enable_clap') else '[未启用]'}")

        sw = "  ".join(
            f"{'L' if s == 'left' else 'R'} v{float(d.get(f'swipe_v_{s}', 0.0)):+.2f}"
            f" dx{float(d.get(f'swipe_dx_{s}', 0.0)):+.2f}"
            f" 主{float(d.get(f'swipe_best_{s}', 0.0)):+.2f}"
            f" 直{float(d.get(f'swipe_direct_{s}', 0.0)):.2f}"
            for s in ("left", "right"))
        out.append(f"横甩 {sw}  阈值 |dx|>{float(p.get('swipe_min_dx', 0.16)):.2f}"
                   f" |v|>{float(p.get('swipe_speed_threshold', 1.2)):.2f}"
                   f"  {'[已启用]' if p.get('enable_dodge') else '[未启用]'}")
        out.append(f"  提交 {float(p.get('swipe_commit_ms', 60.0)):.0f}ms 后按「主」"
                   f"（主导位移）定方向，不应期 "
                   f"{float(p.get('swipe_refractory_ms', 250.0)):.0f}ms")

        # 3) 仲裁：被拒候选 + 冷却剩余
        rej = d.get("rejected", []) or []
        cd = d.get("cooldown_left_ms", {}) or {}
        if rej:
            out.append("被拒 " + "；".join(f"{a}:{r}" for a, r in rej[:2]))
        elif cd:
            out.append("被拒 —   冷却剩余 " + " ".join(
                f"{k} {v:.0f}ms" for k, v in cd.items()))
        else:
            out.append("被拒 —   冷却剩余 —")
        return out

    # ------------------------------------------------------------------ 导出
    def _export_log(self) -> None:
        st = self.judgement.stats()
        try:
            with open(self.log_path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["audio_time_s", "dt_ms", "grade"])
                for row in self.judgement.history:
                    w.writerow([f"{row[0]:.4f}", f"{row[1]:.2f}", row[2]])
            with open(os.path.join(app_dir(), "playtest_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["metric", "value"])
                for k, v in st.items():
                    w.writerow([k, f"{v:.4f}" if isinstance(v, float) else v])
                w.writerow(["elapsed_s", f"{self.elapsed:.2f}"])
                w.writerow(["finisher_count", self.finisher_count])
                w.writerow(["runs", self.runs])
                w.writerow(["audio_engine", type(self.audio).__name__])
                w.writerow(["audio_started", int(self.audio.started)])
                w.writerow(["audio_available", int(self.audio.available)])
                w.writerow(["output_latency_ms", f"{self.audio.output_latency * 1000:.1f}"])
                w.writerow(["poll_hz", f"{self.poll_hz:.1f}"])
            print(f"[playtest] 判定日志已导出：{self.log_path}")
            print(f"[playtest] 音频引擎 {type(self.audio).__name__}  输出延迟 {self.audio.output_latency * 1000:.0f}ms  "
                  f"输入轮询 {self.poll_hz:.0f}Hz")
            print(f"[playtest] 样本 {st['total']}  perfect {st['perfect_rate'] * 100:.0f}%  "
                  f"good {st['good_rate'] * 100:.0f}%  off {st['off_rate'] * 100:.0f}%  "
                  f"Δt均值 {st['mean_dt_ms']:+.1f}ms  标准差 {st['std_dt_ms']:.1f}ms")
        except Exception as exc:  # pragma: no cover
            print(f"[warn] 导出失败：{exc}")
