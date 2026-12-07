"""主循环：帧循环、全局按键与输入分发。"""
from __future__ import annotations

import os
import pygame
import time
from ..config import FIXED_DT
from ..view.theme import ORANGE, RED


class LoopMixin:
    # ------------------------------------------------------------------ 主循环
    def run(self) -> None:
        # 打包后自动化验证用：设置 DRUMBEAT_SMOKE_FRAMES 可跑固定帧数后自动退出并导出日志
        smoke_frames = int(os.environ.get("DRUMBEAT_SMOKE_FRAMES", "0") or "0")
        frame_i = 0
        running = True
        while running:
            real_dt = self.clock.tick(240) / 1000.0
            self.fps = self.clock.get_fps()
            t = self.audio.audio_time()

            self.inputs.set_frame_time(t)
            frame = self.inputs.poll(t)
            if self.pose is not None and self.pose.enabled:
                # 手势注入：held 做并集、边沿事件带音频时间戳，判定链路不变
                self.pose.poll_into(frame, t, self.inputs.kbd_held)
                self._pose_hand_hint(t)
            elif self.pose is not None and self.pose.error:
                self._say(f"手势模式中断：{self.pose.error}", 4.0, RED)
                self.pose.error = ""
            self._poll_count += 1
            now_perf = time.perf_counter()
            if now_perf - self._poll_window_t >= 0.5:
                self.poll_hz = self._poll_count / (now_perf - self._poll_window_t)
                self._poll_count = 0
                self._poll_window_t = now_perf

            if self._global_keys(frame):
                running = False
                break

            if self.state == "menu":
                self.menu_t += real_dt
                if self.show_level_menu:
                    self._handle_level_menu()
                elif self.show_records_menu:
                    self._handle_records_menu()
                elif self.show_char_menu:
                    self._handle_char_menu()
                elif self.show_loadout_menu:
                    self._handle_loadout_menu()
                elif self.show_help_menu:
                    self._handle_help_menu()
                else:
                    self._handle_menu()
            elif not self.paused:
                self._handle_input(frame, t)
                if self.state == "playing":
                    self.acc += real_dt
                    steps = 0
                    while self.acc >= FIXED_DT and steps < 8:
                        self._step(FIXED_DT, t)
                        self.acc -= FIXED_DT
                        steps += 1
                    if steps >= 8:
                        self.acc = 0.0
                elif self.state == "dead":
                    self.death_t += real_dt
                    if self.death_t >= 1.5:
                        self.restart(full=True)

            self._update_message(real_dt)
            self._update_pickup_cards(real_dt)
            self._render(t, real_dt)
            pygame.display.flip()
            if self.pose is not None:
                self.pose.preview_tick()      # cv2 预览窗只能在主线程刷

            frame_i += 1
            if smoke_frames and frame_i >= smoke_frames:
                running = False

        self._export_log()
        if self.pose is not None:
            self.pose.stop()
        self.audio.stop()
        pygame.quit()

    # ------------------------------------------------------------------ 输入
    def _global_keys(self, frame) -> bool:
        keys = pygame.key.get_pressed()
        # 关窗（QUIT 事件已在 InputManager 中捕获）是唯一的退出方式。
        if self.inputs.quit_requested:
            self._finish_run(cleared=(self.state == "cleared"))
            return True
        # Esc 每帧都采样边沿：子界面先关闭；游戏中只返回菜单；菜单中不做任何事。
        if self._key_edge(pygame.K_ESCAPE):
            if (self.show_level_menu or self.show_records_menu or self.show_char_menu
                    or self.show_help_menu or self.show_loadout_menu):
                self._close_submenus()
            elif self.state != "menu":
                self._finish_run(cleared=(self.state == "cleared"))
                self.state = "menu"
                self.menu_t = 0.0
                self.paused = False
                self.acc = 0.0
                self.show_help = False
        # 面板与调试按键走轮询，避免事件队列被消费两次
        if self._key_edge(pygame.K_F1):
            self.show_debug = not self.show_debug
        if self._key_edge(pygame.K_F2):
            self.show_feel = not self.show_feel
        if self._key_edge(pygame.K_F3):
            self.show_help = not self.show_help
        if self._key_edge(pygame.K_F4):
            self.pose_beat_hint = not self.pose_beat_hint
            self._say(f"跟拍引导 {'开' if self.pose_beat_hint else '关'}", 1.5)
        if self._key_edge(pygame.K_F5):
            self.enable_pose(not (self.pose is not None and self.pose.enabled))
        if self._key_edge(pygame.K_F6) and self.pose is not None and self.pose.enabled:
            self.pose.recenter()
            self._say("手势原点已重定：保持当前手位即为「中间」", 2.0)
        if self._key_edge(pygame.K_F7) and self.pose is not None and self.pose.enabled:
            # 后端替换：两个 HandSource 实现同一协议，Presenter 与 View 一行不改
            self.pose.switch_source()
            name = {"mp_geometric": "几何判据（3D 比值）",
                    "mp_gesture": "预训练模型（标签）"}.get(self.pose.source_kind,
                                                        self.pose.source_kind)
            self._say(f"手势后端已切换：{name}", 3.0)
        if self._key_edge(pygame.K_p):
            self.paused = not self.paused
        if self._key_edge(pygame.K_r) and self.state != "menu" and not any(
                (self.show_level_menu, self.show_records_menu, self.show_char_menu,
                 self.show_help_menu, self.show_loadout_menu)):
            self.restart(full=True)
        if self._key_edge(pygame.K_1):
            self.music.force_layer("slow")
        if self._key_edge(pygame.K_2):
            self.music.force_layer("mid")
        if self._key_edge(pygame.K_3):
            self.music.force_layer("fast")
        if self._key_edge(pygame.K_4):
            self.music.force_layer("extreme")
        if self.show_feel:
            self._feel_keys()
        return False

    def _key_edge(self, keycode: int) -> bool:
        pressed = pygame.key.get_pressed()[keycode]
        prev = getattr(self, "_prev_keys", {})
        was = prev.get(keycode, False)
        if not hasattr(self, "_prev_keys"):
            self._prev_keys = {}
        self._prev_keys[keycode] = pressed
        return pressed and not was

    def _handle_input(self, frame, t: float) -> None:
        if self.state != "playing":
            return
        if self._cinematic_lock > 0.0:
            return                          # 登场演出期间锁定操作
        p = self.player
        if frame.just_pressed("jump"):
            p.request_jump()
        # 突进：键盘只有一个「dash」（沿用朝向）；手势出的是带方向的 dash_left / dash_right。
        dash_dir = 0
        if frame.just_pressed("dash_left"):
            dash_dir = -1
        elif frame.just_pressed("dash_right"):
            dash_dir = 1
        if dash_dir or frame.just_pressed("dash"):
            if p.request_dash(dash_dir or None):
                self._apply_dash_perk()

        # 攻击 / 对击 / 蹲姿挥槌（S+J）/ 劈山（空中 S+J）
        atk_t = frame.first_press_time("attack")
        if atk_t is not None:
            ev = self.combat.press_attack(atk_t, p, bool(frame.held.get("down")), self.level)
            if ev.get("started") or ev.get("chain"):
                # 每一刀重抽一次动画播放速率：手上有变化，判定一点不动
                self.renderer.begin_attack_anim()
            self._consume_events(ev)

        if frame.just_pressed("finisher"):
            ev = self.combat.release_finisher(p, self.level)
            if ev.get("finisher"):
                self.finisher_count += 1
                self._consume_events(ev)
            elif ev.get("rejected"):
                # 手势侧数得清「握了几次双拳」，但游戏只在鼓劲满槽时才放得出来；
                # 不回话的话就成了「手势触发了、finisher_count 还是 0」。
                self._say("鼓劲未满 — 满堂彩要等鼓劲槽亮满", 1.6, ORANGE)
