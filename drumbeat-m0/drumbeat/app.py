"""运行时装配：Game 只负责状态装配与流程编排，具体职责分散在 drumbeat.game 的各个混入类里。"""
from __future__ import annotations

import ctypes
import os
import pygame
import random
import sys
import time
from . import profile as user_profile
from . import records as run_records
from .audio import AudioEngine, NullAudioEngine
from .combat import PlayerCombat
from .config import DATA, SCREEN_H, SCREEN_W, app_dir
from .energy import DrumEnergy
from .game.constants import CHARACTERS, MENU_ITEMS, _icon_font
from .gesture import PoseService
from .inputs import InputManager
from .items import ITEMS, Loadout
from .judgement import Judgement
from .level import Level
from .motion import PlayerBody
from .synth import Bank
from .tempo import MusicDirector
from .view.renderer import Renderer
from .view.theme import GOLD, ORANGE, RED
from datetime import datetime
from .game.boss import BossFlowMixin
from .game.feedback import FeedbackMixin
from .game.feel import FeelMixin
from .game.loop import LoopMixin
from .game.menu_render import MenuRenderMixin
from .game.menus import MenuInputMixin
from .game.perks import PerkMixin
from .game.render import RenderMixin
from .game.step import StepMixin


class Game(LoopMixin, StepMixin, RenderMixin, MenuInputMixin, MenuRenderMixin, FeedbackMixin, PerkMixin, BossFlowMixin, FeelMixin):
    def __init__(self, null_audio: bool | None = None) -> None:
        pygame.init()
        pygame.display.set_caption("踏鼓 · Project Drumbeat — M0 原型")
        self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        self._disable_ime()
        self.clock = pygame.time.Clock()

        self.bank = Bank()
        # 静音开关：测试与自动截图会反复 new Game，每次真开 PortAudio 流会在
        # 若干次后把音频设备耗尽并触发原生崩溃（SIGSEGV/SIGILL）。SDL_AUDIODRIVER
        # 只影响 pygame.mixer，管不到 sounddevice，所以必须显式走这里。
        if null_audio is None:
            null_audio = os.environ.get("DRUMBEAT_NULL_AUDIO", "") not in ("", "0")
        self.audio = NullAudioEngine() if null_audio else AudioEngine()
        if not self.audio.start():
            print("[warn] 音频设备不可用，降级为 NullAudioEngine（判定仍可跑通，但无声音）")
            self.audio.stop()
            self.audio = NullAudioEngine()
            self.audio.start()

        self.renderer = Renderer()
        self.inputs = InputManager()
        # 手势层是可选的外挂输入源：默认不启动（省得每个测试实例都抢摄像头），
        # F5 / `--pose` / `DRUMBEAT_POSE=1` 打开。它只往 InputFrame 里注入
        # held 与 Press，判定层对此完全无感。
        self.pose: PoseService | None = None
        self.pose_beat_hint = True
        self._no_hand_since: float | None = None
        self._last_hand_hint = -99.0
        # 关卡索引驱动：DATA.levels[0] 为默认关卡，切换关卡时整体替换 Level 实例。
        self.level_index = 0
        self.level_spec = DATA.levels[0] if DATA.levels else DATA.level
        self.level = Level(self.level_spec)
        self.renderer.cam.set_bounds(self.level)
        self.music = MusicDirector(self.audio, self.bank)
        self.judgement = Judgement(self.music)
        self.energy = DrumEnergy()
        self.player = PlayerBody(self.level)
        self.combat = PlayerCombat(self.judgement, self.energy)

        self.elapsed = 0.0
        self.hitstop_t = 0.0
        self.acc = 0.0
        self.state = "menu"         # menu / playing / dead / cleared
        self.menu_index = 0
        self.menu_t = 0.0
        self.death_t = 0.0
        self.paused = False
        self.show_debug = False
        self.show_feel = False
        self.feel_sel = 0
        self.show_help = False
        self.show_help_menu = False
        self.show_char_menu = False
        self.show_level_menu = False
        self.show_records_menu = False
        self.level_menu_index = 0
        self.records_scroll = 0
        self.char_index = 0
        self.selected_char_id = CHARACTERS[0]["id"]
        # 记录榜：每局开始打时间戳，结束（通关/阵亡/返回菜单/关窗）时自动落盘。
        self.record_rows = run_records.load()
        self._run_start: datetime | None = None
        self._run_recorded = True
        self._last_record: dict | None = None
        self._last_rank: int | None = None
        self.fps = 0.0
        self.poll_hz = 0.0
        self._poll_count = 0
        self._poll_window_t = time.perf_counter()
        self.message = ""
        self.message_t = 0.0
        self.message_color = GOLD
        self.runs = 0
        self.finisher_count = 0
        self._pending_boss_layer: str | None = None
        self._quit_requested = False
        self._shake_buf: pygame.Surface | None = None
        self._cinematic_lock = 0.0       # 演出锁定剩余秒数（首领登场期间锁操作）
        self._cam_zone_id: str | None = self.level.current_zone_id or None  # 相机所属 zone
        self.gear_hint_cd = 0.0          # 机关/锁门文字提示的冷却（避免贴墙时刷屏）
        self._wall_hinted = False        # 可破坏墙只提示一次

        # 档案与行装。读档失败 profile.load 内部已回默认，绝不阻塞开局。
        self.profile = user_profile.load()
        self.loadout = Loadout(ITEMS, user_profile.equipped_map(self.profile))
        self.show_loadout_menu = False
        self.loadout_slot = 0            # 0..3 对应 items.SLOTS
        self.loadout_sel = 0             # 当前部位下的候选序号
        self.records_tab = "solo"        # solo=净装 / gear=携装（默认停在净装）
        self.pickup_cards: list[dict] = []   # 右下角拾取卡片 [{item, t}]
        self._last_grant: dict | None = None  # 本局通关奖励，供结算界面显示
        self._drop_rng = random.Random()     # 掉落用独立随机源，不扰动战斗随机

        self._apply_character()
        self._sync_loadout()
        self.feel_params = self._build_feel_params()
        # 每局一个带时间戳的日志：原来固定叫 playtest_log.csv，下一局退出时会把上一局覆盖掉，
        # 调试「上一轮明明打出判定、这一轮 0 样本」时直接丢证据（2026-12-07 踩过）。
        self.log_path = os.path.join(
            app_dir(), f"playtest_log_{time.strftime('%Y%m%d-%H%M%S')}.csv")

    # ------------------------------------------------------------------ 输入环境
    @staticmethod
    def _disable_ime() -> None:
        """对游戏窗口关闭中文输入法（IME）。

        中文 IME 激活时，字母 / 空格 / 数字等按键会被组词窗口拦截，
        游戏收不到任何 KEYDOWN，表现为"所有按键失效"。
        游戏不需要文字输入：先停用 pygame 的文本输入，再把窗口的 IME
        上下文解除关联（ImmAssociateContext(hwnd, None)）。
        """
        if sys.platform != "win32":
            return
        try:
            pygame.key.stop_text_input()
            hwnd = pygame.display.get_wm_info().get("window")
            if hwnd:
                ctypes.WinDLL("imm32").ImmAssociateContext(hwnd, None)
        except Exception as exc:
            print(f"[warn] 关闭 IME 失败（不影响其他功能）：{exc}")

    def enable_pose(self, on: bool = True) -> None:
        """开/关手势控制。启动失败只影响手势链路，键盘照常可玩。"""
        if on:
            if self.pose is None:
                self.pose = PoseService()
                self.pose_beat_hint = bool(self.pose.p.get("beat_hint", True))
            if self.pose.enabled:
                return
            self._say("手势模式启动中……预览窗出现后把手放回自然位", 3.0)
            if self.pose.start():
                self._say("手势模式已开启：右手向右走 / 左手向左走 / 双手同时上举跳 / "
                          "手往下压蹲 / 单拳出槌 / 双拳满堂彩（F5 关闭，F6 重定原点）", 6.0)
            else:
                err = self.pose.error
                self.pose.error = ""
                self._say(f"手势模式启动失败：{err}", 6.0, RED)
        else:
            if self.pose is not None and self.pose.enabled:
                self.pose.stop()
                self._say("手势模式已关闭（键盘仍可用）", 2.5)
        # 注意：这里**不再**因为开了手势就自动打开 F1 诊断面板。面板是排查工具，
        # 正式游玩时屏幕上不该常驻一堆调试数字；需要时按 F1 打开即可。

    def _pose_hand_hint(self, t: float) -> None:
        """手长时间不在画面时在下沿状态条提醒（预览窗可能被最小化/挡住）。"""
        if self.pose is None:
            return
        hands = int(self.pose.snapshot()["debug"].get("hands", 0))
        if hands > 0:
            self._no_hand_since = None
            return
        if self._no_hand_since is None:
            self._no_hand_since = t
        elif t - self._no_hand_since > 1.5 and t - self._last_hand_hint > 5.0:
            self._last_hand_hint = t
            self._say("手不在画面 — 抬到摄像头前（预览窗会亮红框）", 1.6, ORANGE)

    def _apply_character(self) -> None:
        """把当前选中角色的被动注入玩家；切换角色后立即生效。"""
        ch = next((c for c in CHARACTERS if c["id"] == self.selected_char_id), None)
        passive = ch.get("passive", {}) if ch else {}
        self.player.set_character(self.selected_char_id,
                                  float(passive.get("regen_pct_per_s", 0.0)))

    # ------------------------------------------------------------------ 行装
    def _sync_loadout(self) -> None:
        """把四部位词条刷进玩家 / 鼓劲 / 判定。

        每帧都调：`last_stand` 依赖实时血量，缓存一份就会过期。开销只是几个浮点
        加乘，120Hz 下可以忽略。
        """
        st = self.loadout.apply(self.player)
        self.energy.gain_mult = st.energy_gain_mult
        self.energy.graze_mult = st.graze_gain_mult
        # 定拍：脱拍不重置连击。只改 streak，档位与合拍率统计完全不动。
        self.judgement.keep_off_streak = self.loadout.has_perk("tempo_anchor")

    def _set_equipped(self, slot: str, item_id: str | None) -> None:
        """换装并落盘。UI 与调试指令共用这一个入口。"""
        self.loadout.equip(ITEMS.get(item_id), slot)
        user_profile.equip(self.profile, slot, item_id)
        user_profile.save(self.profile)
        self._sync_loadout()

    def _owned_slots(self, slot: str) -> list:
        """某部位下玩家实际拥有的装备，按「稀有度降序 → 名称」排，方便一眼看到最好的。"""
        order = {"jue": 0, "cai": 1, "su": 2}
        rows = [ITEMS.get(i) for i in self.profile.get("owned", [])]
        rows = [r for r in rows if r is not None and r.slot == slot]
        return sorted(rows, key=lambda r: (order.get(r.rarity, 9), r.name))

    # ------------------------------------------------------------------ 关卡 / 记录
    def _apply_level(self, index: int) -> None:
        """切换到索引指定的关卡（新增关卡只需改 levels.json）。"""
        if not DATA.levels:
            return
        self.level_index = index % len(DATA.levels)
        self.level_spec = DATA.levels[self.level_index]
        self.level = Level(self.level_spec)
        self.player.level = self.level
        self.renderer.cam.script_x = None
        self.renderer.cam.clear_shake()
        self.renderer.cam.zoom = self.renderer.cam.target_zoom = 1.0
        self.renderer.cam.set_bounds(self.level)
        self._cam_zone_id = self.level.current_zone_id or None
        self.gear_hint_cd = 0.0
        self._wall_hinted = False

    def _finish_run(self, cleared: bool) -> None:
        """结束当前一局并写入本地记录；重复调用只会落盘一次。"""
        if self._run_recorded or self._run_start is None:
            return
        end = datetime.now()
        # 与结算画面显示的计时保持一致（固定步长累计，hitstop 不计时）；
        # 无有效游戏计时时（如刚开局就返回）退回墙钟差。
        duration = float(self.elapsed) if self.elapsed > 0.0 else max(
            0.0, (end - self._run_start).total_seconds())
        st = self.judgement.stats()
        row = run_records.append(
            str(self.level_spec.get("id", "M0-1")),
            str(self.level_spec.get("name", "")),
            self._run_start, end, duration, cleared,
            perfect_rate=float(st.get("perfect_rate", 0.0)),
            loadout_hash=self.loadout.hash(),
            equipped=not self.loadout.is_empty(),
        )
        self._run_recorded = True
        self.record_rows = run_records.load()
        self._last_record = row
        self._last_rank = run_records.rank_of(self.record_rows, row)
        if cleared:
            # 通关必得一件（定案 #4）。放在 _run_recorded 之后，保证一局只发一次。
            self._grant_clear_reward()

    # ------------------------------------------------------------------ 重置
    def restart(self, full: bool = False) -> None:
        if not self._run_recorded:
            self._finish_run(cleared=(self.state == "cleared"))
        if full:
            self.level.reset()
            self.music.reset()
            self.judgement.reset_run()
            self.energy.reset()
            self.renderer.reset_bar_fx()
            self.renderer.cam.clear_shake()
            self._pending_boss_layer = None
            self._cinematic_lock = 0.0
            self.renderer.cam.script_x = None
            self.renderer.cam.zoom = self.renderer.cam.target_zoom = 1.0
            self.renderer.cam.set_bounds(self.level)
            self._cam_zone_id = self.level.current_zone_id or None
            self._wall_hinted = False
            self.gear_hint_cd = 0.0
            self.runs += 1
            self._run_start = datetime.now()
            self._run_recorded = False
            self._last_record = None
            self._last_rank = None
        self.player.respawn(self.level.checkpoint_x if full is False else self.level.start_x)
        self.combat.attack_id = None
        self.elapsed = 0.0
        self.state = "playing"
        self.death_t = 0.0
        self.menu_index = 0
        self.menu_t = 0.0
        self.message = "重新出发" if full else "从检查点重开"
        self.message_t = 1.2


def main() -> int:
    g = Game()
    # 手势模式：命令行 --pose 或环境变量 DRUMBEAT_POSE=1 直接起，省一步按键
    if "--pose" in sys.argv or os.environ.get("DRUMBEAT_POSE", "") not in ("", "0"):
        g.enable_pose(True)
    g.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
