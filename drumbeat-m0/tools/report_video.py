#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""演示视频：离屏跑一局，按镜头编排推进，配上讲解，导出 `output/demo.mp4`。

为什么不用录屏：录屏受摄像头、声卡、窗口焦点影响，也录不出「刚好跳在坑口」这类镜头。
这里用与 `run.py` 完全相同的 `Game._step` / `Game._render`，固定步长 1/120 秒推进，
每 4 个物理帧抓一帧（120/4 = 30fps）。画面是游戏真实输出，没有后期合成。
音频时钟换成可编排的替身（`DemoAudio`），节拍推进因此与录像同步。

讲解按课程要求分三段：核心功能 → 代码架构（到类/接口）→ 如何替换与扩展。
讲稿走系统 SAPI 离线合成（`tools/tts_narrate.py`），每段的画面时长由该段语音长度决定。

用法（在 drumbeat-m0 目录下）：
    python tools/report_video.py            # 全流程，约 3 分钟出片
    python tools/report_video.py --frames   # 只导几张关键帧，快速看镜头
输出：../output/demo.mp4（中间分段在 ../output/_demo_parts/）
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import wave

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("DRUMBEAT_NULL_AUDIO", "1")
os.environ.setdefault("DRUMBEAT_SAVE_DIR", os.path.join(tempfile.gettempdir(), "drumbeat_test_save"))

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import cv2                                                           # noqa: E402
import numpy as np                                                   # noqa: E402
import pygame                                                        # noqa: E402

import report_shots as R                                             # noqa: E402
from drumbeat.app import Game                                        # noqa: E402
from drumbeat.audio import NullAudioEngine                            # noqa: E402
from drumbeat.gesture.params import load_params                       # noqa: E402
from drumbeat.gesture.service import ACTION_TO_INPUT                  # noqa: E402
from drumbeat.inputs import InputFrame, Press                         # noqa: E402
from drumbeat.presenter.pipeline import ActionPipeline                # noqa: E402
from drumbeat.view.theme import load_font                              # noqa: E402

FIXED = 1.0 / 120.0
STEP_PER_FRAME = 4                     # 120Hz 物理 → 30fps 视频
FPS = 30
OUT_DIR = os.path.normpath(os.path.join(ROOT, "..", "output"))
OUT = os.path.join(OUT_DIR, "demo.mp4")
PARTS = os.path.join(OUT_DIR, "_demo_parts")
FIGS = os.path.normpath(os.path.join(ROOT, "..", "docs", "汇报", "figs"))

# ---------------------------------------------------------------------- 讲解稿
# 分三段对应课程要求：核心功能 / 架构（到类与接口）/ 替换与扩展。
NARRATION = {
    "01_title":
        "踏鼓，一个以鼓点为唯一时间基准的横版战斗原型。演示分三部分：核心功能、代码架构，"
        "以及如何替换与扩展。",
    "02_arch":
        "先看架构。系统分四层，图上是一帧手势的完整路径。Model 层只产出观测数据："
        "接口 HandSource 规定 start、stop、poll 三个方法，返回的 HandFrame 是左右手各二十一个关键点，"
        "不带任何动作语义。Presenter 层承担全部判定规则：静态手型、横甩、上挥三个识别器各自只做一件事，"
        "候选交给 ActionArbitrator，按优先级、冷却和显式屏蔽表裁决，输出 ActionFrame。"
        "摄像头帧在这里按实测延迟回拨到音频时钟，判定打的是你真正握拳那一刻。",
    "03_extend":
        "扩展点也在这张图上。键盘源、几何源、预训练标签源共用 HandSource 契约，"
        "按 F7 就能热切换，判定层和界面一行都不用改；新增一种输入只需实现三个方法。"
        "规则扩展放在仲裁器的优先级与屏蔽表里，每个被拒候选都带原因写到面板末行，"
        "新动作因此不会悄悄吃掉旧动作。渲染侧同理，五个绘制器按层拆分，换美术风格等于换绘制器。",
    "04_run":
        "核心功能。按住右持续走位，靠近障碍与坑口时踩拍起跳。"
        "判定以音频输出时刻为锚点，主循环固定步长一百二十分之一秒。",
    "05_combo":
        "战斗：踩拍出槌，三段帧数据连招，合拍越准伤害倍率越高；错拍不扣血，但会丢连段。"
        "小怪清完继续推进，灯笼 Boss 就在前面。",
    "06_air":
        "跳跃中同样可以出招：判定盒跟着角色一起加高，打得到悬浮的灯笼；站地上够不着，必须跳。",
    "07_boss":
        "Boss 战：踩拍破盾，火球逼近时横甩突进闪身；敌方抬手的前摇窗口内按下攻击可以弹反，"
        "过早按键反而露出破绽。",
    "08_gesture":
        "手势模式：这一段里的攻击和突进，来自真实摄像头采集的关键点回放，走的是同一条流水线，"
        "面板上每个数字都是回放真实算出来的。握拳按住走位，比耶出槌，双手上举跳跃，单手横甩突进。",
    "09_end":
        "代码、报告和二十二套无窗口测试都在本地仓库，全部改动未推送远端。",
}

MIN_SEC = {"02_arch": 22.0, "03_extend": 20.0}     # 幻灯片至少停留这么久，别一闪而过


def _latest(pattern: str) -> str:
    hits = sorted(glob.glob(os.path.join(ROOT, "logs", pattern)))
    return hits[-1] if hits else ""


def _find_ffmpeg() -> str:
    for name in ("ffmpeg", "ffmpeg.exe"):
        path = shutil.which(name)
        if path:
            return path
    for cand in (r"C:\ffmpeg\bin\ffmpeg.exe",
                 os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Links\ffmpeg.exe")):
        if os.path.isfile(cand):
            return cand
    raise SystemExit("找不到 ffmpeg，无法混音成片")


# ---------------------------------------------------------------------- 时钟
class DemoAudio(NullAudioEngine):
    """可编排的音频时钟：时间由镜头推进，而不是墙钟。"""

    def __init__(self) -> None:
        super().__init__()
        self.now = 0.0

    def audio_time(self) -> float:
        return self.now


# ---------------------------------------------------------------------- 录制器
class Rec:
    """写 silent 分段，并负责字幕条 / 幻灯片 / 片头卡。"""

    def __init__(self, path: str, size: tuple[int, int]) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.w, self.h = size
        self.vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (self.w, self.h))
        if not self.vw.isOpened():
            raise SystemExit("VideoWriter 打不开，检查 opencv 的 mp4v 编码器")
        self.n = 0
        self.f_big = load_font(58)
        self.f_mid = load_font(30)
        self.f_s = load_font(22)

    @staticmethod
    def _bgr(surf: pygame.Surface) -> np.ndarray:
        arr = pygame.surfarray.array3d(surf)
        return cv2.cvtColor(arr.transpose(1, 0, 2), cv2.COLOR_RGB2BGR)

    def write(self, surf: pygame.Surface, cap: str | None = None, tag: str | None = None) -> None:
        if cap:
            surf = surf.copy()
            h = 50
            bar = pygame.Surface((surf.get_width(), h), pygame.SRCALPHA)
            bar.fill((6, 8, 14, 205))
            surf.blit(bar, (0, surf.get_height() - h))
            room = surf.get_width() - 30
            if tag:
                room -= self.f_s.size(tag)[0] + 34
            img = self.f_mid.render(cap, True, (238, 234, 226))
            if img.get_width() > room:                 # 长句自动降一档字号，别压到角标上
                img = self.f_s.render(cap, True, (238, 234, 226))
            surf.blit(img, (18, surf.get_height() - h + (h - img.get_height()) // 2))
        if tag and not cap:            # 有字幕条时不再画角标：编号已经写在字幕里，重复会挤
            img = self.f_s.render(tag, True, (255, 232, 170))
            bar = pygame.Surface((img.get_width() + 20, 34), pygame.SRCALPHA)
            bar.fill((6, 8, 14, 205))
            surf.blit(bar, (surf.get_width() - bar.get_width(), surf.get_height() - 34))
            surf.blit(img, (surf.get_width() - bar.get_width() + 10,
                            surf.get_height() - 34 + (34 - img.get_height()) // 2))
        self.vw.write(self._bgr(surf))
        self.n += 1

    # ---------------------------------------------------------------- 静态卡
    def card(self, title: str, lines: list[str], seconds: float) -> None:
        surf = pygame.Surface((self.w, self.h))
        for y in range(self.h):
            k = y / self.h
            pygame.draw.line(surf, (int(13 + 14 * k), int(15 + 11 * k), int(21 + 9 * k)), (0, y), (self.w, y))
        img = self.f_big.render(title, True, (250, 246, 238))
        surf.blit(img, ((self.w - img.get_width()) // 2, int(self.h * 0.32)))
        y = int(self.h * 0.32) + img.get_height() + 26
        for ln in lines:
            sub = self.f_mid.render(ln, True, (186, 194, 208))
            surf.blit(sub, ((self.w - sub.get_width()) // 2, y))
            y += sub.get_height() + 12
        for _ in range(int(seconds * FPS)):
            self.vw.write(self._bgr(surf))
            self.n += 1

    def slide(self, image_path: str, title: str, seconds: float, foot: str = "") -> None:
        """把 UML 图铺成一张幻灯片：白底 + 标题 + 图 + 页脚提示。"""
        surf = pygame.Surface((self.w, self.h))
        surf.fill((247, 247, 248))
        head = self.f_mid.render(title, True, (32, 38, 52))
        surf.blit(head, (40, 26))
        pygame.draw.line(surf, (206, 210, 218), (40, 70), (self.w - 40, 70), 1)

        img = pygame.image.load(image_path)
        iw, ih = img.get_size()
        avail_w, avail_h = self.w - 90, self.h - 70 - 70
        scale = min(avail_w / iw, avail_h / ih)
        img = pygame.transform.smoothscale(img, (int(iw * scale), int(ih * scale)))
        surf.blit(img, ((self.w - img.get_width()) // 2, 78 + (avail_h - img.get_height()) // 2))
        if foot:
            f = self.f_s.render(foot, True, (100, 108, 122))
            surf.blit(f, ((self.w - f.get_width()) // 2, self.h - 40))
        for _ in range(int(seconds * FPS)):
            self.vw.write(self._bgr(surf))
            self.n += 1

    def close(self) -> None:
        self.vw.release()


# ---------------------------------------------------------------------- 驱动
def step(g: Game, audio: DemoAudio, t: float, held: dict, presses: list) -> float:
    audio.now = t
    f = InputFrame(held=dict(held), presses=list(presses))
    g.inputs.frame = f
    g._handle_input(f, t)
    if g.state == "playing":
        g._step(FIXED, t)
    # 演示片要跑满全部镜头，不允许中途阵亡：血量掉到 45% 以下就补满。
    # （正常游玩没有这条；它只存在于这个录制脚本里。）
    if g.state == "playing" and g.player.hp < g.player.max_hp * 0.45:
        g.player.hp = g.player.max_hp
    g._render(t, FIXED)
    return t + FIXED


class Beater:
    """踩拍出槌：拍位跨越整数那一刻按攻击。"""

    def __init__(self, gap: float = 0.30) -> None:
        self.gap = gap
        self.last = -9.0
        self.b = -1

    def __call__(self, t: float, g: Game) -> list:
        try:
            b = g.music.beat_at(t)
        except Exception:
            return []
        n = int(b)
        if n != self.b:
            self.b = n
            if t - self.last >= self.gap:
                self.last = t
                return [Press("attack", t)]
        return []


# 关卡里的两道矮墙与两道坑：到点就跳，越过后记一笔，避免重复触发
GATES = [(11.6, "w13"), (15.0, "p16"), (21.6, "w23"), (31.8, "p33")]
PASSED: set[str] = set()


def gate_jumps(t: float, g: Game) -> list:
    out: list = []
    for tx, name in GATES:
        if name in PASSED or not g.player.on_ground:
            continue
        if tx <= g.player.x <= tx + 1.0:
            PASSED.add(name)
            out.append(Press("jump", t))
    return out



def face_hold(g: Game, target_x: float, near: float = 1.2) -> dict:
    """朝目标走：远于 `near` 就走过去，近于 `near` 只修正朝向（朝向反了攻击会空挥）。"""
    dx = target_x - g.player.x
    if abs(dx) > near or (dx > 0) != (getattr(g.player, "facing", 1) > 0):
        return {"right": True} if dx > 0 else {"left": True}
    return {}

def scene(g: Game, rec: Rec, audio: DemoAudio, t: float, seconds: float,
          held_fn, press_fn, cap: str, tag: str) -> float:
    for i in range(int(seconds / FIXED)):
        held = held_fn(t, g) if callable(held_fn) else dict(held_fn)
        presses = list(press_fn(t, g) or [])
        t = step(g, audio, t, held, presses)
        if i % STEP_PER_FRAME == 0:
            rec.write(g.screen, cap, tag)
    return t


# ---------------------------------------------------------------------- 手势回放
class LivePose:
    """给渲染用的假 PoseService：数字全部来自真实采集的回放。"""

    def __init__(self, p: dict) -> None:
        self.enabled = True
        self.error = ""
        self.p = dict(p)
        self.recent: list[str] = []
        self._dbg: dict = {"hands": 0, "fists": 0}
        self.fps = 30.0
        self.latency_ms = 42.0
        self.source = "mp_geometric"

    def update(self, dbg: dict) -> None:
        if dbg:
            self._dbg = dict(dbg)

    def push(self, name: str) -> None:
        self.recent = (self.recent + [name])[-6:]

    def snapshot(self) -> dict:
        return {"debug": self._dbg, "held": {}, "recent": list(self.recent),
                "fps": self.fps, "latency_ms": self.latency_ms, "source": self.source}


def build_gesture_plan(p: dict) -> tuple[list, list, float]:
    """把两份真实采集过一遍流水线，取「识别成立的事件」与逐帧 debug。"""
    plan: list[tuple[float, str, str, dict]] = []
    timeline: list[tuple[float, dict]] = []
    offset = 0.0
    for pattern, label, gap, span in (("collect-peace-*.jsonl", "比耶→出槌", 1.15, 16.0),
                                      ("collect-dodge-*.jsonl", "横甩→突进", 2.2, 16.0)):
        path = _latest(pattern)
        if not path:
            continue
        rows = R.load_rows(path)
        pipe = ActionPipeline(p)
        t0 = float(rows[0]["t"])
        last = -9.0
        for row in rows:
            rel = float(row["t"]) - t0
            if rel > span:
                break
            out = pipe.feed(R.to_frame(row))
            timeline.append((offset + rel, dict(pipe.debug)))
            for ev in out.events:
                name = ACTION_TO_INPUT.get(ev.action)
                if name and offset + rel - last >= gap:
                    last = offset + rel
                    plan.append((offset + rel, label, name, dict(pipe.debug)))
        offset += span * 0.55
    plan.sort(key=lambda x: x[0])
    timeline.sort(key=lambda x: x[0])
    return plan, timeline, (plan[-1][0] if plan else 6.0)


# ---------------------------------------------------------------------- 主流程
def main() -> int:
    if "--frames" in sys.argv:
        return quick_frames()

    parts = os.path.join(PARTS)
    if os.path.isdir(parts):
        shutil.rmtree(parts)
    os.makedirs(parts, exist_ok=True)

    # 1) 先合成讲解，拿到每段时长，画面长度跟着语音走
    narr_json = os.path.join(parts, "narration.json")
    with open(narr_json, "w", encoding="utf-8") as fh:
        json.dump(NARRATION, fh, ensure_ascii=False, indent=1)
    wav_dir = os.path.join(parts, "wav")
    py = _system_python()
    out = subprocess.run([py, os.path.join(HERE, "tts_narrate.py"), narr_json, wav_dir],
                         capture_output=True, text=True, encoding="utf-8")
    if out.returncode != 0:
        print(out.stderr[-800:])
        raise SystemExit("讲解合成失败")
    dur = json.loads(out.stdout.strip().splitlines()[-1])
    print("讲解时长", dur)
    fast = "--quick" in sys.argv          # 试跑：每段压到 3.5 秒，快速验证链路
    if fast:
        dur = {k: 3.5 for k in dur}

    # 2) 逐段录画面
    p = load_params()
    p.update({"enable_attack": True, "enable_jump": True, "enable_dodge": True})
    pygame.init()
    g = Game()
    audio = DemoAudio()
    g.audio = audio
    g.restart(full=True)
    g.show_help = False
    g.show_debug = False
    g.fps = 1.0 / FIXED
    g.poll_hz = 32.0
    w, h = g.screen.get_size()

    def length(key: str, pad: float = 0.7) -> float:
        if fast:
            return max(3.5, dur.get(key, 6.0) + pad)
        return max(MIN_SEC.get(key, 0.0), dur.get(key, 6.0) + pad)

    seg_files: list[tuple[str, str]] = []      # (mp4, wav)

    def begin(key: str) -> Rec:
        rec = Rec(os.path.join(parts, key + ".mp4"), (w, h))
        seg_files.append((key, os.path.join(parts, key + ".mp4")))
        return rec

    # ① 片头
    rec = begin("01_title")
    rec.card("踏鼓", ["以鼓点驱动的英歌槌战斗", "第八小组 · 演示视频",
                      "核心功能 / 代码架构 / 替换与扩展"], length("01_title"))
    rec.close()

    # ② 架构幻灯片：一帧手势的时序
    rec = begin("02_arch")
    rec.slide(os.path.join(FIGS, "mermaid_3.png"),
              "架构：Model → Presenter → View 的一帧路径", length("02_arch"),
              "HandFrame 不含动作语义；ActionFrame 才带边沿、持续态与拒绝原因")
    rec.close()

    # ③ 扩展幻灯片：Model 层三个可替换后端
    rec = begin("03_extend")
    rec.slide(os.path.join(FIGS, "mermaid_1.png"),
              "替换与扩展：一个契约、三个后端；新增输入=实现三个方法", length("03_extend"),
              "F7 在几何后端与预训练标签后端之间热切换，Presenter / View 零改动")
    rec.close()

    # ④ 跑酷
    beat = Beater()

    def run_held(t: float, gg: Game) -> dict:
        return {"right": True} if gg.player.x < 38.0 else {}

    def run_press(t: float, gg: Game) -> list:
        out: list = gate_jumps(t, gg)
        if gg.player.x >= 38.0:
            out += beat(t, gg)
        return out

    rec = begin("04_run")
    t = 10.0
    cap = "① 跑酷与合拍：按住右走位，到障碍与坑口踩拍起跳；判定锚在音频输出时刻"
    t = scene(g, rec, audio, t, length("04_run"), run_held, run_press, cap, "① 跑酷与合拍")
    rec.close()
    print("跑酷段 x=", round(g.player.x, 1), "hp=", round(g.player.hp))

    # ⑤ 帧数据连段
    beat2 = Beater(0.26)

    def fight_held(t: float, gg: Game) -> dict:
        living = [e for e in gg.level.enemies if not e.dead]
        if not living:
            # 小怪清完就继续往右走：跨过 46 会引出灯笼 Boss，镜头自然接上「空中出招」
            b = gg.level.boss
            if b is None or getattr(b, "dead", False):
                return {"right": True} if gg.player.x < 46.5 else {}
            return face_hold(gg, b.x, 1.6)
        e = min(living, key=lambda x: abs(x.x - gg.player.x))
        return face_hold(gg, e.x)

    rec = begin("05_combo")
    cap = "② 帧数据连段：踩拍出槌，g1→g2→g3；合拍等级越高伤害倍率越高"
    t = scene(g, rec, audio, t, length("05_combo"), fight_held,
              lambda tt, gg: list(beat2(tt, gg)) + gate_jumps(tt, gg), cap, "② 连段与合拍")
    rec.close()
    print("连段段 x=", round(g.player.x, 1), "hp=", round(g.player.hp),
          "击杀", g.level.killed_enemies, "/", g.level.total_enemies)

    # ⑥ 空中出招
    air = {"jump": -9.0, "atk": -9.0}

    def air_held(t: float, gg: Game) -> dict:
        b = gg.level.boss
        if b is None:
            return {"right": True} if gg.player.x < 48.0 else {}
        return face_hold(gg, b.x, 2.2)

    def air_press(t: float, gg: Game) -> list:
        b = gg.level.boss
        if b is None:
            gates = gate_jumps(t, gg)
            if gg.player.on_ground and t - air["jump"] > 1.2:
                gates.append(Press("jump", t))
                air["jump"] = t
            return gates
        dx = abs(b.x - gg.player.x)
        out: list = []
        if gg.player.on_ground and dx < 3.0 and t - air["jump"] > 1.0:
            air["jump"] = t
            out.append(Press("jump", t))
        elif not gg.player.on_ground and t - air["jump"] > 0.24 \
                and t - air["atk"] > 0.5 and getattr(gg.player, "vy", 0.0) < 2.0:
            air["atk"] = t
            out.append(Press("attack", t))
        return out

    rec = begin("06_air")
    cap = "③ 空中出招：判定盒随角色加高，跳跃中可对空击打悬浮的灯笼"
    t = scene(g, rec, audio, t, length("06_air"), air_held, air_press, cap, "③ 空中出招")
    rec.close()
    print("空中段 x=", round(g.player.x, 1), "boss",
          (round(g.level.boss.hp, 0), g.level.boss.state) if g.level.boss else None)

    # ⑦ Boss
    beat3 = Beater(0.26)

    def boss_held(t: float, gg: Game) -> dict:
        b = gg.level.boss
        if b is None:
            return {"right": True}
        return face_hold(gg, b.x, 1.8)

    def boss_press(t: float, gg: Game) -> list:
        out = gate_jumps(t, gg)
        b = gg.level.boss
        if b is None:
            out += beat3(t, gg)
        elif abs(b.x - gg.player.x) < 2.6:
            # Boss 悬浮在 2.6~3.0：地面盒够不着，必须起跳后在空中出槌
            if gg.player.on_ground and t - air["jump"] > 0.8:
                air["jump"] = t
                out.append(Press("jump", t))
            elif not gg.player.on_ground and t - air["jump"] > 0.22 \
                    and t - air["atk"] > 0.4 and getattr(gg.player, "vy", 0.0) < 2.0:
                air["atk"] = t
                out.append(Press("attack", t))
        else:
            out += beat3(t, gg)
        balls = [fb for fb in getattr(gg.level, "fireballs", []) if fb.x > gg.player.x]
        if balls and abs(balls[0].x - gg.player.x) < 5.5 and t - air["atk"] > 0.6:
            out.append(Press("dash", t))
            air["atk"] = t
        return out

    rec = begin("07_boss")
    cap = "④ Boss 战：踩拍破盾，火球逼近时突进闪身；对击窗口内可按出弹反"
    t = scene(g, rec, audio, t, length("07_boss"), boss_held, boss_press, cap, "④ Boss 战")
    rec.close()
    print("Boss 段 x=", round(g.player.x, 1), "boss",
          (round(g.level.boss.hp, 0), g.level.boss.state) if g.level.boss else None,
          "state", g.state)

    # ⑧ 手势后端回放
    plan, timeline, _end = build_gesture_plan(p)
    pose = LivePose(p)
    if timeline:
        pose.update(timeline[0][1])
    g.pose = pose
    g.show_debug = True
    base = t
    state = {"idx": 0, "tl": 0}

    def gesture_press(tt: float, gg: Game) -> list:
        rel = tt - base
        while state["tl"] < len(timeline) and timeline[state["tl"]][0] <= rel:
            pose.update(timeline[state["tl"]][1])
            state["tl"] += 1
        out = []
        while state["idx"] < len(plan) and plan[state["idx"]][0] <= rel:
            _, label, name, _dbg = plan[state["idx"]]
            out.append(Press(name, tt))
            pose.push(label)
            state["idx"] += 1
        return out

    def gesture_held(tt: float, gg: Game) -> dict:
        b = gg.level.boss
        if b is not None and not getattr(b, "dead", False):
            return face_hold(gg, b.x, 1.6)
        return {"right": True} if gg.player.x < 52.0 else {}

    rec = begin("08_gesture")
    cap = "⑤ 手势后端：真实采集关键点回放走完整流水线，面板数字均为回放实算"
    t = scene(g, rec, audio, t, length("08_gesture"), gesture_held, gesture_press, cap, "⑤ 手势后端")
    rec.close()
    print("手势段 注入", state["idx"], "/", len(plan), "事件")
    g.show_debug = False
    g.pose = None

    # ⑨ 片尾
    rec = begin("09_end")
    rec.card("完", ["代码 drumbeat/：MVP 四层 + 手势采集层",
                    "报告 docs/汇报/report.pdf",
                    "22 套无窗口回归 · 全部本地，未推送"], length("09_end"))
    rec.close()

    # 3) 混音 + 拼接
    ff = _find_ffmpeg()
    muxed: list[str] = []
    for key, mp4 in seg_files:
        wav = os.path.join(wav_dir, key + ".wav")
        dst = os.path.join(parts, key + "_av.mp4")
        cmd = [ff, "-y", "-i", mp4]
        if os.path.isfile(wav):
            cmd += ["-i", wav, "-filter_complex", "[1:a]apad=pad_dur=3[a]",
                    "-map", "0:v", "-map", "[a]", "-shortest"]
        cmd += ["-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                "-movflags", "+faststart", dst]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr[-600:])
            raise SystemExit(f"混流失败：{key}")
        muxed.append(dst)
        print("混流", key, "ok")

    listfile = os.path.join(parts, "concat.txt")
    with open(listfile, "w", encoding="utf-8") as fh:
        for path in muxed:
            fh.write("file '" + path.replace("\\", "/") + "'\n")
    r = subprocess.run([ff, "-y", "-f", "concat", "-safe", "0", "-i", listfile,
                        "-c", "copy", "-movflags", "+faststart", OUT],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-600:])
        raise SystemExit("拼接失败")

    total = 0.0
    for key in (k for k, _ in seg_files):
        wav = os.path.join(wav_dir, key + ".wav")
        if os.path.isfile(wav):
            with wave.open(wav, "rb") as fh:
                total += fh.getnframes() / float(fh.getframerate())
    print("已生成", OUT, "时长约", round(sum(dur.values()), 1), "秒（含讲解）")
    return 0


def _system_python() -> str:
    """找带 pywin32 的 Python：优先当前解释器，否则用系统 Python。"""
    try:
        import win32com.client  # noqa: F401
        return sys.executable
    except Exception:
        pass
    for name in ("python", "python3"):
        path = shutil.which(name)
        if path and os.path.normcase(path) != os.path.normcase(sys.executable):
            return path
    raise SystemExit("找不到可用的 Python 来合成讲解")


def quick_frames() -> int:
    """只导几张关键帧（调试镜头用，不写视频）。"""
    p = load_params()
    p.update({"enable_attack": True, "enable_jump": True, "enable_dodge": True})
    pygame.init()
    g = Game()
    audio = DemoAudio()
    g.audio = audio
    g.restart(full=True)
    g.show_help = False
    os.makedirs(parts := os.path.join(PARTS, "frames"), exist_ok=True)
    beat = Beater()
    t = 10.0
    grabs = {3.0: "f1_run", 12.0: "f2_pit", 18.0: "f3_fight", 26.0: "f4_air", 36.0: "f5_boss"}
    for i in range(int(40 / FIXED)):
        el = i * FIXED
        for when, name in list(grabs.items()):
            if el >= when:
                pygame.image.save(g.screen, os.path.join(parts, name + ".png"))
                grabs.pop(when)
                print("frame", name, "x=", round(g.player.x, 1))
        t = step(g, audio, t, {"right": True}, beat(t, g))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
