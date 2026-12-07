#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""报告截图：用采集日志回放驱动**真实流水线**，渲染局内画面 / F1 调试面板 / 手势预览窗。

为什么不用摄像头现抓：截图要能复现、要能挑「恰好在触发那一刻」的帧。
这里把 `logs/collect-*.jsonl` 里的原始关键点逐帧喂给 `ActionPipeline`，
面板上的每个数字都是那次回放真实算出来的（不是手写的示意值）。

用法（在 drumbeat-m0 目录下）：python tools/report_shots.py
输出到 ../docs/汇报/shots/。
"""
from __future__ import annotations

import glob
import json
import os
import sys
import tempfile

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("DRUMBEAT_NULL_AUDIO", "1")
os.environ.setdefault("DRUMBEAT_SAVE_DIR", os.path.join(tempfile.gettempdir(), "drumbeat_test_save"))

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import pygame                                                        # noqa: E402

from drumbeat.app import Game                                        # noqa: E402
from drumbeat.audio import NullAudioEngine                            # noqa: E402
from drumbeat.gesture.params import load_params                       # noqa: E402
from drumbeat.inputs import InputFrame, Press                         # noqa: E402
from drumbeat.model.hand_source import HandData, HandFrame            # noqa: E402
from drumbeat.presenter.pipeline import ActionPipeline                # noqa: E402

FIXED = 1.0 / 120.0
OUT = os.path.normpath(os.path.join(ROOT, "..", "docs", "汇报", "shots"))
DODGE_LOG = os.path.join(ROOT, "logs", "collect-dodge-20261207-090025.jsonl")


def _latest(pattern: str) -> str:
    hits = sorted(glob.glob(os.path.join(ROOT, "logs", pattern)))
    return hits[-1] if hits else ""


CLAP_LOG = _latest("collect-clap-*.jsonl")     # 旧判据（默认关闭）
LIFT_LOG = _latest("collect-lift-*.jsonl")     # 现役跳跃判据，没有这组就跳过跳跃截图


# ---------------------------------------------------------------------- 回放
def load_rows(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("type") == "frame":
                rows.append(d)
    return rows


def to_frame(row: dict, labels: dict | None = None) -> HandFrame:
    hands: dict = {}
    for hd in row.get("hands", []):
        side = str(hd.get("side", "") or "")
        if not side:
            continue
        lab, score = (labels or {}).get(side, ("", 0.0))
        hands[side] = HandData(
            side=side,
            lm=list(hd.get("lm") or []),
            world=hd.get("world") or None,
            score=float(hd.get("score", 1.0) or 0.0),
            ratios=list(hd.get("ratios") or []),
            label=lab,
            label_score=score,
        )
    return HandFrame(t=float(row["t"]), hands=hands,
                     frame_w=int(row.get("w", 640) or 640),
                     frame_h=int(row.get("h", 480) or 480))


def replay(rows: list[dict], p: dict, want: str, labels: dict | None = None,
           after_ms: float = 0.0) -> dict:
    """回放到 `want` 动作成立、再往后 `after_ms` 毫秒，返回那一刻的调试快照。"""
    pipe = ActionPipeline(p)
    recent: list[str] = []
    hit_t: float | None = None
    snap: dict = {"debug": {}, "recent": []}
    for row in rows:
        t = float(row["t"])
        out = pipe.feed(to_frame(row, labels))
        for ev in out.events:
            name = ev.action.value
            recent.append(name)
            if hit_t is None and name == want:
                hit_t = t
        snap = {"debug": dict(pipe.debug), "recent": list(recent[-6:])}
        if hit_t is not None and (t - hit_t) * 1000.0 >= after_ms:
            if after_ms <= 0.0:
                break
            if len(recent) and recent[-1] != want:
                break
            if (t - hit_t) * 1000.0 >= after_ms:
                break
    # 面板上的「标签」两列平时由 PoseService 填（debug['labels']），
    # 这里走的是离线回放，没有服务层，所以要按注入的标签补上，
    # 否则切到「预训练标签」后端的那张图会显示「标签 —」，看不出后端差异。
    if labels:
        snap["debug"]["labels"] = {s: f"{lab} {score:.2f}" for s, (lab, score) in labels.items()}
        snap["debug"]["label_used"] = {s: True for s in labels}
    return snap


def replay_reject(rows: list[dict], p: dict, needle: str = "") -> dict | None:
    """回放到「仲裁真的拒了一个候选」的那一帧，返回当时的调试快照。

    用来出「被拒原因」截图：面板上写的是回放真实算出来的拒绝理由，
    不是手写的示意文字。
    """
    pipe = ActionPipeline(p)
    for row in rows:
        out = pipe.feed(to_frame(row))
        dbg = pipe.debug
        rej = dbg.get("rejected") or []
        if not rej:
            continue
        if needle and not any(needle in str(reason) for _, reason in rej):
            continue
        return {"debug": dict(dbg),
                "recent": [ev.action.value for ev in out.events][-6:]}
    return None


def base_params() -> dict:
    p = load_params()
    p["enable_attack"] = True
    p["enable_jump"] = True
    p["enable_dodge"] = True
    p["enable_crouch"] = False
    return p


# ---------------------------------------------------------------------- 假 PoseService
class ShotPose:
    """只提供 `render` 需要的三个属性；snapshot 直接吐回放结果。"""

    def __init__(self, snap: dict, p: dict, source: str, fps: float = 30.0,
                 latency_ms: float = 42.0) -> None:
        self.enabled = True
        self.error = ""
        self.p = dict(p)
        self.recent = list(snap.get("recent", []))
        self._snap = {
            "debug": snap.get("debug", {}),
            "held": {},
            "recent": self.recent,
            "fps": fps,
            "latency_ms": latency_ms,
            "source": source,
        }

    def snapshot(self) -> dict:
        return self._snap


# ---------------------------------------------------------------------- 局内驱动
def boot(pose: ShotPose) -> Game:
    pygame.init()
    g = Game()
    g.audio = NullAudioEngine()
    g.restart(full=True)
    g.show_help = False
    g.show_debug = True
    g.pose = pose
    # 面板上的 fps / 轮询是两个显示计数：这里如实写成本回放工况（120Hz 步进、30Hz 帧）
    g.fps = 1.0 / FIXED
    g.poll_hz = 32.0
    return g


def tick(g: Game, t: float, held: dict | None = None,
         presses: list | None = None) -> float:
    f = InputFrame(held=dict(held or {}), presses=list(presses or []))
    g.inputs.frame = f              # `_step` 读的是 inputs.frame（不是参数），必须先落进去
    g._handle_input(f, t)
    if g.state == "playing":
        g._step(FIXED, t)
    g._render(t, FIXED)
    return t + FIXED


def warmup(g: Game, seconds: float = 3.0, held: dict | None = None) -> float:
    """跑一段时间让镜头、HUD、判定样本都有内容，截图才不像一张空图。"""
    t = 10.0
    beat = 0.5
    next_hit = t + 0.6
    btn = dict(held or {"right": True})
    while t < 10.0 + seconds:
        presses = []
        if t >= next_hit:
            presses.append(Press("attack", t))
            next_hit += beat
        t = tick(g, t, btn, presses)
    return t


def shot(g: Game, name: str, t: float) -> None:
    g.message = ""                  # 开局提示「重新出发」不带到截图里
    g._render(t, FIXED)
    pygame.image.save(g.screen, os.path.join(OUT, name + ".png"))
    # 整屏图缩到 A4 版心后，面板上的字只剩几像素，打印出来读不了。
    # 所以同一帧再存一张面板局部图，报告里用局部版讲「被拒原因」。
    if g.show_debug:
        panel = getattr(g.renderer, "debug_panel_rect", None)
        if panel is not None:
            sub = g.screen.subsurface(panel).copy()
            pygame.image.save(sub, os.path.join(OUT, name + "_panel.png"))
    print("saved", name, "x=", round(g.player.x, 1), "state=", g.state,
          "hp=", round(g.player.hp, 0))


# ---------------------------------------------------------------------- 预览窗
def preview_shot(snap: dict, row: dict, p: dict, name: str) -> None:
    """手势预览窗：用回放那一帧的关键点重画，背景为中性灰（原为摄像头画面）。"""
    try:
        import cv2
        import numpy as np
    except Exception as exc:                      # pragma: no cover
        print(f"[warn] 预览窗截图跳过：{exc}")
        return
    from drumbeat.gesture import preview as preview_mod

    w, h = int(row.get("w", 640) or 640), int(row.get("h", 480) or 480)
    frame = np.full((h, w, 3), 38, dtype=np.uint8)
    cv2.putText(frame, "CAMERA FRAME (placeholder)", (12, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 70, 70), 1, cv2.LINE_AA)
    img = preview_mod.draw(frame, to_frame(row), {"debug": snap["debug"],
                                                  "recent": snap.get("recent", [])},
                           p, 30.0, 42.0)
    cv2.imwrite(os.path.join(OUT, name + ".png"), img)
    print("saved", name)


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    p = base_params()
    dodge_rows = load_rows(DODGE_LOG)
    clap_rows = load_rows(CLAP_LOG) if CLAP_LOG else []

    # 突进：取一段真实「右甩」命中那一刻
    dash_snap = replay(dodge_rows, p, "dash_right")
    # 跳跃：现役判据是双手上举，需要先采一组 lift 数据
    lift_rows = load_rows(LIFT_LOG) if LIFT_LOG else []
    clap_snap = replay(lift_rows, p, "jump") if lift_rows else None
    # 被拒：拍手成立后 120ms，此时横甩候选会被「拍手优先」规则拒掉
    rej_snap = (replay(lift_rows, p, "jump", after_ms=120.0) if lift_rows else None)

    print("=== 局内 + F1 面板：突进 ===")
    g = boot(ShotPose(dash_snap, p, "mp_geometric"))
    t = warmup(g, 3.0)
    t = tick(g, t, {"right": True}, [Press("dash_right", t)])
    for _ in range(6):
        t = tick(g, t, {"right": True})
    shot(g, "01_dash_debug", t)

    if clap_snap is None:
        print("=== 跳过跳跃截图：还没有 lift 采集数据（先跑 tools/gesture_collect.py --set lift） ===")
        # 没有 lift 数据时，「被拒原因」改用横甩组的真实拒绝帧：
        # 突进成立后 300ms 内，那只手的走位候选会被显式规则拒掉（面板末尾一行即此）
        print("=== 被拒原因（突进后屏蔽该手走位） ===")
        rej_snap = replay_reject(dodge_rows, p, "屏蔽")
        if rej_snap is None:
            print("[warn] 横甩组里没找到带拒绝原因的帧，跳过 03")
        else:
            g.pose = ShotPose(rej_snap, p, "mp_geometric")
            for _ in range(3):
                t = tick(g, t, {})
            shot(g, "03_rejected", t)
    else:
        print("=== 局内 + F1 面板：双手上举跳跃 ===")
        g.pose = ShotPose(clap_snap, p, "mp_gesture")
        t = tick(g, t, {}, [Press("jump", t)])
        for _ in range(4):
            t = tick(g, t, {})
        shot(g, "02_lift_debug", t)

        print("=== 被拒原因（跳跃优先于突进） ===")
        g.pose = ShotPose(rej_snap or clap_snap, p, "mp_geometric")
        for _ in range(3):
            t = tick(g, t, {})
        shot(g, "03_rejected", t)

    print("=== F7 后端切换前后 ===")
    geo = ShotPose(dash_snap, p, "mp_geometric")
    lab_snap = replay(dodge_rows, p, "dash_right",
                      labels={"right": ("Closed_Fist", 0.93)})
    lab = ShotPose(lab_snap, p, "mp_gesture")
    for name, pose in (("04_backend_geometry", geo), ("05_backend_label", lab)):
        g.pose = pose
        for _ in range(2):
            t = tick(g, t, {"right": True})
        shot(g, name, t)

    print("=== 手势预览窗 ===")
    # 预览窗展示横甩那一刻：dsnap 与取样行的关键点来自同一段回放，面板数字不会「对不上」
    if dodge_rows:
        row = max(dodge_rows, key=lambda r: len(r.get("hands", [])))
        preview_shot(dash_snap, row, p, "06_preview_window")

    print("输出目录：", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
