#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""双手双槌合成测试：镜像翻转 / 双手身份 / 双槌同步跳 / 多段跳 / 按槌转向前进。

不依赖摄像头，用合成指尖轨迹直接驱动 TapRecognizer。
运行：
    D:/学习作业/python_training_dev/.venv/Scripts/python.exe verify_gesture_two_hands.py
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, ".")
import gesture_drum as gd  # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"[PASS] {name}")
    else:
        FAIL += 1
        print(f"[FAIL] {name}  {detail}")


def make_rec(**overrides):
    cfg = gd.GestureConfig()
    cfg.two_hands = True
    cfg.mirror = True
    for k, v in overrides.items():
        setattr(cfg, k, v)
    rec = gd.TapRecognizer(cfg)
    frame = np.zeros((480, 640, 3), np.uint8)
    rec.set_geometry(gd.ellipse_geometry(frame, 345.0, cfg))
    return rec


def feed_tap(rec, hand, zone, t0):
    """只喂入一次敲击的逐帧轨迹（不判决），返回敲击记录时刻。"""
    geo = rec.geo
    x = {"left": geo["cx"] - geo["rx"] * 0.75,
         "center": geo["cx"],
         "right": geo["cx"] + geo["rx"] * 0.75}[zone]
    base = geo["cy"] - geo["ry"] * 0.35
    offs = (0.0, 12.0, 26.0, 36.0, 30.0)
    times = (t0, t0 + 30, t0 + 60, t0 + 90, t0 + 120)
    for t, off in zip(times, offs):
        rec.process_tip(x, base + off, 0.95, t, hand=hand, emit_patterns=False)
    return t0 + 120


def flush_after(rec, record_ms, extra_ms=90):
    """从敲击记录时刻推进到判决延迟之后，返回这一段的动作。"""
    acts = []
    start = record_ms + 30
    end = record_ms + rec.cfg.decision_delay_ms + extra_ms
    for t in range(start, end + 1, 30):
        acts.extend(rec._flush_patterns(t))
    return acts


def main() -> int:
    print("=" * 78)
    print("双手双槌合成测试")
    print("=" * 78)

    # 1) 双槌同步中心敲 → jump(sync=True)
    rec = make_rec()
    feed_tap(rec, "left", "center", 1000)
    feed_tap(rec, "right", "center", 1040)   # 记录时刻差 60ms <= 120
    acts = flush_after(rec, 1160)
    jumps = [a for a in acts if a["action"] == "jump"]
    check("双槌同步中心敲 → jump", len(jumps) == 1,
          f"got {[a['action'] for a in acts]}")
    if jumps:
        p = jumps[0]["params"]
        check("jump 带 sync 标记", p.get("sync") is True, str(p))
        check("jump 含双手身份", set(p.get("hands", [])) == {"left", "right"}, str(p))
        check("首跳段数=1", p.get("multi_jump") == 1, str(p))

    # 2) 单槌中心敲 → left（2026-12-04 定案：单击按手身份，左手=左移）
    #    同时验证不误判同步
    rec = make_rec()
    feed_tap(rec, "left", "center", 1000)
    acts = flush_after(rec, 1120)
    check("左槌中心敲 → left（按手身份）且不误判同步",
          [a["action"] for a in acts] == ["left"],
          str([a["action"] for a in acts]))

    # 3) 双槌同步但时间差超窗 → 不判 sync jump（可能落普通双击 jump）
    rec = make_rec(sync_window_ms=120)
    feed_tap(rec, "left", "center", 1000)
    feed_tap(rec, "right", "center", 1400)  # 记录时刻差 400ms > 120
    acts = flush_after(rec, 1520)
    sync_jumps = [a for a in acts if a["action"] == "jump" and a["params"].get("sync")]
    check("同步差超窗 → 不判 sync jump", len(sync_jumps) == 0,
          str([(a["action"], a["params"].get("sync")) for a in acts]))

    # 4) 连续多段跳：3 组同步敲击 → 段数 1,2,3
    rec = make_rec()
    all_acts = []
    for base_t in (1000, 1800, 2600):
        feed_tap(rec, "left", "center", base_t)
        rec_t = feed_tap(rec, "right", "center", base_t + 60)
        all_acts.extend(flush_after(rec, rec_t))
    jumps = [a for a in all_acts if a["action"] == "jump"]
    segs = [a["params"].get("multi_jump") for a in jumps]
    check("连续3次同步 → 段数 1,2,3", segs == [1, 2, 3], str(segs))

    # 5) 第4组同步 → 段数封顶 3
    rec = make_rec()
    all_acts = []
    for base_t in (1000, 1800, 2600, 3400):
        feed_tap(rec, "left", "center", base_t)
        rec_t = feed_tap(rec, "right", "center", base_t + 60)
        all_acts.extend(flush_after(rec, rec_t))
    segs = [a["params"].get("multi_jump") for a in all_acts if a["action"] == "jump"]
    check("第4次同步段数封顶3", segs == [1, 2, 3, 3], str(segs))

    # 6) 按鼓槌 R-L-R → forward（即使都敲在屏幕左区）
    rec = make_rec()
    for t in (1000, 1200, 1400):
        hand = "right" if t in (1000, 1400) else "left"
        feed_tap(rec, hand, "left", t)   # 全在屏幕左区
    acts = flush_after(rec, 1520)
    fwds = [x for x in acts if x["action"] == "forward"]
    check("按鼓槌 R-L-R → forward（不看屏幕区）", len(fwds) == 1,
          str([x["action"] for x in acts]))
    if fwds:
        check("forward 带 tap_hands", fwds[0]["params"].get("tap_hands") == ["right", "left", "right"],
              str(fwds[0]["params"]))

    # 7) 左槌双击 → turn_left
    rec = make_rec()
    feed_tap(rec, "left", "left", 1000)
    rec_t = feed_tap(rec, "left", "left", 1200)
    acts = flush_after(rec, rec_t)
    check("左槌双击 → turn_left",
          [x["action"] for x in acts] == ["turn_left"],
          str([x["action"] for x in acts]))

    # 8) 右槌双击 → turn_right
    rec = make_rec()
    feed_tap(rec, "right", "right", 1000)
    rec_t = feed_tap(rec, "right", "right", 1200)
    acts = flush_after(rec, rec_t)
    check("右槌双击 → turn_right",
          [x["action"] for x in acts] == ["turn_right"],
          str([x["action"] for x in acts]))

    # 9) 镜像 handedness 映射：翻转后 MediaPipe Left → 真实 right 槌
    def map_hand(mp_label, mirror):
        if mirror:
            return "right" if mp_label == "Left" else ("left" if mp_label == "Right" else "")
        return "left" if mp_label == "Left" else ("right" if mp_label == "Right" else "")
    check("镜像开启: MediaPipe Left=真实右槌", map_hand("Left", True) == "right")
    check("镜像开启: MediaPipe Right=真实左槌", map_hand("Right", True) == "left")
    check("镜像关闭: MediaPipe Left=真实左槌", map_hand("Left", False) == "left")

    # 10) 双手互不干扰：左槌敲中心时右槌悬停不误触发
    rec = make_rec()
    feed_tap(rec, "left", "center", 1000)
    for t in range(1030, 1600, 30):
        rec.process_tip(rec.geo["cx"], rec.geo["cy"] - 20, 0.9, t,
                        hand="right", emit_patterns=False)
    acts = flush_after(rec, 1120)
    check("左槌单击按手身份产出 left，右槌悬停不误触发",
          [x["action"] for x in acts] == ["left"],
          str([x["action"] for x in acts]))

    print("\n" + "=" * 78)
    print(f"结果：{PASS} 通过 / {FAIL} 失败")
    print("=" * 78)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
