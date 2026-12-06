#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""手势击鼓控制器纯逻辑验证（不需要摄像头）。

运行（用工作区已有 OpenCV/MediaPipe 环境）：
    D:/学习作业/python_training_dev/.venv/Scripts/python.exe verify_gesture_drum.py
"""
from __future__ import annotations

import json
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
    for k, v in overrides.items():
        setattr(cfg, k, v)
    rec = gd.TapRecognizer(cfg)
    frame = np.zeros((480, 640, 3), np.uint8)
    geo = gd.ellipse_geometry(frame, 345.0, cfg)
    rec.set_geometry(geo)
    return rec


def feed_tap(rec: gd.TapRecognizer, x: float, t0: int) -> tuple[list[dict], int]:
    """合成一次向下敲击：快速下压到低点后回弹。"""
    rec.reset_tracking()
    base = rec.geo["cy"] - rec.geo["ry"] * 0.35
    offsets = (0.0, 12.0, 26.0, 36.0, 30.0)
    times = (t0, t0 + 30, t0 + 60, t0 + 90, t0 + 120)
    actions: list[dict] = []
    for t, off in zip(times, offsets):
        _, acts = rec.process_tip(x, base + off, 0.95, t)
        actions.extend(acts)
    return actions, times[-1]


def settle(rec: gd.TapRecognizer, until_ms: int, x: float = 320.0) -> list[dict]:
    """推进时间但不产生新敲击，让判决窗口到期。"""
    actions: list[dict] = []
    y = rec.geo["cy"]
    for t in range(until_ms - 120, until_ms + 1, 30):
        _, acts = rec.process_tip(x, y, 0.0, t)
        actions.extend(acts)
    return actions


def run_case(name: str, taps: list[tuple[str, int]], expected: str, **cfg_overrides) -> None:
    rec = make_rec(**cfg_overrides)
    geo = rec.geo
    x_map = {"left": geo["cx"] - geo["rx"] * 0.75,
             "center": geo["cx"],
             "right": geo["cx"] + geo["rx"] * 0.75}
    all_actions: list[dict] = []
    last = 0
    for zone, t0 in taps:
        acts, last = feed_tap(rec, x_map[zone], t0)
        all_actions.extend(acts)
    all_actions.extend(settle(rec, last + 550))
    names = [a["action"] for a in all_actions]
    check(name, names == [expected], f"got {names}, expected [{expected}]")


def main() -> int:
    # 1. 桌面识别
    img = np.zeros((480, 640, 3), np.uint8)
    cv2_line_y = 345
    img[cv2_line_y - 1:cv2_line_y + 2, :] = (255, 255, 255)
    cfg = gd.GestureConfig()
    y = gd.detect_desk_y(img, cfg)
    check("水平桌面线识别", abs(y - cv2_line_y) <= 14, f"detected={y:.1f}")

    # 2. 椭圆几何与分区（显式关掉按画面高度定位，单测旧公式）
    geo = gd.ellipse_geometry(img, 345.0, gd.GestureConfig(ellipse_cy_ratio=None))
    check("椭圆底边贴桌面", abs((geo["cy"] + geo["ry"]) - (345.0 - geo["ry"] * cfg.ellipse_lift + geo["ry"])) < 1e-6)
    check("椭圆中心水平居中", abs(geo["cx"] - 320.0) < 1e-6)
    check("左侧分区", gd.classify_tip(210, 300, geo, cfg)[1] == "left")
    check("中心分区", gd.classify_tip(320, 300, geo, cfg)[1] == "center")
    check("右侧分区", gd.classify_tip(430, 300, geo, cfg)[1] == "right")
    check("区域外判定", gd.classify_tip(50, 300, geo, cfg)[0] is False)

    # 3. 单次中心敲击 → 攻击
    run_case("单击中心 → attack", [("center", 1000)], "attack")

    # 4. 区域外敲击不触发
    rec = make_rec()
    acts, last = feed_tap(rec, 50.0, 1000)
    acts += settle(rec, last + 400, x=50.0)
    check("区域外敲击不触发", [a["action"] for a in acts] == [], str([a["action"] for a in acts]))

    # 5. 普通移动（低速）不触发
    rec = make_rec()
    rec.lose_hand(1000)
    base = rec.geo["cy"] - rec.geo["ry"] * 0.35
    acts = []
    for i, t in enumerate(range(1000, 1500, 60)):
        _, a = rec.process_tip(320.0, base + i * 1.5, 0.95, t)
        acts.extend(a)
    acts += settle(rec, 1600)
    check("普通移动不触发", acts == [], str([a["action"] for a in acts]))

    # 6. 双击中心（中心三连已删除，jump 由 RL 同时戳承担）→ 单击兜底 attack
    run_case("双击中心 → attack（单击兜底）", [("center", 1000), ("center", 1250)], "attack")

    # 7. 双击左侧 → 左转，且不先报左移
    run_case("双击左侧 → turn_left", [("left", 1000), ("left", 1250)], "turn_left")
    run_case("双击右侧 → turn_right", [("right", 1000), ("right", 1250)], "turn_right")

    # 8. 右-左-右交替 → 持续前进（间隔需小于判决窗口）
    run_case("右-左-右交替 → forward",
             [("right", 1000), ("left", 1200), ("right", 1400)], "forward")

    # 8b. 左-右-左交替 → 不再触发前进（用户约定仅认右-左-右顺序）
    rec = make_rec()
    geo = rec.geo
    x_map = {"left": geo["cx"] - geo["rx"] * 0.75,
             "right": geo["cx"] + geo["rx"] * 0.75}
    all_actions = []
    last = 0
    for zone, t0 in [("left", 1000), ("right", 1200), ("left", 1400)]:
        acts, last = feed_tap(rec, x_map[zone], t0)
        all_actions.extend(acts)
    all_actions.extend(settle(rec, last + 550))
    names = [a["action"] for a in all_actions]
    check("左-右-左不触发前进", "forward" not in names, f"got {names}")

    # 9. 中心三连已删除：attack/dodge/finisher 分别由 RRL/LLR/握拳承担
    run_case("center 三击 → 单击兜底 attack",
             [("center", 1000), ("center", 1150), ("center", 1300)], "attack")

    # 10. 事件结构
    rec = make_rec()
    acts, last = feed_tap(rec, 320.0, 1000)
    acts += settle(rec, last + 400)
    ev = acts[0]
    check("事件 schema", ev["schema"] == gd.SCHEMA and ev["type"] == "action")
    check("事件含状态/参数/置信度",
          all(k in ev for k in ("action", "params", "confidence", "event_id", "ts_ms")))
    check("置信度在 0..1", 0.0 <= ev["confidence"] <= 1.0, str(ev["confidence"]))
    check("参数含位置与连击次数",
          "position" in ev["params"] and "tap_count" in ev["params"])

    # 11. 无手时清空跟踪，不误触发
    rec = make_rec()
    feed_tap(rec, 320.0, 1000)
    rec.lose_hand(1300)
    check("无手状态为 NO_HAND", rec.state == gd.STATE_NO_HAND)
    acts = settle(rec, 1800)
    check("无手期间不输出动作", acts == [], str([a["action"] for a in acts]))

    # 12. 重复触发抑制：一次敲击只产生一个动作
    rec = make_rec()
    acts, last = feed_tap(rec, 320.0, 1000)
    acts += settle(rec, last + 1200)
    check("一次敲击只出一个动作", len(acts) == 1, str([a["action"] for a in acts]))

    print(f"\n结果：{PASS} 通过 / {FAIL} 失败")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
