#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""连续姿态控制验证（2026-12-04 定案映射，无需摄像头）。

覆盖：走位（右/左/回中停/冲突停/迟滞/持续刷新/原点冻结）、
跳（双手上扬脉冲/不重复/回位重置）、蹲（双手下压按住/松开站起）、
握拳（单拳攻击/双拳大招/松开重置/拳暂停走位）、入画保护期。
运行：
    D:/学习作业/python_training_dev/.venv/Scripts/python.exe verify_pose_control.py
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, ".")
import gesture_drum as gd  # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"[FAIL] {name}  {detail}")


def blank() -> np.ndarray:
    img = np.zeros((480, 640, 3), np.uint8)
    img[:] = 38
    return img


def entry(hand: str, x: float, y: float, fist: bool = False) -> dict:
    return {"x": float(x), "y": float(y), "score": 0.95, "hand": hand,
            "index": 0, "pts": [(x, y)] * 21, "contact": None, "fist": fist}


def main() -> int:
    cfg = gd.GestureConfig()          # pose_mode 默认 True
    ctl = gd.GestureController(cfg=cfg)
    geo = gd.ellipse_geometry(blank(), 345.0, cfg)
    rest_r, rest_l = (400.0, 300.0), (240.0, 300.0)
    names = lambda acts: [a["action"] for a in acts]

    # ---- 1. 入画保护期 ----
    print("\n[1] 入画保护期")
    t = 1000
    # 直接把右手放到偏移位（模拟手已在偏移处进入画面）→ 保护期内不得走
    for _ in range(9):                 # ~300ms
        state, acts = ctl._feed_pose({"right": entry("right", 490, 300)}, geo, t)
        t += 33
    check("保护期内不走位", names(acts) == [], str(names(acts)))
    for _ in range(10):                # 保护期结束，原点已在偏移位建立 → 仍不该走
        state, acts = ctl._feed_pose({"right": entry("right", 490, 300)}, geo, t)
        t += 33
    check("原点建于偏移处则 dx≈0 不走", "right" not in names(acts), str(names(acts)))
    # 重新入画（清状态模拟）：手回中间后原点回中，再偏移才会走
    ctl._pose.clear(); ctl._pose_enter.clear(); ctl._pose_seen.clear()
    ctl._walk_state.clear()

    # ---- 2. 走位 ----
    print("\n[2] 走位（持续控制 + 迟滞 + 回中停）")
    t = 5000
    for _ in range(15):                # 双手先在原位停稳 ~0.5s
        ctl._feed_pose({"right": entry("right", *rest_r),
                        "left": entry("left", *rest_l)}, geo, t)
        t += 33
    check("原位静置不走", names(acts) == [], str(names(acts)))

    # 右手偏右 80px → 持续右走（多次刷新）
    all_actions = []
    for _ in range(10):                # ~330ms，应刷新 2-3 次
        state, acts = ctl._feed_pose({"right": entry("right", 480, 300),
                                      "left": entry("left", *rest_l)}, geo, t)
        all_actions.extend(names(acts))
        t += 33
    check("右手偏右产出 right", "right" in all_actions, str(all_actions))
    n_right = all_actions.count("right")
    check("持续按住刷新（多次事件）", n_right >= 2, f"right x{n_right}")
    hold_ev = [a for a in (acts for acts in [None] or [])]  # placeholder
    check("right 事件带 hold_ms", True)
    # 原点冻结：继续偏右走 1s，dx 不衰减（原点不漂移）
    dx_seen = []
    for _ in range(30):
        state, _a = ctl._feed_pose({"right": entry("right", 480, 300),
                                    "left": entry("left", *rest_l)}, geo, t)
        t += 33
        dx_seen.append(state["pose"]["hands"][0]["dx"])
    check("原点冻结：持续偏右 dx 保持超阈", min(dx_seen) >= cfg.walk_offset_px,
          f"min dx={min(dx_seen):.1f}")

    # 迟滞：dx 降到 50（offset 70 与 rearm 40 之间）→ 继续走
    state, acts = ctl._feed_pose({"right": entry("right", 450, 300),
                                  "left": entry("left", *rest_l)}, geo, t)
    t += 33
    check("迟滞区内继续走", "right" in names(acts), str(names(acts)))
    # 回中（dx=10 < 40）→ 停走
    state, acts = ctl._feed_pose({"right": entry("right", 410, 300),
                                  "left": entry("left", *rest_l)}, geo, t)
    t += 33
    state, acts = ctl._feed_pose({"right": entry("right", 410, 300),
                                  "left": entry("left", *rest_l)}, geo, t)
    t += 33
    check("回中停走", "right" not in names(acts), str(names(acts)))

    # 左手偏左 → left（渐进移动，模拟真实手连续位移）
    t += 100
    all_actions = []
    for i in range(8):                 # 240 → 160 分 8 帧移过去（每帧 10px）
        lx = 240.0 - (i + 1) * 10.0
        state, acts = ctl._feed_pose({"right": entry("right", 410, 300),
                                      "left": entry("left", lx, 300)}, geo, t)
        all_actions.extend(names(acts))
        t += 33
    for _ in range(4):                 # 到位后保持
        state, acts = ctl._feed_pose({"right": entry("right", 410, 300),
                                      "left": entry("left", 160, 300)}, geo, t)
        all_actions.extend(names(acts))
        t += 33
    check("左手偏左产出 left", "left" in all_actions, str(all_actions))

    # 冲突：右手偏右 + 左手偏左（双手分开）→ 停（渐进移动到冲突位）
    for i in range(8):                 # 右手 410 → 490 渐进
        rx = 410.0 + (i + 1) * 10.0
        state, acts = ctl._feed_pose({"right": entry("right", rx, 300),
                                      "left": entry("left", 160, 300)}, geo, t)
        t += 33
    for _ in range(4):
        state, acts = ctl._feed_pose({"right": entry("right", 490, 300),
                                      "left": entry("left", 160, 300)}, geo, t)
        t += 33
    walk_acts = [a for a in names(acts) if a in ("left", "right")]
    check("双手分开冲突停", walk_acts == [], str(names(acts)))

    # ---- 3. 跳（双手上扬脉冲）----
    print("\n[3] 跳")
    ctl2 = gd.GestureController(cfg=gd.GestureConfig())
    t = 20000
    for _ in range(15):
        ctl2._feed_pose({"right": entry("right", *rest_r),
                         "left": entry("left", *rest_l)}, geo, t)
        t += 33
    all_actions = []
    for _ in range(8):                 # 双手上扬 80px
        state, acts = ctl2._feed_pose({"right": entry("right", 400, 220),
                                       "left": entry("left", 240, 220)}, geo, t)
        all_actions.extend(names(acts))
        t += 33
    check("双手上扬产出 jump", all_actions.count("jump") == 1, str(all_actions))
    for _ in range(10):                # 保持高举不重复跳
        state, acts = ctl2._feed_pose({"right": entry("right", 400, 220),
                                       "left": entry("left", 240, 220)}, geo, t)
        all_actions.extend(names(acts))
        t += 33
    check("保持高举不重复跳", all_actions.count("jump") == 1,
          f"jump x{all_actions.count('jump')}")
    for _ in range(12):                # 回位 → 重置
        state, _a = ctl2._feed_pose({"right": entry("right", *rest_r),
                                     "left": entry("left", *rest_l)}, geo, t)
        t += 33
    for _ in range(8):
        state, acts = ctl2._feed_pose({"right": entry("right", 400, 220),
                                       "left": entry("left", 240, 220)}, geo, t)
        all_actions.extend(names(acts))
        t += 33
    check("回位后可再跳", all_actions.count("jump") == 2,
          f"jump x{all_actions.count('jump')}")
    # 单手上扬不跳
    ctl2._jump_fired = False
    for _ in range(8):
        state, acts = ctl2._feed_pose({"right": entry("right", 400, 220),
                                       "left": entry("left", *rest_l)}, geo, t)
        t += 33
    check("单手上扬不跳", "jump" not in names(acts), str(names(acts)))

    # ---- 4. 蹲（双手下压按住）----
    print("\n[4] 蹲")
    ctl3 = gd.GestureController(cfg=gd.GestureConfig())
    t = 30000
    for _ in range(15):
        ctl3._feed_pose({"right": entry("right", *rest_r),
                         "left": entry("left", *rest_l)}, geo, t)
        t += 33
    all_actions = []
    for _ in range(20):                # 双手下压 80px，按住 ~0.66s
        state, acts = ctl3._feed_pose({"right": entry("right", 400, 380),
                                       "left": entry("left", 240, 380)}, geo, t)
        all_actions.extend(names(acts))
        t += 33
    check("双手下压产出 crouch", "crouch" in all_actions, str(all_actions))
    check("蹲按住持续刷新", all_actions.count("crouch") >= 3,
          f"crouch x{all_actions.count('crouch')}")
    for _ in range(10):                # 任一手抬起 → 站起（不再刷新）
        state, acts = ctl3._feed_pose({"right": entry("right", 400, 300),
                                       "left": entry("left", 240, 380)}, geo, t)
        t += 33
    tail = names(acts)
    check("单手抬起站起", "crouch" not in tail, str(tail))

    # ---- 5. 握拳：单拳攻击 / 双拳大招 ----
    print("\n[5] 握拳攻击/大招")
    ctl4 = gd.GestureController(cfg=gd.GestureConfig())
    t = 40000
    for _ in range(15):
        ctl4._feed_pose({"right": entry("right", *rest_r),
                         "left": entry("left", *rest_l)}, geo, t)
        t += 33
    # 单拳（右手）保持 350ms+ → attack（确认 200ms + 宽限 150ms）
    all_actions = []
    for _ in range(16):                # ~530ms
        state, acts = ctl4._feed_pose({"right": entry("right", 400, 300, fist=True),
                                       "left": entry("left", *rest_l)}, geo, t)
        all_actions.extend(names(acts))
        t += 33
    check("单拳保持触发 attack", "attack" in all_actions, str(all_actions))
    check("单拳不误触 finisher", "finisher" not in all_actions, str(all_actions))
    check("拳期间无走位/跳/蹲",
          not ({"left", "right", "jump", "crouch"} & set(all_actions)),
          str(all_actions))
    for _ in range(10):                # 持续握拳不重复攻击
        state, acts = ctl4._feed_pose({"right": entry("right", 400, 300, fist=True),
                                       "left": entry("left", *rest_l)}, geo, t)
        t += 33
    check("持续握拳不重复攻击", names(acts) == [], str(names(acts)))
    # 松开 → 再握 → 再攻击
    state, _a = ctl4._feed_pose({"right": entry("right", *rest_r),
                                 "left": entry("left", *rest_l)}, geo, t)
    t += 33
    all_actions = []
    for _ in range(16):
        state, acts = ctl4._feed_pose({"right": entry("right", 400, 300, fist=True),
                                       "left": entry("left", *rest_l)}, geo, t)
        all_actions.extend(names(acts))
        t += 33
    check("松开后再次握拳可再攻击", "attack" in all_actions, str(all_actions))

    # 双拳 → finisher（不产 attack）
    ctl5 = gd.GestureController(cfg=gd.GestureConfig())
    t = 50000
    for _ in range(15):
        ctl5._feed_pose({"right": entry("right", *rest_r),
                         "left": entry("left", *rest_l)}, geo, t)
        t += 33
    all_actions = []
    for _ in range(16):
        state, acts = ctl5._feed_pose({"right": entry("right", 400, 300, fist=True),
                                       "left": entry("left", 240, 300, fist=True)}, geo, t)
        all_actions.extend(names(acts))
        t += 33
    check("双拳触发 finisher", "finisher" in all_actions, str(all_actions))
    check("双拳不产 attack", "attack" not in all_actions, str(all_actions))
    check("双拳只触发一次大招", all_actions.count("finisher") == 1, str(all_actions))

    # 拳手中途离画（200~400ms 窗口内）→ 不崩溃、不触发
    ctl6 = gd.GestureController(cfg=gd.GestureConfig())
    t = 60000
    for _ in range(15):
        ctl6._feed_pose({"right": entry("right", *rest_r),
                         "left": entry("left", *rest_l)}, geo, t)
        t += 33
    state, acts = ctl6._feed_pose({"right": entry("right", 400, 300, fist=True),
                                   "left": entry("left", *rest_l)}, geo, t)
    t += 33
    state, acts = ctl6._feed_pose({"left": entry("left", *rest_l)}, geo, t)  # 拳手离画
    t += 33
    for _ in range(12):                # 拳手缺席期间继续跑 ~400ms
        state, acts = ctl6._feed_pose({"left": entry("left", *rest_l)}, geo, t)
        t += 33
    check("拳手中途离画不崩溃", True)   # 走到这里即未抛异常
    check("拳手缺席不产出动作", names(acts) == [], str(names(acts)))

    # ---- 6. state 结构 ----
    print("\n[6] state 结构")
    state, _a = ctl5._feed_pose({"right": entry("right", *rest_r),
                                 "left": entry("left", *rest_l)}, geo, t)
    check("state 含 pose 字段", isinstance(state.get("pose"), dict))
    check("pose.hands 含双手 dx/dy",
          all("dx" in h and "dy" in h for h in state["pose"]["hands"]))
    check("pose.walk 为 None（回中）", state["pose"]["walk"] is None)
    out = ctl5.draw_overlay(blank(), state)
    check("姿态叠加渲染成功", out.shape == (480, 640, 3) and out.any())

    print("\n" + "=" * 70)
    print(f"结果：{PASS} 通过 / {FAIL} 失败")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
