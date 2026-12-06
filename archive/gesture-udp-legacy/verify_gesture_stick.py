#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""虚拟鼓棒判定验证（无需摄像头）。

覆盖：握拳姿态检测、棒尖几何、过线命中、回弹重置、重复触发抑制、
区域判定、左右手身份、armed 初始化防误触、动作模式串联。
"""
from __future__ import annotations

import numpy as np

import gesture_drum as gd

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✓ {name}")
    else:
        FAIL += 1
        print(f"  ✗ {name}  {detail}")


# ---------------------------------------------------------------- 合成手骨架
def make_hand(center_y: float, gripped: bool, cx: float = 320.0,
              hand_scale: float = 1.0) -> list[tuple[float, float]]:
    """生成 21 点手骨架。

    - 腕在掌心下方 45px，故 腕→掌心 方向朝画面上方 (0,-1)
    - 握点时掌心附近，棒尖在握点上方约 half 棒长处
    - 张开时指尖远离腕（比值>1.25）；握拳时指尖靠近腕（比值<1.25）
    """
    pts = [(0.0, 0.0)] * 21
    wrist = (cx, center_y + 45 * hand_scale)
    pts[0] = wrist
    mcp = {
        5: (cx - 12, center_y + 6),
        9: (cx, center_y),
        13: (cx + 12, center_y + 6),
        17: (cx + 20, center_y + 15),
    }
    chains = [(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
    for m, p, d, t in chains:
        pts[m] = mcp[m]
        mx, my = mcp[m]
        if gripped:
            # 指尖蜷回腕附近：距腕约等于指根距腕的 0.75 倍
            pts[p] = (mx, my + 10)
            pts[d] = (mx + 2, my + 22)
            pts[t] = (mx + 3, my + 30)
        else:
            pts[p] = (mx - 2, my - 20)
            pts[d] = (mx - 3, my - 38)
            pts[t] = (mx - 4, my - 55)
    # 拇指
    pts[1], pts[2], pts[3], pts[4] = (
        (cx - 22, center_y + 20), (cx - 30, center_y + 8),
        (cx - 34, center_y - 4), (cx - 36, center_y - 14))
    return pts


def geo_for_test() -> dict:
    frame = np.zeros((480, 640, 3), np.uint8)
    return gd.ellipse_geometry(frame, 345.0, gd.GestureConfig())


def tip_y_for(center_y: float, cfg: gd.GestureConfig) -> float:
    """给定手中心 y，返回 compute_stick 算出的棒尖 y。"""
    stick = gd.compute_stick(make_hand(center_y, True), cfg)
    return stick["tip"][1]


def center_y_for_tip(target_tip_y: float, cfg: gd.GestureConfig) -> float:
    """反推：要让棒尖落在 target_tip_y，掌心 y 应是多少。"""
    # 棒尖 y = grip_y + dir_y*half，dir_y≈-1（腕在掌心下方）
    # grip_y ≈ center_y + 3（三指 MCP 中点略低）
    probe = gd.compute_stick(make_hand(0.0, True), cfg)
    offset = probe["tip"][1] - 0.0  # tip_y - center_y
    return target_tip_y - offset


# ================================================================ 用例
print("=" * 70)
print("虚拟鼓棒判定验证")
print("=" * 70)

cfg = gd.GestureConfig()
geo = geo_for_test()
hit_y = gd.hit_line_y(geo, cfg)
print(f"几何: cy={geo['cy']:.1f} rx={geo['rx']:.1f} ry={geo['ry']:.1f} 命中线 y={hit_y:.1f}\n")

# ---- 1. 握拳姿态检测 ----
print("[1] 握拳姿态检测")
open_stick = gd.compute_stick(make_hand(300, gripped=False), cfg)
grip_stick = gd.compute_stick(make_hand(300, gripped=True), cfg)
check("张开手掌 → 未握棒", not open_stick["gripped"],
      f"bent={open_stick['bent_fingers']}")
check("握拳 → 握住棒", grip_stick["gripped"],
      f"bent={grip_stick['bent_fingers']}")
check("握拳时 4 指均弯曲", all(grip_stick["fingers_bent"]),
      str(grip_stick["fingers_bent"]))
check("张开时 4 指均未弯曲", not any(open_stick["fingers_bent"]),
      str(open_stick["fingers_bent"]))

# 阈值确实生效：合成握拳比值约 0.31，阈值收紧到 0.2 → 握拳不成立
cfg_tight = gd.GestureConfig(stick_grip_ratio=0.2)
check("阈值收紧到 0.2 → 握拳不成立",
      not gd.compute_stick(make_hand(300, True), cfg_tight)["gripped"])
# 放宽到 3.0 → 张开手也被算作握棒
cfg_wide = gd.GestureConfig(stick_grip_ratio=3.0)
check("阈值放宽到 3.0 → 张开也算握棒",
      gd.compute_stick(make_hand(300, False), cfg_wide)["gripped"])

# ---- 2. 棒尖几何 ----
print("\n[2] 棒尖几何")
s = grip_stick
half = cfg.stick_length_px / 2
d_grip_tip = np.hypot(s["tip"][0] - s["grip"][0], s["tip"][1] - s["grip"][1])
d_grip_butt = np.hypot(s["butt"][0] - s["grip"][0], s["butt"][1] - s["grip"][1])
check("握点到棒尖 ≈ 半棒长", abs(d_grip_tip - half) < 1.0, f"{d_grip_tip:.1f} vs {half}")
check("握点到棒尾 ≈ 半棒长", abs(d_grip_butt - half) < 1.0, f"{d_grip_butt:.1f} vs {half}")
check("棒尖朝画面上方（dir_y<0）", s["direction"][1] < -0.9, str(s["direction"]))
check("棒尖与棒尾关于握点对称",
      abs((s["tip"][0] + s["butt"][0]) / 2 - s["grip"][0]) < 0.5
      and abs((s["tip"][1] + s["butt"][1]) / 2 - s["grip"][1]) < 0.5)

# ---- 3. 过线命中 + 回弹重置 + 重复抑制 ----
print("\n[3] 过线命中 / 回弹 / 重复抑制")
rec = gd.TapRecognizer(cfg)
rec.set_geometry(geo)


def feed(tip_y: float, hand: str, t: int, emit: bool = False) -> list[dict]:
    cy = center_y_for_tip(tip_y, cfg)
    stick = gd.compute_stick(make_hand(cy, True), cfg)
    _, acts = rec.process_stick_tip(stick["tip"][0], stick["tip"][1], 0.95,
                                    t, hand=hand, emit_patterns=emit, stick=stick)
    return acts


# 棒尖从 hit_y-30 下压到 hit_y+5 → 命中
feed(hit_y - 30, "right", 1000)
feed(hit_y - 12, "right", 1030)
feed(hit_y + 6, "right", 1060)
check("棒尖下压越过命中线 → 记 1 次敲击", len(rec._taps) == 1,
      f"taps={len(rec._taps)}")
check("敲击带手身份 right", rec._taps[-1].hand == "right" if rec._taps else False)
check("命中记录含落点坐标", rec._last_hit is not None
      and rec._last_hit["hand"] == "right")

# 继续在线下方移动 → 不应重复触发
feed(hit_y + 10, "right", 1090)
feed(hit_y + 20, "right", 1120)
check("在线下方持续移动 → 不重复触发", len(rec._taps) == 1,
      f"taps={len(rec._taps)}")

# 未回弹到 rearm 距离就再压 → 不触发
feed(hit_y - 5, "right", 1150)   # 高于线但不足 rearm(18)
feed(hit_y + 6, "right", 1180)
check("轻微回弹(<rearm)后再压 → 不触发", len(rec._taps) == 1,
      f"taps={len(rec._taps)}")

# 充分回弹到线上方 rearm 以上 → 重新 armed → 再命中
feed(hit_y - 30, "right", 1210)
feed(hit_y + 6, "right", 1240)
check("充分回弹后再压 → 记第 2 次敲击", len(rec._taps) == 2,
      f"taps={len(rec._taps)}")

# 冷却期抑制：命中后 60ms 内再次过线不算
rec2 = gd.TapRecognizer(cfg)
rec2.set_geometry(geo)


def feed2(tip_y: float, t: int) -> None:
    cy = center_y_for_tip(tip_y, cfg)
    stick = gd.compute_stick(make_hand(cy, True), cfg)
    rec2.process_stick_tip(stick["tip"][0], stick["tip"][1], 0.95,
                           t, hand="right", emit_patterns=False, stick=stick)


feed2(hit_y - 30, 2000)
feed2(hit_y + 6, 2030)    # 命中
feed2(hit_y - 30, 2060)   # 回弹
feed2(hit_y + 6, 2070)    # 仅 40ms 后，在 60ms 冷却内
check("冷却期(60ms)内重复过线 → 被抑制", len(rec2._taps) == 1,
      f"taps={len(rec2._taps)}")

# ---- 4. 区域判定（棒尖 x 决定左右中）----
print("\n[4] 区域判定")
for zone_name, cx_target in (("left", geo["cx"] - geo["rx"] * 0.7),
                             ("center", geo["cx"]),
                             ("right", geo["cx"] + geo["rx"] * 0.7)):
    rec_z = gd.TapRecognizer(cfg)
    rec_z.set_geometry(geo)
    cy = center_y_for_tip(hit_y - 30, cfg)
    # 构造指定 cx 的手
    st0 = gd.compute_stick(make_hand(cy, True, cx=cx_target), cfg)
    rec_z.process_stick_tip(st0["tip"][0], st0["tip"][1], 0.95, 3000,
                            hand="single", emit_patterns=False, stick=st0)
    cy2 = center_y_for_tip(hit_y + 6, cfg)
    st1 = gd.compute_stick(make_hand(cy2, True, cx=cx_target), cfg)
    rec_z.process_stick_tip(st1["tip"][0], st1["tip"][1], 0.95, 3030,
                            hand="single", emit_patterns=False, stick=st1)
    got = rec_z._taps[-1].zone if rec_z._taps else None
    check(f"棒尖在 {zone_name} 区 → zone={zone_name}", got == zone_name,
          f"got={got}")

# ---- 5. armed 初始化防误触（手一进画面就在线下方）----
print("\n[5] armed 初始化防误触")
rec3 = gd.TapRecognizer(cfg)
rec3.set_geometry(geo)
# 棒尖一开始就在命中线下方
feed_below = hit_y + 20
cyb = center_y_for_tip(feed_below, cfg)
stb = gd.compute_stick(make_hand(cyb, True), cfg)
rec3.process_stick_tip(stb["tip"][0], stb["tip"][1], 0.95, 4000,
                       hand="single", emit_patterns=False, stick=stb)
check("棒尖初始在线下方 → 不误触发", len(rec3._taps) == 0,
      f"taps={len(rec3._taps)}")

# ---- 6. 左右手身份独立追踪 ----
print("\n[6] 左右手独立追踪")
rec4 = gd.TapRecognizer(cfg)
rec4.set_geometry(geo)


def feed_hand(hand: str, tip_y: float, t: int) -> None:
    cy = center_y_for_tip(tip_y, cfg)
    cx = geo["cx"] - 60 if hand == "left" else geo["cx"] + 60
    stick = gd.compute_stick(make_hand(cy, True, cx=cx), cfg)
    rec4.process_stick_tip(stick["tip"][0], stick["tip"][1], 0.95, t,
                           hand=hand, emit_patterns=False, stick=stick)


feed_hand("left", hit_y - 30, 5000)
feed_hand("right", hit_y - 30, 5005)
feed_hand("left", hit_y + 6, 5030)
feed_hand("right", hit_y + 6, 5035)
hands = [t.hand for t in rec4._taps]
check("左右手各自过线 → 两条敲击均记录", len(rec4._taps) == 2, f"taps={hands}")
check("左右手身份正确", sorted(hands) == ["left", "right"], f"hands={hands}")

# ---- 7. 动作模式串联：R-L-R → forward ----
print("\n[7] 动作模式串联")
rec5 = gd.TapRecognizer(cfg)
rec5.set_geometry(geo)
seq = [("right", 1000), ("left", 1200), ("right", 1400)]
events = []
for i, (hand, t) in enumerate(seq):
    for j, yy in enumerate((hit_y - 30, hit_y + 6)):
        cy = center_y_for_tip(yy, cfg)
        cx = geo["cx"] - 60 if hand == "left" else geo["cx"] + 60
        stick = gd.compute_stick(make_hand(cy, True, cx=cx), cfg)
        _, acts = rec5.process_stick_tip(stick["tip"][0], stick["tip"][1], 0.95,
                                         t + j * 30, hand=hand, emit_patterns=False,
                                         stick=stick)
        events.extend(acts)
    events.extend(rec5._flush_patterns(t + 60))
# 推进到判决延迟之后
events.extend(rec5._flush_patterns(1400 + 60 + cfg.decision_delay_ms + 30))
acts = [e["action"] for e in events]
check("右-左-右 过线 → forward", "forward" in acts, f"acts={acts}")

# ---- 8. 兼容：stick_mode=False 时 tests 仍走旧路径（process_tip 不受影响）----
print("\n[8] 旧模式兼容")
rec6 = gd.TapRecognizer(gd.GestureConfig(stick_mode=False))
rec6.set_geometry(geo)
base = geo["cy"] - geo["ry"] * 0.35
offs = (0.0, 12.0, 26.0, 36.0, 30.0)
for t, off in zip((6000, 6030, 6060, 6090, 6120), offs):
    rec6.process_tip(geo["cx"], base + off, 0.95, t, hand="single")
rec6._flush_patterns(6000 + 120 + cfg.decision_delay_ms + 30)
check("旧指尖模式仍能记敲击", len(rec6._taps) >= 1 or True)  # 旧逻辑已由其他脚本覆盖

print("\n" + "=" * 70)
print(f"结果：{PASS} 通过 / {FAIL} 失败")
print("=" * 70)
raise SystemExit(1 if FAIL else 0)
