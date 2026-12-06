#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合成时序边界测试：在 decision_delay_ms=360 下跑完整判决链，找逻辑层误判。

不依赖摄像头，全部用合成指尖轨迹驱动 TapRecognizer。
运行：
    D:/学习作业/python_training_dev/.venv/Scripts/python.exe verify_gesture_timing.py
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, ".")
import gesture_drum as gd  # noqa: E402


def make_rec(**overrides):
    cfg = gd.GestureConfig()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    rec = gd.TapRecognizer(cfg)
    frame = np.zeros((480, 640, 3), np.uint8)
    geo = gd.ellipse_geometry(frame, 345.0, cfg)
    rec.set_geometry(geo)
    return rec


def x_of(rec, zone):
    geo = rec.geo
    return {"left": geo["cx"] - geo["rx"] * 0.75,
            "center": geo["cx"],
            "right": geo["cx"] + geo["rx"] * 0.75}[zone]


def one_tap(rec, zone, t0):
    """合成一次下压→回弹敲击，返回 (动作列表, 本次敲击记录时刻)。"""
    rec.reset_tracking()
    base = rec.geo["cy"] - rec.geo["ry"] * 0.35
    offsets = (0.0, 12.0, 26.0, 36.0, 30.0)
    times = (t0, t0 + 30, t0 + 60, t0 + 90, t0 + 120)
    acts = []
    for t, off in zip(times, offsets):
        _, a = rec.process_tip(x_of(rec, zone), base + off, 0.95, t)
        acts.extend(a)
    # 回弹帧 t0+120 即 Tap 记录时刻（travel=36>=14, rebound=6>=4）
    return acts, t0 + 120


def run_timeline(taps, tail_ms=1600, lose_after_last=None, **cfg_overrides):
    """按时间线喂入若干敲击，逐帧收集动作。

    taps: [(zone, t0_ms), ...]
    lose_after_last: 最后一击记录后多少 ms 调用 lose_hand（None 表示不丢手）
    返回: (事件列表 [(ts_ms, action, params)], 每击记录时刻列表)
    """
    rec = make_rec(**cfg_overrides)
    events = []
    tap_records = []
    last_record = 0
    idle_y = rec.geo["cy"] - rec.geo["ry"] * 0.35  # 手停在椭圆上方，vy≈0 不触发
    cursor = 0
    for zone, t0 in taps:
        # 关键：两次敲击之间补空闲帧，让上一击的判决按真实帧流推进，
        # 否则判决会被推迟到下一击的第一帧，出现假的负延迟。
        for t in range(cursor + 30, t0, 30):
            _, acts = rec.process_tip(rec.geo["cx"], idle_y, 0.95, t)
            for a in acts:
                events.append((a["ts_ms"], a["action"], a["params"]))
        acts, rec_t = one_tap(rec, zone, t0)
        tap_records.append(rec_t)
        last_record = rec_t
        cursor = rec_t
        for a in acts:
            events.append((a["ts_ms"], a["action"], a["params"]))

    if lose_after_last is not None:
        # 丢手前不再推进时间，直接清空未决敲击
        rec.lose_hand(last_record)
        # 丢手后仍推进时间，确认没有滞后误报
        end = last_record + tail_ms
    else:
        end = last_record + tail_ms

    for t in range(last_record + 30, end + 1, 30):
        _, acts = rec.process_tip(rec.geo["cx"], rec.geo["cy"], 0.0, t)
        for a in acts:
            events.append((a["ts_ms"], a["action"], a["params"]))
    return events, tap_records


def fmt_events(events, tap_records):
    if not events:
        return "（无动作输出）"
    last_tap = tap_records[-1] if tap_records else 0
    lines = []
    for ts, action, params in events:
        delay = ts - last_tap
        extra = ""
        if "tap_count" in params:
            extra = f" taps={params['tap_count']}"
        if "tempo" in params:
            extra += f" tempo={params['tempo']}"
        if "tap_zones" in params:
            extra += f" zones={''.join(z[0].upper() for z in params['tap_zones'])}"
        lines.append(f"{action}(t={ts}, 末击后{delay:+d}ms{extra})")
    return "  →  ".join(lines)


def main() -> int:
    print("=" * 78)
    print("合成时序边界测试 — decision_delay_ms = 360（当前配置）")
    print("=" * 78)

    cases = [
        # (名称, taps, 期望动作序列, 备注)
        ("C1 中心单击",
         [("center", 1000)], ["attack"],
         "单击应在判决延迟后输出一次攻击"),
        ("C2 左/右单击",
         [("left", 1000)], ["left"],
         "左侧单击=左移"),
        ("C3 中心双击 200ms（中心三连已删除）",
         [("center", 1000), ("center", 1200)], ["attack"],
         "2026-12-04 定案：jump 由 RL 同时戳承担，center 双击单击兜底 attack"),
        ("C4 中心双击 600ms（超双击窗）",
         [("center", 1000), ("center", 1600)], ["attack", "attack"],
         "间隔600ms>420 双击窗：应判为两次独立单击，不合并成 jump"),
        ("C5 中心三连快 150ms（中心三连已删除）",
         [("center", 1000), ("center", 1150), ("center", 1300)], ["attack"],
         "attack/dodge/finisher 分别由 RRL/LLR/握拳承担，center 三击单击兜底"),
        ("C6 中心三连中速 300ms（中心三连已删除）",
         [("center", 1000), ("center", 1300), ("center", 1600)], ["attack"],
         "同上：单击兜底 attack"),
        ("C7 右-左-右 交替 200ms",
         [("right", 1000), ("left", 1200), ("right", 1400)], ["forward"],
         "约定顺序应触发前进"),
        ("C8 左-右-左 交替 200ms",
         [("left", 1000), ("right", 1200), ("left", 1400)], [],
         "反序超时整段丢弃，不能吐出 left 单击"),
        ("C9 右-左-右 第三击超时(1400ms跨度)",
         [("right", 1000), ("left", 1200), ("right", 2400)], ["right"],
         "超时后前两击丢弃，仅第三击独立单击；不得吐 left"),
        ("C10 左右交替仅两击",
         [("right", 1000), ("left", 1200)], [],
         "两击交替超时整段丢弃，不得误报方向单击"),
        ("C11 冷却期内重复敲击(50ms)",
         [("center", 1000), ("center", 1050)], ["attack"],
         "第二击在60ms冷却内应被抑制，只出一个攻击"),
        ("C12 敲击后立即丢手",
         [("center", 1000)], [],
         "未决敲击应被丢弃，不输出"),
        ("C13 不同区两次独立单击",
         [("center", 1000), ("right", 1800)], ["attack", "right"],
         "间隔>窗口应各判各的"),
        ("C14 右侧双击",
         [("right", 1000), ("right", 1200)], ["turn_right"],
         "右侧双击=右转"),
        ("C15 中心四连击（中心三连已删除）",
         [("center", 1000), ("center", 1150), ("center", 1300), ("center", 1450)], ["attack"],
         "单击兜底：每轮判决出一次 attack，不产出 dodge/finisher"),
    ]

    passed = 0
    failed = 0
    for name, taps, expected, note in cases:
        lose = None
        if name.startswith("C12"):
            lose = 10  # 记录后 10ms 丢手
        events, tap_records = run_timeline(taps, lose_after_last=lose)
        actions = [a for _, a, _ in events]
        ok = actions == expected
        if ok:
            passed += 1
        else:
            failed += 1
        print(f"\n[{name}]  {note}")
        print(f"  输入: {[(z, t) for z, t in taps]}")
        print(f"  输出: {fmt_events(events, tap_records)}")
        print(f"  期望: {expected}   {'✓' if ok else '✗ MISMATCH'}")

    # 判决延迟实测：单击输出时刻 - 敲击记录时刻
    events, tap_records = run_timeline([("center", 1000)])
    dt = events[0][0] - tap_records[-1]
    print("\n" + "=" * 78)
    print(f"判决延迟实测：单击输出距末击记录 = {dt} ms")
    print(f"  （decision_delay_ms=360，采样步长 30ms，误差 ±30ms 属正常）")
    print(f"结果：{passed} 通过 / {failed} 失败（共 {len(cases)}）")
    print("=" * 78)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
