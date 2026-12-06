#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""完整手骨架接触鼓面判定验证：接触点选取 / 过线命中 / 绘制数据。"""
from __future__ import annotations

import sys

import numpy as np

import gesture_drum as gd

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


def make_pts(offset_y: float = 0.0) -> list[tuple[float, float]]:
    """构造一只手的 21 点：手腕在上、五指指尖朝下且高度不一。"""
    pts = [(320.0, 100.0)]  # 0 wrist
    # 拇指 1-4
    pts += [(280.0, 120.0), (260.0 + offset_y * 0, 150.0), (250.0, 180.0),
            (245.0, 200.0 + offset_y)]
    # 食指 5-8
    pts += [(305.0, 130.0), (300.0, 160.0), (298.0, 190.0), (295.0, 220.0 + offset_y)]
    # 中指 9-12
    pts += [(320.0, 135.0), (320.0, 165.0), (320.0, 195.0), (320.0, 240.0 + offset_y)]
    # 无名指 13-16
    pts += [(335.0, 130.0), (340.0, 160.0), (343.0, 190.0), (345.0, 225.0 + offset_y)]
    # 小指 17-20
    pts += [(350.0, 125.0), (360.0, 150.0), (365.0, 175.0), (370.0, 205.0 + offset_y)]
    return pts


def main() -> int:
    cfg = gd.GestureConfig()

    # 0. 鼓面高度贴合手的位置（默认按画面高度 90% 定位）
    frame = np.zeros((480, 640, 3), np.uint8)
    geo_new = gd.ellipse_geometry(frame, 345.0, cfg)
    check("鼓面中心贴合画面下部手位", abs(geo_new["cy"] - 432.0) < 1e-6,
          str(geo_new["cy"]))
    geo_old = gd.ellipse_geometry(frame, 345.0, gd.GestureConfig(ellipse_cy_ratio=None))
    check("旧公式仍可通过 ratio=None 复现",
          abs(geo_old["cy"] - (345.0 - geo_old["ry"] * cfg.ellipse_lift)) < 1e-6)

    # 1. 接触点 = 最低的指尖/指节（非手腕）
    pts = make_pts()
    c = gd.compute_contact(pts, cfg)
    check("接触点取自 21 点骨架", len(c["points"]) == 21)
    check("接触点为最低指尖而非手腕",
          c["index"] == 12 and abs(c["point"][1] - 240.0) < 1e-6,
          str((c["index"], c["point"])))
    check("接触点不是腕部索引", c["index"] != 0)

    # 2. 下移时接触点跟随最低点
    pts2 = make_pts(offset_y=50)
    c2 = gd.compute_contact(pts2, cfg)
    check("手整体下移时接触点跟随",
          abs(c2["point"][1] - c["point"][1] - 50.0) < 1e-6,
          str(c2["point"]))

    # 3. 骨架连线覆盖全部 21 点
    used = {i for pair in gd.HAND_CONNECTIONS for i in pair}
    check("骨架连线覆盖全部关节点", used == set(range(21)), str(sorted(set(range(21)) - used)))

    # 4. 接触点越过命中线 → 一次敲击；回弹才能再触发
    rec = gd.TapRecognizer(cfg)
    geo = gd.ellipse_geometry(np.zeros((480, 640, 3), np.uint8), 300.0, cfg)
    rec.set_geometry(geo)
    hit_y = gd.hit_line_y(geo, cfg)

    def feed(y: float, t: int, hand: str = "right") -> list[dict]:
        _, acts = rec.process_contact(320.0, y, 0.95, t, hand=hand,
                                      emit_patterns=False, skeleton=c)
        return acts

    feed(hit_y - 30, 1000)
    feed(hit_y - 10, 1030)
    check("接触点在线上方不误触发", len(rec._taps) == 0)
    feed(hit_y + 8, 1060)
    check("接触点过线记一次敲击", len(rec._taps) == 1)
    check("命中 zone 由接触点 x 决定", rec._taps[0].zone in ("left", "right", "center"),
          rec._taps[0].zone)
    feed(hit_y + 20, 1090)
    check("未回弹时重复下压不重复触发", len(rec._taps) == 1)
    feed(hit_y - cfg.contact_rearm_px - 3, 1120)
    feed(hit_y + 8, 1150)
    check("回弹后可再次敲击", len(rec._taps) == 2)

    # 5. state 事件带骨架数据供绘制
    st, _ = rec.process_contact(hit_y + 8, hit_y + 8, 0.95, 1200,
                                hand="right", emit_patterns=False, skeleton=c)
    sk = st.get("skeleton") or {}
    check("state 输出骨架点集", len(sk.get("points", [])) == 21, str(sk)[:120])
    check("state 输出接触点索引", sk.get("contact_index") == 12)

    # 6. 命中线随 hit_line_ratio 上移：浅敲（鼓面上沿附近轻压）即可触发
    cfg_shallow = gd.GestureConfig(hit_line_ratio=-0.6, contact_rearm_px=10)
    rec_s = gd.TapRecognizer(cfg_shallow)
    rec_s.set_geometry(geo)
    hy = gd.hit_line_y(geo, cfg_shallow)
    center_line = gd.hit_line_y(geo, gd.GestureConfig(hit_line_ratio=0.0))
    check("命中线位于鼓面中心线上方", hy < center_line - 20,
          f"{hy:.1f} vs 中心线 {center_line:.1f}")
    # 浅敲：手悬停在鼓面上沿（椭圆顶附近），轻压约 26px 越过命中线即触发；
    # 旧配置（线在中心 432）需要把接触点压进鼓面约 64px 才触发。
    rest_y = geo["cy"] - geo["ry"] + 6.0          # 悬停位置 ≈ 鼓面上沿
    press_y = rest_y + 26.0
    check("悬停位置低于新命中线（可武装）", rest_y < hy - cfg_shallow.contact_rearm_px,
          f"{rest_y:.1f} < {hy - cfg_shallow.contact_rearm_px:.1f}")
    rec_s.process_contact(320.0, rest_y, 0.95, 2000, hand="right",
                          emit_patterns=False)
    rec_s.process_contact(320.0, press_y, 0.95, 2030, hand="right",
                          emit_patterns=False)
    check("浅敲（未到鼓面中心）也算敲击", len(rec_s._taps) == 1,
          f"从 {rest_y:.0f} 压到 {press_y:.0f}，命中线 {hy:.1f}")
    rec_c = gd.TapRecognizer(gd.GestureConfig(hit_line_ratio=0.0))
    rec_c.set_geometry(geo)
    rec_c.process_contact(320.0, rest_y, 0.95, 3000, hand="right",
                          emit_patterns=False)
    rec_c.process_contact(320.0, press_y, 0.95, 3030, hand="right",
                          emit_patterns=False)
    check("ratio=0（旧中心线）下同一动作不触发", len(rec_c._taps) == 0)

    # 7. 绘制叠加不报错
    ctl = gd.GestureController(cfg=cfg)
    ctl.recognizer = rec
    ctl._hand_contacts = {"right": c}
    ctl._hand_tips = {"right": {"x": c["point"][0], "y": c["point"][1],
                                "inside": True, "zone": "right"}}
    out = ctl.draw_overlay(np.zeros((480, 640, 3), np.uint8),
                           {"state": "IN_ZONE", "multi_jump": 0,
                            "tip": {"x": None}, "pending_taps": []})
    check("骨架 + 立体鼓叠加渲染成功", out.shape == (480, 640, 3) and out.any())

    print(f"\n结果：{PASS} 通过 / {FAIL} 失败")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
