"""炸弹爆炸震动效果验证脚本（无需显示器，纯逻辑验证）。

运行（在 drumbeat-m0/ 下）：
    .venv\\Scripts\\python.exe tools/verify_explosion_shake.py

覆盖：
1. 配置项完整且数值有效
2. 炸弹进入 blast 必发爆炸事件（与是否命中无关）
3. 命中伤害事件仍独立产生
4. 爆炸震动使用配置幅度/频率，而非全局频率
5. 震动按配置时长结束：tick 后归零，offset 为 None，画面恢复稳定
6. 重开局 clear_shake 立即回正
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drumbeat.config import DATA
from drumbeat.hud import Camera
from drumbeat.level import Bomb, Rect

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


def main() -> int:
    cfg = DATA.camera["explosion_shake"]
    glob_cfg = DATA.camera["shake"]

    # 1. 配置
    keys = ("amp_px", "dur_s", "rot_deg", "freq_x", "freq_y", "freq_rot")
    check("配置项完整", all(k in cfg for k in keys), str(list(cfg.keys())))
    check("幅度大于普通受击", float(cfg["amp_px"]) > float(glob_cfg["hit_amp_px"]))
    check("时长为正且短暂", 0.0 < float(cfg["dur_s"]) <= 0.6)
    check("爆炸频率不同于全局频率",
          float(cfg["freq_x"]) != float(glob_cfg["freq_x"])
          and float(cfg["freq_y"]) != float(glob_cfg["freq_y"]))

    # 2. 炸弹爆炸事件与命中解耦
    spec = {"x": 0.0, "y": 0.0, "w": 1.8, "h": 1.8, "damage": 22.0}
    tune = {"fuse_s": 0.2, "blast_s": 0.3, "smoke_s": 0.1, "cooldown_s": 0.5}
    bomb = Bomb(spec, tune)
    # 位于感应区内（x∈[-1.7,3.5]）但不在爆炸框内（x∈[0,1.8]）→ 触发引信但不受伤
    near_miss_box = Rect(2.5, 0.0, 0.5, 0.5)
    events = []
    for _ in range(60):                    # 0.5s > fuse_s 0.2s
        exploded, hit = bomb.update(1.0 / 120.0, near_miss_box)
        if exploded:
            events.append(("explode", hit))
    check("未命中时爆炸事件仍产生", len(events) == 1, str(events))
    check("未命中时无 hit", events and events[0][1] is False, str(events))
    check("爆炸只发一次", len(events) == 1, str(events))

    # 命中场景：玩家站在炸弹爆炸框内
    bomb2 = Bomb(spec, tune)
    on_box = Rect(0.5, 0.5, 1.0, 1.0)
    hit_events = []
    for _ in range(60):
        exploded, hit = bomb2.update(1.0 / 120.0, on_box)
        if exploded:
            hit_events.append((exploded, hit))
    check("命中时同时产生 explosion 与 hit",
          len(hit_events) == 1 and hit_events[0] == (True, True), str(hit_events))

    # 3. 震动的实际数值与频率
    cam = Camera()
    cam.explosion_shake(float(cfg["amp_px"]), float(cfg["dur_s"]), float(cfg["rot_deg"]),
                        float(cfg["freq_x"]), float(cfg["freq_y"]), float(cfg["freq_rot"]))
    check("震动状态已激活", cam.shake_t > 0.0 and cam.shake_amp > 0.0)
    check("自定义频率已写入",
          cam.shake_freq_x == float(cfg["freq_x"])
          and cam.shake_freq_y == float(cfg["freq_y"]))
    off = cam.shake_offset()
    check("震动偏移有效", off is not None and any(abs(v) > 1e-9 for v in off), str(off))
    check("偏移幅度在配置范围内",
          off is not None and abs(off[0]) <= float(cfg["amp_px"]) + 1e-6, str(off))

    # 频率确实影响相位：同一时刻、同一幅度下，改频率应得到不同的偏移序列
    cam_a = Camera()
    cam_a.explosion_shake(10.0, 1.0, 0.0, 5.0, 7.0, 9.0)
    cam_a.tick(0.07)
    off_a = cam_a.shake_offset()
    cam_b = Camera()
    cam_b.shake(10.0, 1.0, 0.0)   # 全局频率
    cam_b.tick(0.07)
    off_b = cam_b.shake_offset()
    check("爆炸频率与全局频率产生不同相位",
          off_a is not None and off_b is not None
          and abs(off_a[0] - off_b[0]) > 1e-6,
          f"explosion={off_a}, global={off_b}")

    # 4. 结束恢复稳定
    cam2 = Camera()
    dur = float(cfg["dur_s"])
    cam2.explosion_shake(float(cfg["amp_px"]), dur, float(cfg["rot_deg"]),
                         float(cfg["freq_x"]), float(cfg["freq_y"]), float(cfg["freq_rot"]))
    steps = int(dur / (1.0 / 120.0)) + 3
    for _ in range(steps):
        cam2.tick(1.0 / 120.0)
    check("时长结束后计时归零", cam2.shake_t == 0.0)
    check("时长结束后幅度归零", cam2.shake_amp == 0.0)
    check("时长结束后频率已清除", cam2.shake_freq_x is None)
    check("结束后偏移为 None（画面回正）", cam2.shake_offset() is None)

    # 5. 重开局立即回正
    cam3 = Camera()
    cam3.explosion_shake(20.0, 1.0, 1.0, 40.0, 30.0, 20.0)
    cam3.clear_shake()
    check("clear_shake 立即回正",
          cam3.shake_t == 0.0 and cam3.shake_amp == 0.0
          and cam3.shake_rot == 0.0 and cam3.shake_offset() is None)

    # 6. 旧调用不受影响
    cam4 = Camera()
    cam4.shake(5.0, 0.16, 0.35)
    check("现有 shake 调用仍工作", cam4.shake_offset() is not None)
    check("现有 shake 仍用全局频率", cam4.shake_freq_x is None)
    cam5 = Camera()
    cam5.add_shake(5.0, 0.16, 0.35)
    check("现有 add_shake 调用仍工作", cam5.shake_offset() is not None)

    print()
    print(f"结果：{PASS} 通过 / {FAIL} 失败")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
