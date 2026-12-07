"""映射器自测：不开摄像头，用合成的手型序列验证状态机。

为什么需要它：离线验证（`gesture_verify.py`）只能证明「在采到的那批数据上表现如何」，
边界情况（刚好卡在保持时间上、手突然离开画面、滞回区间内）必须靠构造序列来钉住。
这些用例都是「改坏了会立刻发现」的那种。

用法（在 drumbeat-m0 目录下）：
    python tools/gesture_test.py
验收标准：最后一行打印 `GESTURE: PASS`。
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drumbeat.gesture.mapping import HandPose, PoseMapper, PoseSample  # noqa: E402
from drumbeat.gesture.params import load_params  # noqa: E402

FIST = [0.82, 0.84, 0.80, 0.90]      # 握紧
HALF = [1.30, 1.32, 1.26, 1.24]      # 半握（不该触发）
OPEN = [1.70, 1.85, 1.80, 1.65]      # 张开
LOOSE = [1.35, 1.40, 1.30, 1.28]     # 握拳后松了一点（滞回区内，应保持）
THREE = [0.80, 0.85, 1.70, 1.75]     # 只有两指蜷曲（min_fingers=4 时不该触发）
PEACE = [1.73, 1.87, 1.07, 0.97]     # 比耶（取自采集数据的正样本中位）
PEACE_LOOSE = [1.45, 1.50, 1.35, 1.40]  # 比耶后手指略松（滞回区内，应保持攻击）
POINT = [1.72, 0.88, 0.68, 0.81]     # 只伸食指（不该是比耶）
THREE_UP = [1.73, 1.88, 1.83, 1.32]  # 伸三指（不该是比耶）
# 手面朝下的 (ny, |nz|)，取自 palmdown 采集数据的分位
PD_DOWN = (-0.94, 0.32)      # 掌心朝下平放（正样本中位）
PD_DOWN_LOOSE = (-0.62, 0.62)  # 略歪（滞回区内，应保持）
PD_SIDE = (-0.70, 0.75)      # 侧立（拇指朝上）：ny 与正样本重叠，靠 |nz| 挡住
PD_UP = (0.98, 0.16)         # 掌心朝上
PD_CAM = (-0.46, 0.87)       # 掌心正对摄像头
PD_RELAXED = (-0.90, 0.36)   # 自然下垂/搭在桌上：物理上就是掌心朝下 → 判据必然命中

_fails: list[str] = []
_checks = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global _checks
    _checks += 1
    if cond:
        print(f"  [ok] {name}" + (f"  ({detail})" if detail else ""))
    else:
        print(f"  [FAIL] {name}  ({detail})")
        _fails.append(name)


def hand(side: str, ratios, palm_down=None) -> HandPose:
    return HandPose(side=side, x=320.0, y=300.0, fist=False,
                    fist_ratio=sum(ratios) / len(ratios), ratios=list(ratios),
                    has_3d=True, palm_down=palm_down)


def run(seq, params=None, fps: float = 30.0):
    """seq: [(持续秒数, {side: ratios})]，返回 (mapper, 事件列表, 末帧 held)。"""
    m = PoseMapper(params or load_params())
    events: list[str] = []
    t = 0.0
    dt = 1.0 / fps
    for dur, hands in seq:
        steps = max(1, int(round(dur / dt)))
        for _ in range(steps):
            t += dt
            hs = {s: (hand(s, r[0], r[1]) if isinstance(r, tuple) else hand(s, r))
                  for s, r in hands.items()}
            for ev in m.feed(PoseSample(t=t, hands=hs)):
                events.append(ev.action)
    return m, events, dict(m.held)


def main() -> int:
    p = load_params()
    enter = float(p["fist_enter_ms"])
    exit_ms = float(p["fist_exit_ms"])

    print("握拳 → 走位")
    m, ev, held = run([(1.0, {"right": FIST, "left": OPEN})])
    check("右拳保持 → 向右走", held["right"] and not held["left"])
    check("单拳不触发满堂彩", "finisher" not in ev, f"事件={ev}")

    m, ev, held = run([(1.0, {"left": FIST, "right": OPEN})])
    check("左拳保持 → 向左走", held["left"] and not held["right"])

    print("\n进入保持时间")
    short = max(0.02, enter / 1000.0 - 0.05)
    m, ev, held = run([(short, {"right": FIST}), (0.02, {"right": OPEN})])
    check(f"握拳不足 {enter:.0f}ms 不触发", not held["right"])
    m, ev, held = run([(enter / 1000.0 + 0.05, {"right": FIST}), (0.02, {"right": OPEN})])
    check(f"握拳超过 {enter:.0f}ms 触发", held["right"])

    print("\n退出与滞回")
    m, ev, held = run([(0.5, {"right": FIST}), (0.5, {"right": LOOSE})])
    check("握拳后松到半握（滞回区内）仍保持", held["right"])
    m, ev, held = run([(0.5, {"right": FIST}),
                       (exit_ms / 1000.0 + 0.1, {"right": OPEN})])
    check("完全张开 → 停止", not held["right"])
    m, ev, held = run([(0.5, {"right": FIST}),
                       (exit_ms / 1000.0 - 0.04, {"right": OPEN}),
                       (0.05, {"right": FIST})])
    check("短暂张开又握回 → 不中断", held["right"])

    print("\n不该触发的姿势")
    m, ev, held = run([(1.0, {"right": HALF, "left": HALF})])
    check("半握不触发", not held["right"] and not held["left"])
    m, ev, held = run([(1.0, {"right": THREE, "left": OPEN})])
    check("只有两指蜷曲不触发（min_fingers=4）", not held["right"])
    m, ev, held = run([(1.0, {"right": OPEN, "left": OPEN})])
    check("双手张开不触发", not held["right"] and not held["left"])

    print("\n双拳 → 满堂彩")
    rep = float(p["finisher_repeat_ms"]) / 1000.0
    m, ev, held = run([(1.0, {"right": FIST, "left": FIST})])
    check("双拳触发满堂彩", "finisher" in ev)
    check("双拳时不再走位", not held["right"] and not held["left"])
    upper = 1 + int(1.0 / rep) + 1
    check(f"按住约 1 秒重复触发（间隔 {rep * 1000:.0f}ms）",
          2 <= ev.count("finisher") <= upper, f"实际 {ev.count('finisher')} 次")

    print("\n手丢失")
    lost = float(p["fist_lost_ms"]) / 1000.0
    m, ev, held = run([(0.5, {"right": FIST}), (lost - 0.05, {})])
    check(f"手丢失不足 {lost * 1000:.0f}ms 仍保持", held["right"])
    m, ev, held = run([(0.5, {"right": FIST}), (lost + 0.1, {})])
    check(f"手丢失超过 {lost * 1000:.0f}ms → 停止", not held["right"])

    print("\n比耶 → 攻击")
    rep = float(p["attack_autorepeat_ms"]) / 1000.0
    m, ev, held = run([(1.0, {"right": PEACE, "left": OPEN})])
    check("右手比耶 → 触发攻击", "attack" in ev, f"事件={ev}")
    check("比耶不算走位", not held["right"] and not held["left"])
    upper = 1 + int(1.0 / rep) + 1
    check(f"按住约 1 秒连击（间隔 {rep * 1000:.0f}ms）",
          2 <= ev.count("attack") <= upper, f"实际 {ev.count('attack')} 次")

    m, ev, held = run([(1.0, {"right": PEACE, "left": FIST})])
    check("右手比耶 + 左手握拳 → 边走边打",
          "attack" in ev and held["left"] and not held["right"], f"事件={ev}")

    m, ev, held = run([(1.0, {"right": PEACE, "left": PEACE})])
    check("双手比耶只出一条攻击流", ev.count("attack") <= upper, f"实际 {ev.count('attack')} 次")

    m, ev, held = run([(0.5, {"right": PEACE}), (0.5, {"right": PEACE_LOOSE})])
    check("比耶后手指略松（滞回区内）仍保持连击", held["attack"])

    print("\n不该被当成比耶的姿势")
    for name, ratios in (("只伸食指", POINT), ("伸三指", THREE_UP),
                         ("握拳", FIST), ("半握", HALF), ("张开", OPEN)):
        m, ev, held = run([(1.0, {"right": ratios, "left": ratios})])
        check(f"{name} 不触发攻击", "attack" not in ev, f"事件={ev}")

    print("\n手面朝下（下蹲）—— 判据已定，但默认关闭")
    p_on = dict(load_params())
    p_on["enable_crouch"] = True
    m, ev, held = run([(1.0, {"right": (OPEN, PD_DOWN)})], p_on)
    check("右手手面朝下 → 下蹲", held["down"])
    m, ev, held = run([(1.0, {"left": (OPEN, PD_DOWN)})], p_on)
    check("左手手面朝下 → 下蹲", held["down"])
    m, ev, held = run([(1.0, {"right": (OPEN, PD_DOWN), "left": (OPEN, PD_DOWN)})], p_on)
    check("双手朝下也只算一次下蹲", held["down"])
    m, ev, held = run([(0.5, {"right": (OPEN, PD_DOWN)}), (0.5, {"right": (OPEN, PD_DOWN_LOOSE)})],
                      p_on)
    check("略微歪斜（滞回区内）仍保持下蹲", held["down"])
    print("  不该被当成手面朝下：")
    for name, pd in (("侧立（拇指朝上）", PD_SIDE), ("掌心朝上", PD_UP),
                     ("掌心正对摄像头", PD_CAM)):
        m, ev, held = run([(1.0, {"right": (OPEN, pd)})], p_on)
        check(f"{name} 不触发下蹲", not held["down"])
    m, ev, held = run([(1.0, {"right": (OPEN, PD_RELAXED)})], p_on)
    check("自然下垂会被判成朝下（这是已知规则冲突，不是 bug）", held["down"])

    print("\n未采集验证的手势默认关闭")
    m, ev, held = run([(1.0, {"right": FIST, "left": FIST})])
    check("不产生跳跃/闪避事件", not ({"jump", "dash"} & set(ev)), f"事件={ev}")
    check("不产生下蹲（enable_crouch 默认 false）", not held["down"])
    m, ev, held = run([(1.0, {"right": (OPEN, PD_DOWN)})])
    check("默认关闭时手面朝下也不下蹲", not held["down"])

    print(f"\n共 {_checks} 项，失败 {len(_fails)} 项")
    print("GESTURE: PASS" if not _fails else "GESTURE: FAIL")
    return 0 if not _fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
