"""回放一局手势日志（v2），用**当前参数**重新判定，看会触发什么。

和 `gesture_verify.py` 的区别：verify 回放的是采集日志（有动作标签，能算命中率）；
这里回放的是实际对局日志（没有标签），回答的是「这一局里，如果换成新阈值会怎样」。

日志里存的是**原始四指比值**而不是判定结果，所以换阈值不用重跑一局。
旧版（v1，存 dx/dy 位移）日志在手型方案下已经没有意义，会直接报错提示。

用法（在 drumbeat-m0 目录下）：
    python tools/gesture_replay.py                      # 回放最新一局
    python tools/gesture_replay.py logs/gesture-xxx.jsonl
    python tools/gesture_replay.py logs/gesture-xxx.jsonl --th 1.05 --enter 100
"""
from __future__ import annotations

import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drumbeat.gesture import shapes  # noqa: E402
from drumbeat.gesture.mapping import HandPose, PoseMapper, PoseSample  # noqa: E402
from drumbeat.gesture.params import load_params  # noqa: E402


def latest_log() -> str:
    files = sorted(glob.glob(os.path.join("logs", "gesture-*.jsonl")), reverse=True)
    for f in files:
        if os.path.getsize(f) > 1024:
            return f
    if files:
        return files[0]
    raise SystemExit("logs/ 下没有 gesture-*.jsonl，先跑一局手势模式")


def load_rows(path: str) -> tuple[dict, list[dict]]:
    meta: dict = {}
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("type") == "meta":
                meta = d
            else:
                rows.append(d)
    return meta, rows


def to_sample(row: dict, th: float, mf: int) -> PoseSample:
    hands: dict[str, HandPose] = {}
    for side, key in (("left", "l"), ("right", "r")):
        v = row.get(key)
        if not isinstance(v, list) or len(v) < 4:
            continue
        ratios = [float(x) for x in v[:4]]
        has_3d = bool(v[4]) if len(v) > 4 else True
        hands[side] = HandPose(
            side=side, x=320.0, y=300.0,
            fist=shapes.is_fist(ratios, th, mf),
            fist_ratio=sum(ratios) / 4.0,
            ratios=ratios, has_3d=has_3d,
        )
    return PoseSample(t=row["t"], hands=hands)


def main(argv: list[str]) -> int:
    path = ""
    overrides: dict[str, float] = {}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--th":
            overrides["fist_ratio_threshold"] = float(argv[i + 1]); i += 2
        elif a == "--exit-th":
            overrides["fist_exit_ratio_threshold"] = float(argv[i + 1]); i += 2
        elif a == "--enter":
            overrides["fist_enter_ms"] = float(argv[i + 1]); i += 2
        elif a.startswith("-"):
            raise SystemExit(f"未知参数 {a}")
        else:
            path = a; i += 1
    path = path or latest_log()
    meta, rows = load_rows(path)
    if not rows:
        raise SystemExit("日志里没有样本")
    if meta.get("v") != 2:
        raise SystemExit("[err] 这是旧版位移日志（v1），手型方案下无法回放。"
                         "请用 --pose 重新跑一局生成 v2 日志。")

    p = load_params()
    p.update(overrides)
    th = float(p["fist_ratio_threshold"])
    mf = int(p["fist_min_fingers"])
    m = PoseMapper(p)

    walk = {"left": 0.0, "right": 0.0}
    both = 0.0
    counts: dict[str, int] = {}
    prev_t = rows[0]["t"]
    for row in rows:
        for ev in m.feed(to_sample(row, th, mf)):
            counts[ev.action] = counts.get(ev.action, 0) + 1
        dt = max(0.0, row["t"] - prev_t)
        prev_t = row["t"]
        if m.debug.get("held_left"):
            walk["left"] += dt
        if m.debug.get("held_right"):
            walk["right"] += dt
        if m.debug.get("both_fist"):
            both += dt

    dur = rows[-1]["t"] - rows[0]["t"]
    print(f"回放 {os.path.basename(path)}  样本 {len(rows)}  时长 {dur:.0f}s")
    print(f"参数 比值<{th} ×{mf}指  进入{p['fist_enter_ms']:.0f}ms  "
          f"退出阈值{p['fist_exit_ratio_threshold']}  退出{p['fist_exit_ms']:.0f}ms\n")
    print(f"向左走 {walk['left']:.1f}s   向右走 {walk['right']:.1f}s   双拳 {both:.1f}s")
    print("触发动作：" + ("  ".join(f"{k}×{v}" for k, v in counts.items()) or "无"))
    if not counts and walk["left"] + walk["right"] < 1.0:
        print("\n这一局几乎什么都没触发 —— 要么没做握拳动作，要么握得太松。"
              "\n对照预览窗的松紧条：条没过刻度线就是没握够。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
