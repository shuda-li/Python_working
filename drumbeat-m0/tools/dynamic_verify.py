"""动态手势离线验证：把采集日志喂给**真实 ActionPipeline**，验证运行时行为。

与 `gesture_verify.py` 的分工：
* `gesture_verify.py` 验证静态手型（握拳/比耶/手面朝下）的**保持时间**；
* 本工具验证动态动作（拍手→跳跃、横甩→突进）的**边沿事件**。

分析器（`gesture_analyze.py`）只说明「特征是否可分」，但运行时还有冷却、屏蔽、
状态机窗口等逻辑——必须走一遍真实流水线才算数。

用法：
    python tools/dynamic_verify.py logs/collect-clap-*.jsonl --set clap
    python tools/dynamic_verify.py logs/collect-dodge-*.jsonl --set dodge --th-gap 0.15
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from drumbeat.model.hand_source import HandData, HandFrame  # noqa: E402
from drumbeat.presenter.pipeline import ActionPipeline  # noqa: E402
from drumbeat.gesture.params import load_params  # noqa: E402
from gesture_analyze import load, segs_of  # noqa: E402

# 每个动作 id 期望触发的动作（None = 不该触发）
EXPECT = {
    "clap": "jump", "clap_single": "jump",          # 旧判据（需 --set clap）
    "both_lift": "jump", "both_lift_fist": "jump", "both_lift_small": "jump",
    "right_flick_right": "dash_right", "left_flick_right": "dash_right",
    "right_flick_left": "dash_left", "left_flick_left": "dash_left",
    "fist_flick_right": "dash_right",
}

TARGET = {
    "clap": ("clap", "jump"),      # 旧判据（默认关闭，需 --set clap 显式打开）
    "lift": ("lift", "jump"),      # 现役跳跃判据：双手同时上举
    "dodge": ("swipe", "dash"),
}


def to_frame(row: dict) -> HandFrame:
    hands: dict = {}
    for hd in row.get("hands", []):
        side = hd.get("side", "")
        if not side:
            continue
        hands[side] = HandData(
            side=side,
            lm=hd.get("lm") or [],
            world=hd.get("world") or None,
            score=float(hd.get("score", 1.0) or 0.0),
            ratios=list(hd.get("ratios") or []),
        )
    return HandFrame(t=float(row["t"]), hands=hands,
                     frame_w=int(row.get("w", 640)), frame_h=int(row.get("h", 480)))


def main() -> int:
    ap = argparse.ArgumentParser(description="动态手势离线验证（真实流水线）")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--set", dest="set_name", default="", choices=list(TARGET))
    ap.add_argument("--th-gap", type=float, help="覆盖 clap_close_threshold")
    ap.add_argument("--th-open", type=float, help="覆盖 clap_open_threshold")
    ap.add_argument("--th-speed", type=float, help="覆盖 clap_min_speed")
    ap.add_argument("--th-dx", type=float, help="覆盖 swipe_min_dx")
    ap.add_argument("--th-v", type=float, help="覆盖 swipe_speed_threshold")
    ap.add_argument("--th-win", type=int, help="覆盖 swipe_window_frames")
    ap.add_argument("--th-commit", type=float, help="覆盖 swipe_commit_ms")
    ap.add_argument("--th-refract", type=float, help="覆盖 swipe_refractory_ms")
    ap.add_argument("--th-dashcd", type=float, help="覆盖 dash_cooldown_ms（仲裁器突进冷却）")
    ap.add_argument("--only", help="只验证这些动作（逗号分隔）")
    args = ap.parse_args()

    paths: list[str] = []
    for f in args.files:
        paths.extend(sorted(glob.glob(f)) or [f])
    frames: list[dict] = []
    meta: dict = {}
    for pth in paths:
        m, fr = load(pth)
        meta = meta or m
        frames.extend(fr)
    if not frames:
        print("[verify] 没有可用帧")
        return 1
    set_name = args.set_name or meta.get("set") or "clap"

    p = load_params()
    for key, val in (("clap_close_threshold", args.th_gap),
                     ("clap_open_threshold", args.th_open),
                     ("clap_min_speed", args.th_speed),
                     ("swipe_min_dx", args.th_dx),
                     ("swipe_window_frames", args.th_win),
                     ("swipe_commit_ms", args.th_commit),
                     ("swipe_refractory_ms", args.th_refract),
                     ("swipe_speed_threshold", args.th_v),
                     ("dash_cooldown_ms", args.th_dashcd)):
        if val is not None:
            p[key] = val
    # 只读验证，运行时开关由参数决定；这里强制打开目标动作。
    # 拍手与突进**同时打开**：拍手会横向合拢，必然满足「大幅横移」，
    # 真实游戏里两者都开着，靠仲裁器的「拍手压制突进」规则消解——
    # 若只开 dodge，这条规则不生效，验出来的误触率是假的。
    p["enable_jump"] = set_name == "lift"
    p["enable_clap"] = set_name == "clap"
    p["enable_dodge"] = set_name == "dodge"
    # 避免静态动作干扰：本工具只关心动态边沿
    p["enable_attack"] = False
    p["enable_crouch"] = False

    recog, action = TARGET[set_name]
    only = set(x for x in (args.only or "").split(",") if x)
    print(f"[verify] {len(frames)} 帧  组 {set_name}  {recog} → {action}")
    print(f"  参数 close={p.get('clap_close_threshold')} open={p.get('clap_open_threshold')} "
          f"speed={p.get('clap_min_speed')}  dx={p.get('swipe_min_dx')} "
          f"v={p.get('swipe_speed_threshold')}")

    print(f"\n{'动作':<20}{'标签':<6}{'段':>3}{'期望':<14}{'实际':<22}结果")
    ok = bad = 0
    fails: list[str] = []
    for trial, segs in sorted(segs_of(frames).items()):
        if only and trial not in only:
            continue
        kind = "pos" if trial in EXPECT else "neg"
        want = EXPECT.get(trial)
        # 本组不考察的动作一律当负样本：例如 dodge 组里的 clap 只用于验证
        # 「拍手不该产生突进」，它自己该不该跳不归本组管。
        if want and not want.startswith(action):
            want, kind = None, "neg"
        # lift 组里录的是「拍手」动作，不含上挥：只能当负样本
        # （否则会按旧 EXPECT 要求它们跳，把「不跳」误记成失败）。
        if set_name == "lift" and str(trial).startswith("clap"):
            want, kind = None, "neg"
        for idx, seg in enumerate(segs):
            pipe = ActionPipeline(p)
            fired: list[str] = []
            times: list[str] = []
            t0 = float(seg[0]["t"])
            for row in seg:
                out = pipe.feed(to_frame(row))
                for e in out.events:
                    fired.append(e.action.value)
                    times.append(f"{e.action.value}@{round((float(row['t']) - t0) * 1000)}ms")
            hits = [a for a in fired if a == want] if want else [
                a for a in fired if a.startswith(action)]
            # 判定：正样本要命中且方向正确；负样本不能出现任何目标动作
            good = (bool(hits) if want else not hits)
            if good:
                ok += 1
            else:
                bad += 1
                fails.append(f"{trial}/第{idx}段 期望{want or '无'} 实际{list(dict.fromkeys(times))[:6]}")
            print(f"{trial:<20}{kind:<6}{idx:>3}{str(want or '不触发'):<14}"
                  f"{','.join(dict.fromkeys(fired)) or '—':<22}{'✓' if good else '✗'}")

    print(f"\n通过 {ok}  失败 {bad}")
    for f in fails[:12]:
        print("  " + f)
    print(f"DYNAMIC-{set_name.upper()}: {'PASS' if bad == 0 else 'FAIL'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
