"""离线验证：把采集日志喂给**真实的 PoseMapper**，看运行时会不会按预期触发。

为什么需要它：分析器算的是「单帧判据的可分性」，运行时还要叠加进入/退出保持时间、
滞回、双拳互斥这些状态机逻辑。两者不是一回事——分析器说 96.9% 命中，
不代表状态机在真实帧序列上也一样。这里直接把采集到的 21 点原始数据走一遍运行时，
逐段报告「该触发的有没有触发、不该触发的有没有误触发」。

用法（在 drumbeat-m0 目录下）：
    python tools/gesture_verify.py logs/collect-fist-*.jsonl
    python tools/gesture_verify.py logs/collect-fist-*.jsonl --th 1.25 --enter 100
    python tools/gesture_verify.py logs/collect-fist-*.jsonl --only right_fist,left_fist

标签规则与 `gesture_analyze.HAND_LABEL` 共用同一份，避免两边各写一套。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from drumbeat.gesture import shapes  # noqa: E402
from drumbeat.gesture.mapping import HandPose, PoseMapper, PoseSample  # noqa: E402
from drumbeat.gesture.params import load_params  # noqa: E402
from gesture_analyze import HAND_LABEL, label_of, load, segs_of  # noqa: E402


def to_sample(row: dict, th: float, mf: int, use_3d: bool,
              flip_left: bool = True) -> PoseSample:
    hands: dict[str, HandPose] = {}
    for hd in row.get("hands", []):
        side = hd.get("side", "")
        if not side:
            continue
        world = hd.get("world") or []
        ratios = shapes.ratios_3d(world) if (use_3d and world) else None
        has_3d = ratios is not None
        if ratios is None:
            ratios = shapes.ratios_2d(hd["lm"], row["w"], row["h"])
        lm = hd["lm"]
        px = sum(lm[k][0] for k in shapes.PALM_IDX) / len(shapes.PALM_IDX) * row["w"]
        py = sum(lm[k][1] for k in shapes.PALM_IDX) / len(shapes.PALM_IDX) * row["h"]
        hands[side] = HandPose(
            side=side, x=px, y=py,
            fist=shapes.is_fist(ratios, th, mf),
            fist_ratio=sum(ratios) / max(1, len(ratios)),
            confidence=float(hd.get("score", 1.0)),
            ratios=list(ratios), has_3d=has_3d,
            angles=shapes.curl_angles_3d(world) or [],
            palm_down=shapes.palm_down_features(world, side, flip_left),
        )
    return PoseSample(t=row["t"], hands=hands, frame_w=row["w"], frame_h=row["h"])


def main() -> int:
    ap = argparse.ArgumentParser(description="采集日志 → 真实映射器离线验证")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--set", dest="set_name", default="")
    ap.add_argument("--th", type=float, help="覆盖 fist_ratio_threshold")
    ap.add_argument("--exit-th", type=float, help="覆盖 fist_exit_ratio_threshold")
    ap.add_argument("--mf", type=int, help="覆盖 fist_min_fingers")
    ap.add_argument("--enter", type=float, help="覆盖 fist_enter_ms")
    ap.add_argument("--exit-ms", type=float, help="覆盖 fist_exit_ms")
    ap.add_argument("--only", help="只验证这些动作（逗号分隔）")
    ap.add_argument("--crouch", action="store_true",
                    help="强制打开 enable_crouch（默认关：与放松姿势冲突，见文档）")
    ap.add_argument("--pd-ny", type=float, help="覆盖 palmdown_ny_threshold")
    ap.add_argument("--pd-nz", type=float, help="覆盖 palmdown_nz_threshold")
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
    set_name = args.set_name or meta.get("set") or "fist"

    p = load_params()
    for key, val in (("fist_ratio_threshold", args.th),
                     ("fist_exit_ratio_threshold", args.exit_th),
                     ("fist_min_fingers", args.mf),
                     ("fist_enter_ms", args.enter),
                     ("fist_exit_ms", args.exit_ms)):
        if val is not None:
            p[key] = val
    for key, val in (("palmdown_ny_threshold", args.pd_ny),
                     ("palmdown_nz_threshold", args.pd_nz)):
        if val is not None:
            p[key] = val
    if args.crouch:
        p["enable_crouch"] = True
    th = float(p["fist_ratio_threshold"])
    mf = int(p["fist_min_fingers"])
    use_3d = bool(p.get("fist_use_3d", True))

    print(f"[verify] {len(frames)} 帧  组 {set_name}  "
          f"阈值 比值<{th} ×{mf}指  进入{p['fist_enter_ms']:.0f}ms "
          f"退出{p['fist_exit_ms']:.0f}ms  3D={use_3d}")
    groups = segs_of(frames)
    only = set(x for x in (args.only or "").split(",") if x)

    print(f"\n{'动作':<16}{'手侧':<6}{'标签':<5}{'段':>3}{'期望':<12}{'实际':<16}结果")
    ok = bad = warn = 0
    fails: list[str] = []
    warns: list[str] = []
    is_peace_set = set_name == "peace"
    is_pd_set = set_name == "palmdown"
    for trial, segs in groups.items():
        if only and trial not in only:
            continue
        for idx, seg in enumerate(segs):
            m = PoseMapper(p)
            held_ms = {"left": 0.0, "right": 0.0}
            peace_ms = {"left": 0.0, "right": 0.0}
            down_ms = {"left": 0.0, "right": 0.0}
            down_on: dict[str, float | None] = {"left": None, "right": None}
            both_ms = 0.0
            onset: dict[str, float | None] = {"left": None, "right": None}
            peace_on: dict[str, float | None] = {"left": None, "right": None}
            events: list[str] = []
            prev_t = seg[0]["t"]
            for row in seg:
                s = to_sample(row, th, mf, use_3d,
                              bool(p.get("palmdown_flip_left", True)))
                dt = max(0.0, row["t"] - prev_t)
                prev_t = row["t"]
                for ev in m.feed(s):
                    events.append(ev.action)
                d = m.debug
                for side, key in (("left", "held_left"), ("right", "held_right")):
                    if d.get(key):
                        held_ms[side] += dt * 1000.0
                        if onset[side] is None:
                            onset[side] = (row["t"] - seg[0]["t"]) * 1000.0
                for side in ("left", "right"):
                    if d.get("palm_down", {}).get(side):
                        down_ms[side] += dt * 1000.0
                        if down_on[side] is None:
                            down_on[side] = (row["t"] - seg[0]["t"]) * 1000.0
                for side in ("left", "right"):
                    if d.get("peace", {}).get(side):
                        peace_ms[side] += dt * 1000.0
                        if peace_on[side] is None:
                            peace_on[side] = (row["t"] - seg[0]["t"]) * 1000.0
                if d.get("both_fist"):
                    both_ms += dt * 1000.0
            for side in ("left", "right"):
                lab = label_of(set_name, trial, side)
                if lab not in ("pos", "neg"):
                    continue
                dur_ms = (seg[-1]["t"] - seg[0]["t"]) * 1000.0
                other = "right" if side == "left" else "left"
                if is_pd_set:
                    ms = down_ms[side]
                    on = down_on[side]
                    if lab == "pos":
                        expect = "朝下→下蹲"
                        got_s = f"{ms:.0f}ms 起{on:.0f}ms" if on is not None \
                            else f"{ms:.0f}ms 未识别"
                        good = ms >= 400.0
                        if not good and ms < 0.5 * dur_ms:
                            warn += 1
                            warns.append(f"{trial}/{side}/第{idx}段 只有 {ms:.0f}ms "
                                         f"朝下（整段 {dur_ms:.0f}ms）→ 采集时没按提示做，建议重采")
                            print(f"{trial:<16}{side:<6}{lab:<5}{idx:>3}{expect:<12}"
                                  f"{got_s:<16}⚠数据")
                            continue
                    else:
                        expect = "不该触发"
                        got_s = f"{ms:.0f}ms" + (f" 起{on:.0f}ms" if on is not None else "")
                        good = ms < 200.0
                        if not good and ms > 0.5 * dur_ms:
                            warn += 1
                            warns.append(f"{trial}/{side}/第{idx}段 整段 {ms:.0f}ms "
                                         f"都被判成朝下 → 采集时多半没按提示做，建议重采")
                            print(f"{trial:<16}{side:<6}{lab:<5}{idx:>3}{expect:<12}"
                                  f"{got_s:<16}⚠数据")
                            continue
                        if not good and on is not None and (on < 600.0 or on > dur_ms - 800.0) \
                                and ms < 0.5 * dur_ms:
                            warn += 1
                            warns.append(f"{trial}/{side}/第{idx}段 段{'首' if on < 600.0 else '尾'} "
                                         f"{on:.0f}ms 起误判 {ms:.0f}ms → 上下个动作的手型没换完，建议重采")
                            print(f"{trial:<16}{side:<6}{lab:<5}{idx:>3}{expect:<12}"
                                  f"{got_s:<16}⚠数据")
                            continue
                    mark = "✓" if good else "✗"
                    if good:
                        ok += 1
                    else:
                        bad += 1
                        fails.append(f"{trial}/{side}/第{idx}段 {expect} 实际 {got_s}")
                    print(f"{trial:<16}{side:<6}{lab:<5}{idx:>3}{expect:<12}{got_s:<16}{mark}")
                    continue
                if is_peace_set:
                    ms = peace_ms[side]
                    on = peace_on[side]
                    if lab == "pos":
                        expect = "比耶→攻击"
                        got_s = f"{ms:.0f}ms 起{on:.0f}ms" if on is not None \
                            else f"{ms:.0f}ms 未识别"
                        good = ms >= 400.0 and events.count("attack") >= 1
                        if not good and peace_ms[other] > 0.5 * dur_ms:
                            warn += 1
                            warns.append(f"{trial}/{side}/第{idx}段 该比{side}却整段比着"
                                         f"{other}（{peace_ms[other]:.0f}ms）→ 采集时做错手，建议重采")
                            print(f"{trial:<16}{side:<6}{lab:<5}{idx:>3}{expect:<12}"
                                  f"{got_s:<16}⚠数据")
                            continue
                        if not good and ms < 0.5 * dur_ms and ms > 0:
                            warn += 1
                            warns.append(f"{trial}/{side}/第{idx}段 只比耶了 {ms:.0f}ms"
                                         f"（整段 {dur_ms:.0f}ms）→ 采集时没按提示做，建议重采")
                            print(f"{trial:<16}{side:<6}{lab:<5}{idx:>3}{expect:<12}"
                                  f"{got_s:<16}⚠数据")
                            continue
                    else:
                        expect = "不该触发"
                        got_s = f"{ms:.0f}ms" + (f" 起{on:.0f}ms" if on is not None else "")
                        good = ms < 200.0
                        if not good and ms > 0.5 * dur_ms:
                            warn += 1
                            warns.append(f"{trial}/{side}/第{idx}段 整段 {ms:.0f}ms "
                                         f"都被判成比耶 → 采集时多半没按提示做，建议重采")
                            print(f"{trial:<16}{side:<6}{lab:<5}{idx:>3}{expect:<12}"
                                  f"{got_s:<16}⚠数据")
                            continue
                        if not good and on is not None and (on < 600.0 or on > dur_ms - 800.0) \
                                and ms < 0.5 * dur_ms:
                            warn += 1
                            warns.append(f"{trial}/{side}/第{idx}段 段{'首' if on < 600.0 else '尾'} "
                                         f"{on:.0f}ms 起误判 {ms:.0f}ms → 上下个动作的手型没换完，建议重采")
                            print(f"{trial:<16}{side:<6}{lab:<5}{idx:>3}{expect:<12}"
                                  f"{got_s:<16}⚠数据")
                            continue
                    mark = "✓" if good else "✗"
                    if good:
                        ok += 1
                    else:
                        bad += 1
                        fails.append(f"{trial}/{side}/第{idx}段 {expect} 实际 {got_s}")
                    print(f"{trial:<16}{side:<6}{lab:<5}{idx:>3}{expect:<12}{got_s:<16}{mark}")
                    continue
                if lab == "pos":
                    if trial == "both_fist":
                        expect = "双拳→满堂彩"
                        got_s = f"{both_ms:.0f}ms/{events.count('finisher')}次"
                        good = both_ms >= 400.0 and events.count("finisher") >= 1
                    else:
                        expect = "握拳→走位"
                        on = onset[side]
                        got_s = f"{held_ms[side]:.0f}ms 起{on:.0f}ms" if on is not None \
                            else f"{held_ms[side]:.0f}ms 未识别"
                        # 判据是「识别到并保持住」：录制开头往往还在从张开过渡到握拳，
                        # 用「占整段一半」当标准会把这种正常过渡误判成失败。
                        good = held_ms[side] >= 400.0
                        if not good and held_ms[other] > 0.5 * dur_ms:
                            # 该握的手没握，另一只手却整段握着 → 采集时握错了手
                            warn += 1
                            warns.append(f"{trial}/{side}/第{idx}段 该握{side}却整段握着"
                                         f"{other}（{held_ms[other]:.0f}ms）→ 采集时握错手，建议重采")
                            print(f"{trial:<16}{side:<6}{lab:<5}{idx:>3}{expect:<12}"
                                  f"{got_s:<16}⚠数据")
                            continue
                else:
                    expect = "不该触发"
                    on = onset[side]
                    got_s = f"{held_ms[side]:.0f}ms" + (f" 起{on:.0f}ms" if on is not None else "")
                    good = held_ms[side] < 200.0
                    if not good and held_ms[side] > 0.5 * dur_ms:
                        # 整段都被判成握拳：这不是判据问题，是采集时没按提示做
                        warn += 1
                        warns.append(f"{trial}/{side}/第{idx}段 整段 {held_ms[side]:.0f}ms "
                                     f"都被判成握拳 → 采集时多半没按提示做，建议重采")
                        print(f"{trial:<16}{side:<6}{lab:<5}{idx:>3}{expect:<12}{got_s:<16}⚠数据")
                        continue
                    if not good and on is not None and on < 600.0 and held_ms[side] < 700.0:
                        # 段首残留：上一个动作的手型还没换完，录制就开始了
                        warn += 1
                        warns.append(f"{trial}/{side}/第{idx}段 段首 {on:.0f}ms 起误判 "
                                     f"{held_ms[side]:.0f}ms → 上个动作的手型没换完，建议重采")
                        print(f"{trial:<16}{side:<6}{lab:<5}{idx:>3}{expect:<12}{got_s:<16}⚠数据")
                        continue
                mark = "✓" if good else "✗"
                if good:
                    ok += 1
                else:
                    bad += 1
                    fails.append(f"{trial}/{side}/第{idx}段 {expect} 实际 {got_s}")
                print(f"{trial:<16}{side:<6}{lab:<5}{idx:>3}{expect:<12}{got_s:<16}{mark}")

    print(f"\n通过 {ok} / 失败 {bad} / 数据问题 {warn}")
    if fails:
        print("失败明细：")
        for f in fails:
            print(f"  · {f}")
    if warns:
        print("数据问题（不是判据的锅）：")
        for f in warns:
            print(f"  · {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
