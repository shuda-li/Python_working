"""横甩（突进）阈值扫参：直接在**真实的 SwipeRecognizer** 上跑网格。

为什么要单独一个工具：
* `gesture_analyze.py` 只报「瞬时峰值速度」，而运行时判据是「N 帧净位移 ÷ 时间跨度」，
  两者量纲与统计口径都不同，分析器给出的推荐值不能直接当阈值用；
* `dynamic_verify.py` 走完整流水线，适合验收，但一次只验一组参数，扫网格太慢。

所以这里绕开流水线、只实例化 `SwipeRecognizer`，参数网格逐组回放全部采集段，
把三种错误分开统计：漏检（漏）、方向错（反向蓄力被当成甩）、负样本误触。

用法：
    python tools/swipe_sweep.py logs/collect-dodge-*.jsonl
    python tools/swipe_sweep.py logs/collect-dodge-*.jsonl --top 15
"""
from __future__ import annotations

import argparse
import glob
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from drumbeat.gesture.params import load_params              # noqa: E402
from drumbeat.presenter.features import palm_center_norm        # noqa: E402
from drumbeat.presenter.recognizers.swipe import SwipeRecognizer  # noqa: E402
from dynamic_verify import to_frame                           # noqa: E402
from gesture_analyze import load, segs_of                     # noqa: E402

# 期望方向：正样本必须有方向；不在表里的都当负样本（dodge 组里 clap/fist_hold 是负例）
WANT = {
    "right_flick_right": "right",
    "left_flick_right": "right",
    "right_flick_left": "left",
    "left_flick_left": "left",
    "fist_flick_right": "right",
}


def run_seg(seg: list[dict], p: dict, detail: list | None = None,
            stat: dict | None = None) -> list[str]:
    """回放一段，返回识别器实际产出的方向序列（如 ['right'] / ['left','right'] / []）。

    `detail` 非空时把每次触发的「相对该段起点的毫秒数 + 主导位移 / 直线度」追加进去，
    用来判断误触到底是「蓄力反向」还是「真的甩反了」。
    `stat` 非空时记录本段各手见过的最大 |dx| 与最大 |v|——漏检时段靠它看是
    「数据里本来就没有大幅移动」还是「判据卡住了」。
    """
    rec = SwipeRecognizer(p)
    out: list[str] = []
    t0 = float(seg[0]["t"])
    peak: dict = {}
    series: dict = {s: [] for s in ("left", "right")}
    for row in seg:
        fr = to_frame(row)
        for s in ("left", "right"):
            hand = fr.hands.get(s)
            if hand is not None:
                series[s].append((fr, palm_center_norm(hand)[0]))
        dets = rec.update(fr)
        dbg = rec.debug()
        for s in ("left", "right"):
            d_x = abs(dbg.get(f"swipe_dx_{s}", 0.0))
            v_x = abs(dbg.get(f"swipe_v_{s}", 0.0))
            cur = peak.setdefault(s, [0.0, 0.0])
            cur[0] = max(cur[0], d_x)
            cur[1] = max(cur[1], v_x)
        for d in dets:
            out.append("right" if d.action.value.endswith("right") else "left")
            if detail is not None:
                detail.append((round((float(row["t"]) - t0) * 1000), out[-1],
                               round(dbg.get(f"swipe_best_{d.side}", 0.0), 3),
                               round(dbg.get(f"swipe_dx_{d.side}", 0.0), 2),
                               round(dbg.get(f"swipe_direct_{d.side}", 0.0), 2),
                               d.side))
    if stat is not None:
        stat.update({s: (round(v[0], 2), round(v[1], 2)) for s, v in peak.items()})
        # 独立于识别器再算一次「窗口内路径长度峰值」：若净位移小、路径也小，
        # 说明这段录像里手本来就没大幅度移动（采集执行问题，不是判据问题）。
        n = max(2, int(p.get("swipe_window_frames", 5)))
        for s in ("left", "right"):
            xs = [(float(fr.t), x) for fr, x in series.get(s, [])]
            best = 0.0
            for i in range(len(xs) - n + 1):
                seg_x = xs[i: i + n]
                path = sum(abs(seg_x[k][1] - seg_x[k - 1][1]) for k in range(1, len(seg_x)))
                best = max(best, path)
            stat[f"{s}_path"] = round(best, 2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="横甩阈值扫参（真实识别器）")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--diag", action="store_true",
                    help="用 --use 指定的参数逐段打印触发明细（ms/方向/dx/v/直线度/手）")
    ap.add_argument("--use", default="",
                    help="诊断用参数组合：N,min_dx,speed,direct（逗号分隔）")
    args = ap.parse_args()

    paths: list[str] = []
    for f in args.files:
        paths.extend(sorted(glob.glob(f)) or [f])
    frames: list[dict] = []
    for pth in paths:
        _meta, fr = load(pth)
        frames.extend(fr)
    segs = segs_of(frames)

    items: list[tuple[str, str, list[dict]]] = []   # (trial, kind, rows)
    for trial, group in sorted(segs.items()):
        kind = "pos" if trial in WANT else "neg"
        for seg in group:
            items.append((trial, kind, seg))
    n_pos = sum(1 for _t, k, _s in items if k == "pos")
    n_neg = sum(1 for _t, k, _s in items if k == "neg")
    print(f"[sweep] {len(frames)} 帧  段 正 {n_pos} / 负 {n_neg}")

    base = load_params()
    base["enable_dodge"] = True

    if args.diag:
        keys_all = ["swipe_window_frames", "swipe_min_dx", "swipe_speed_threshold",
                    "swipe_min_directness", "swipe_commit_ms"]
        vals = [float(v) for v in args.use.split(",")] if args.use else [5, 0.18, 1.2, 0.6, 70]
        keys = keys_all[: len(vals)]
        p = dict(base)
        p.update({k: (int(v) if k == "swipe_window_frames" else v)
                  for k, v in zip(keys, vals)})
        print("[diag] " + "  ".join(f"{k}={p[k]}" for k in keys))
        for trial, kind, seg in sorted(items, key=lambda x: (x[0], x[1])):
            det: list = []
            stat: dict = {}
            got = run_seg(seg, p, det, stat)
            want = WANT.get(trial)
            mark = "✓" if (want in got if want else not got) else "✗"
            pk = "  ".join(f"{s}:dx{v[0]:.2f}/v{v[1]:.1f}" for s, v in sorted(stat.items())
                            if isinstance(v, tuple))
            pk += "  " + "  ".join(f"{s}_path={v}" for s, v in sorted(stat.items())
                                   if s.endswith("_path"))
            print(f"  {trial:<18}{kind:<4}{mark}  触发 {len(det):>2}  峰值 {pk}")
            if det:
                print("        " + "  ".join(
                    f"[{ms:+5d}ms {d} best={dx:+.2f} dx={v:+.2f} dir={di:.2f} {side}]"
                    for ms, d, dx, v, di, side in det[:4]))
        return 0

    grid = {
        "swipe_window_frames": [3, 4, 5, 6, 7],
        "swipe_min_dx": [0.10, 0.13, 0.16, 0.20, 0.24],
        "swipe_speed_threshold": [0.8, 1.2, 1.6, 2.0],
        "swipe_min_directness": [0.7, 0.85],
        "swipe_commit_ms": [60.0, 90.0, 120.0],
    }
    keys = list(grid)
    results: list[tuple] = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        p = dict(base)
        p.update(dict(zip(keys, combo)))
        hit = miss = wrong = fp = 0
        for trial, kind, seg in items:
            got = run_seg(seg, p)
            if kind == "pos":
                want = WANT[trial]
                if want in got:
                    hit += 1
                    if any(g != want for g in got):
                        wrong += 1          # 命中但伴随反向误触
                elif got:
                    wrong += 1              # 只触发了反方向
                else:
                    miss += 1
            else:
                if got:
                    fp += 1
        # 打分：漏检与误触同权，方向错更重
        score = hit - 1.5 * miss - 2.0 * wrong - 1.5 * fp
        results.append((score, hit, miss, wrong, fp, combo))

    results.sort(key=lambda r: (-r[0], -r[1], r[2] + r[3] + r[4]))
    print(f"\n{'得分':>6} {'命中':>7} {'漏':>4} {'方向错':>6} {'误触':>4}   "
          f"N / min_dx / speed / direct / commit")
    for score, hit, miss, wrong, fp, combo in results[: args.top]:
        c = dict(zip(keys, combo))
        print(f"{score:>6.1f} {hit:>4}/{n_pos:<3} {miss:>4} {wrong:>6} {fp:>4}   "
              f"{c['swipe_window_frames']} / {c['swipe_min_dx']:.2f} / "
              f"{c['swipe_speed_threshold']:.1f} / {c['swipe_min_directness']:.2f} / "
              f"{c['swipe_commit_ms']:.0f}")

    best = results[0][5]
    print("\n当前参数： " + "  ".join(f"{k}={base.get(k)}" for k in keys))
    print("最佳参数： " + "  ".join(f"{k}={v}" for k, v in zip(keys, best)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
