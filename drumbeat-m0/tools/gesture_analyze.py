"""采集数据分析：读 `logs/collect-*.jsonl` → 各手势的特征分布 + 推荐阈值。

为什么从原始 21 点现算特征，而不是读采集时存好的：判据会改（这轮已从「位移」整体
换成「手型」），现算就能反复试新判据，不用重采。

用法（在 drumbeat-m0 目录下）：
    python tools/gesture_analyze.py logs/collect-fist-*.jsonl
    python tools/gesture_analyze.py logs/collect-fist-*.jsonl --set fist
    python tools/gesture_analyze.py --list          # 看支持哪些组

输出：每个动作的样本量/检出率/特征分位数，然后对目标手势扫阈值，
      给出「命中正样本 % / 误判负样本 %」对照表和推荐值。
判据约定（与采集器、tracker 一致）：
    ratios[i] = 指尖到腕距离 ÷ 指根到腕距离（食/中/环/小），480p 归一
    ny = 掌心法向量 y 分量（腕→食指根 × 腕→小指根），**按手侧校正符号**
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drumbeat.gesture import shapes  # noqa: E402
from drumbeat.gesture.shapes import PALM_IDX, WRIST  # noqa: E402

BASE = 480.0          # 阈值统一按 480p 归一，改采集分辨率不用改阈值


# ------------------------------------------------------------------ 读入
def load(path: str) -> tuple[dict, list[dict]]:
    meta: dict = {}
    frames: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("type") == "meta":
                meta = r
            elif r.get("type") == "frame" and r.get("phase") == "rec":
                frames.append(r)
    # 按 R 重做会留下旧段：每个 (trial, rep) 只保留最后一段
    latest: dict[tuple, int] = {}
    for r in frames:
        key = (r["trial"], r["rep"])
        latest[key] = max(latest.get(key, 0), r.get("seg", 0))
    frames = [r for r in frames if r.get("seg", 0) == latest[(r["trial"], r["rep"])]]
    return meta, frames


# ------------------------------------------------------------------ 特征
def palm_xy(hand: dict, w: int, h: int) -> tuple[float, float]:
    """手掌中心，480p 归一像素。"""
    k = BASE / max(1, h)
    xs = [hand["lm"][i][0] * w * k for i in PALM_IDX]
    ys = [hand["lm"][i][1] * h * k for i in PALM_IDX]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def finger_ratios(hand: dict, w: int, h: int) -> list[float]:
    """四指比值（2D）。实现统一在 `drumbeat.gesture.shapes`，这里只是取日志字段。"""
    from drumbeat.gesture import shapes

    return shapes.ratios_2d(hand["lm"], w, h)


def finger_ratios_3d(hand: dict) -> list[float] | None:
    """用 3D world 坐标算四指比值。视角无关，比 2D 更稳（实测张开范围更窄）。"""
    from drumbeat.gesture import shapes

    return shapes.ratios_3d(hand.get("world") or [])


def curl_angles_3d(hand: dict) -> list[float] | None:
    """四指弯曲角（度）：0=伸直，越大越蜷。用来交叉验证「比值说的对不对」。"""
    from drumbeat.gesture import shapes

    return shapes.curl_angles_3d(hand.get("world") or [])


def palm_normal(hand: dict) -> tuple[float, float, float] | None:
    """掌心法向量（单位化）。world 坐标缺失时返回 None。"""
    from drumbeat.gesture import shapes

    return shapes.palm_normal(hand.get("world") or [])


def normal_y(hand: dict) -> float | None:
    """掌心法向量 y 分量，**未校正**。world 坐标缺失时返回 None。

    符号约定不能写死：叉积方向随手侧翻转，而「哪一侧该翻」取决于 mirror/swap_hands 的组合
    （实测同一批图用错约定，可分性从 74% 塌到 3%）。所以这里只给原始值，
    由 `analyze_palmdown` 把三种约定都扫一遍，用数据选出可分的那一种。
    """
    n = palm_normal(hand)
    return None if n is None else n[1]


# ------------------------------------------------------------------ 手侧标签
# 单手动作里，另一只手是**负样本**（例：right_fist 的左手是张开的）。
# 把两只手混在一起算，命中率会被自己拉低一半、误判率被自己拉高一倍 —— 所以标签必须按手侧贴。
# "side": 标签；"*" 表示两只手同标签；未列出的手 = 该动作里没说它在干什么，直接丢弃。
# 标 "skip" 的动作是「握拳↔张开」这类过渡混合段，正负都不可用。
HAND_LABEL: dict[str, dict[str, dict[str, str]]] = {
    "fist": {
        "right_fist": {"right": "pos", "left": "neg"},
        "left_fist": {"left": "pos", "right": "neg"},
        "both_fist": {"*": "pos"},
        "open_palm": {"*": "neg"},
        "half_fist": {"*": "neg"},
        "relaxed": {"*": "neg"},
        "fist_moving": {"right": "pos", "left": "neg"},
        "fist_toggle": {"*": "skip"},
        "point_index": {"*": "neg"},
    },
    "peace": {
        "right_peace": {"right": "pos", "left": "neg"},
        "left_peace": {"left": "pos", "right": "neg"},
        "both_peace": {"*": "pos"},
        "open_palm": {"*": "neg"},
        "point_index": {"*": "neg"},
        "three_fingers": {"*": "neg"},
        "fist": {"*": "neg"},
        "peace_moving": {"right": "pos", "left": "neg"},
        "peace_toggle": {"*": "skip"},
    },
    "palmdown": {
        "right_palmdown": {"right": "pos", "left": "neg"},
        "left_palmdown": {"left": "pos", "right": "neg"},
        "both_palmdown": {"*": "pos"},
        "palmup": {"right": "neg"},
        "palm_to_cam": {"right": "neg"},
        "palm_side": {"right": "neg"},
        "fist": {"*": "neg"},
        "relaxed": {"*": "neg"},
    },
}


def label_of(set_name: str, trial: str, side: str) -> str | None:
    """返回 'pos' / 'neg' / 'skip' / None（未知动作按双手同标签兜底）。"""
    table = HAND_LABEL.get(set_name, {})
    if trial not in table:
        return None
    rule = table[trial]
    return rule.get(side) or rule.get("*")


def labeled_hands(groups, set_name: str, want: str):
    """按手侧标签取手。yield (trial, side, hand, frame)。"""
    for trial, segs in groups.items():
        for s in segs:
            for r in s:
                for hd in r["hands"]:
                    lab = label_of(set_name, trial, hd.get("side", ""))
                    if lab == want:
                        yield trial, hd.get("side", ""), hd, r


def max_run_ms(series: list[tuple[float, bool]]) -> float:
    """series=(t, 命中) → 最长连续命中时长（毫秒）。判定单位是「稳定保持多久」，不是单帧。"""
    best, start, prev = 0.0, None, None
    for t, hit in series:
        if hit:
            if start is None:
                start = t
            prev = t
        elif start is not None:
            best = max(best, (prev - start) * 1000.0)
            start = None
    if start is not None and prev is not None:
        best = max(best, (prev - start) * 1000.0)
    return best


def hand_table(groups, set_name: str) -> None:
    """各动作 × 手侧 的 3D 四指比值中位，用来核对「标签贴对没有」。"""
    print(f"\n{'动作':<16}{'手侧':<6}{'标签':<6}{'手帧':>6}   3D四指比值中位(食/中/环/小)")
    for trial, segs in groups.items():
        rows = [r for s in segs for r in s]
        for side in ("left", "right"):
            vals, cnt = [], 0
            for r in rows:
                for hd in r["hands"]:
                    if hd.get("side") != side:
                        continue
                    cnt += 1
                    v = finger_ratios_3d(hd)
                    if v:
                        vals.append(v)
            if not cnt:
                continue
            lab = label_of(set_name, trial, side)
            med = " ".join(f"{st.median([x[i] for x in vals]):.2f}" for i in range(4)) if vals else "-"
            print(f"{trial:<16}{side:<6}{(lab or '-'):<6}{cnt:>6}   {med}")


def segs_of(frames: list[dict]) -> dict[str, list[list[dict]]]:
    """按 trial 分组，每组是若干段（一次录制一段）。"""
    out: dict[str, list[list[dict]]] = {}
    buckets: dict[tuple, list[dict]] = {}
    for r in frames:
        buckets.setdefault((r["trial"], r["rep"]), []).append(r)
    for (trial, _rep), rows in buckets.items():
        rows.sort(key=lambda r: r["t"])
        out.setdefault(trial, []).append(rows)
    return out


def q(vals: list[float], p: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return s[i]


def fmt(v: float, nd: int = 2) -> str:
    return "  -  " if v != v else f"{v:+.{nd}f}"


# ------------------------------------------------------------------ 通用报表
def overview(frames: list[dict], groups: dict[str, list[list[dict]]]) -> None:
    print(f"\n{'动作':<18}{'段数':>5}{'帧数':>7}{'检出%':>8}{'双手%':>8}   四指比值中位(食/中/环/小)")
    warn: list[str] = []
    for trial, segs in groups.items():
        rows = [r for s in segs for r in s]
        n = len(rows)
        det = sum(1 for r in rows if r["hands"])
        both = sum(1 for r in rows if len(r["hands"]) >= 2)
        need = rows[0].get("need_both", False)
        print(f"{trial:<18}{len(segs):>5}{n:>7}{det/max(1,n)*100:>7.1f}%{both/max(1,n)*100:>7.1f}%"
              f"{'   ← 需双手' if need else ''}")
        if need and both / max(1, n) < 0.8:
            warn.append(f"{trial}：要求双手同时在画面内，但只有 {both/max(1,n)*100:.0f}% 的帧达标")
        if det / max(1, n) < 0.9:
            warn.append(f"{trial}：检出率只有 {det/max(1,n)*100:.0f}%（手移出画面或被遮挡）")
    if warn:
        print("\n⚠ 采集质量警告（这些动作的数据不可用于定阈值）：")
        for w in warn:
            print(f"    · {w}")
        print("    处理：重新采集这些动作，采集时盯着预览窗右上角的 L/R 指示，缺手就按 R 重做。")
    kinds = {r["kind"] for r in frames}
    if "neg" not in kinds:
        print("\n⚠ 完全没有负样本！没有负样本就无法评估误触发率，阈值定不了。"
              "\n    必须把计划里的 neg 动作（张开/半握/放松/移动/只伸食指等）采完。")


def scan(name: str, pos: list[float], neg: list[float], cands: list[float],
         direction: str, unit: str = "") -> tuple[float, float, float]:
    """扫单阈值。direction: 'le' = 特征 ≤ 阈值算命中；'ge' 反之。"""
    if not pos or not neg:
        print(f"  [跳过] {name}：正样本 {len(pos)} / 负样本 {len(neg)}，样本不足")
        return float("nan"), float("nan"), float("nan")
    op = (lambda v, th: v <= th) if direction == "le" else (lambda v, th: v >= th)
    print(f"\n  {name}（{'≤' if direction == 'le' else '≥'} 阈值算命中）"
          f"  正 {len(pos)} / 负 {len(neg)}")
    print(f"    {'阈值':>8}{'命中正样本':>12}{'误判负样本':>12}")
    best = None
    for th in cands:
        tpr = sum(1 for v in pos if op(v, th)) / len(pos)
        fpr = sum(1 for v in neg if op(v, th)) / len(neg)
        mark = ""
        score = tpr - fpr
        if best is None or score > best[0]:
            best = (score, th, tpr, fpr)
            mark = "  ←"
        print(f"    {th:>8.2f}{tpr*100:>11.1f}%{fpr*100:>11.1f}%{mark}")
    assert best
    print(f"    推荐 {name} = {best[1]:.2f}{unit}  命中 {best[2]*100:.1f}% / 误判 {best[3]*100:.1f}%")
    return best[1], best[2], best[3]


# ------------------------------------------------------------------ 各组分析
def analyze_fist(frames, groups, set_name: str = "fist") -> None:
    """握拳：扫 fist_ratio_threshold × fist_min_fingers，2D 与 3D 各扫一遍。"""
    print("\n== 握拳（走位 / 满堂彩）==")
    hand_table(groups, set_name)

    def ratios_of(want: str, use_3d: bool):
        out = []
        for _t, _side, hd, r in labeled_hands(groups, set_name, want):
            v = finger_ratios_3d(hd) if use_3d else finger_ratios(hd, r["w"], r["h"])
            if v:
                out.append(v)
        return out

    def scan_grid(pos_r, neg_r, label: str):
        print(f"\n  --- {label} ---")
        print(f"  {'ratio阈值':>9}{'最少蜷指':>9}{'命中正样本':>12}{'误判负样本':>12}")
        best = None
        for th in (1.05, 1.15, 1.25, 1.35, 1.45, 1.55, 1.65):
            for mf in (2, 3, 4):
                def is_fist(rs):
                    return sum(1 for v in rs if v < th) >= mf
                tpr = sum(1 for rs in pos_r if is_fist(rs)) / max(1, len(pos_r))
                fpr = sum(1 for rs in neg_r if is_fist(rs)) / max(1, len(neg_r))
                mark = ""
                if best is None or tpr - fpr > best[0]:
                    best = (tpr - fpr, th, mf, tpr, fpr)
                    mark = "  ←"
                print(f"  {th:>9.2f}{mf:>9d}{tpr*100:>11.1f}%{fpr*100:>11.1f}%{mark}")
        if best:
            print(f"  推荐 {label}: fist_ratio_threshold={best[1]:.2f} "
                  f"fist_min_fingers={best[2]}  命中 {best[3]*100:.1f}% / 误判 {best[4]*100:.1f}%")
        return best

    pos2, neg2 = ratios_of("pos", False), ratios_of("neg", False)
    pos3, neg3 = ratios_of("pos", True), ratios_of("neg", True)
    print(f"\n  正样本手帧 2D={len(pos2)} 3D={len(pos3)}，负样本手帧 2D={len(neg2)} 3D={len(neg3)}")
    if not pos2 or not neg2:
        print("  [跳过] 样本不足：正样本或负样本里没有检测到手（负样本缺失时无法评估误触发率）")
        return

    b2 = scan_grid(pos2, neg2, "2D 比值")
    b3 = scan_grid(pos3, neg3, "3D 比值") if pos3 and neg3 else None
    if b2 and b3:
        better = "3D" if b3[0] > b2[0] else "2D"
        print(f"\n  ★ {better} 比值可分性更好（3D 视角无关，实测张开范围更窄），建议握拳改用 {better}。")

    print("\n  逐指比值分位（正样本 vs 负样本），差异越大越可靠：")
    for i, nm in enumerate(("食指", "中指", "环指", "小指")):
        pv = [rs[i] for rs in (pos3 or pos2)]
        nv = [rs[i] for rs in (neg3 or neg2)]
        print(f"    {nm}  正 p10/p50/p90 = {q(pv,.1):.2f}/{q(pv,.5):.2f}/{q(pv,.9):.2f}"
              f"   负 p10/p50/p90 = {q(nv,.1):.2f}/{q(nv,.5):.2f}/{q(nv,.9):.2f}")

    # 分动作看：哪个正样本动作做了却认不出、哪个负样本动作最容易误触发
    if b3:
        th, mf = b3[1], b3[2]

        def is_fist(rs):
            return sum(1 for v in rs if v < th) >= mf

        print(f"\n  分动作命中（3D，阈值 {th:.2f} / {mf} 指）：")
        for trial in groups:
            rs = [v for t, _s, hd, _r in labeled_hands(groups, set_name, "pos")
                  if t == trial for v in [finger_ratios_3d(hd)] if v]
            if rs:
                hit = sum(1 for v in rs if is_fist(v)) / len(rs)
                print(f"    {trial:<16} 正样本手帧 {len(rs):>5}  命中 {hit*100:>5.1f}%"
                      f"{'  ← 偏低' if hit < 0.85 else ''}")
        print("  分动作误判（同阈值）：")
        for trial in groups:
            rs = [v for t, _s, hd, _r in labeled_hands(groups, set_name, "neg")
                  if t == trial for v in [finger_ratios_3d(hd)] if v]
            if rs:
                bad = sum(1 for v in rs if is_fist(v)) / len(rs)
                print(f"    {trial:<16} 负样本手帧 {len(rs):>5}  误判 {bad*100:>5.1f}%"
                      f"{'  ← 易误判' if bad > 0.1 else ''}")

        # 段级 + 保持时间：游戏里真正的判定单位是「稳定保持多久」，单帧误判靠去抖就能吃掉
        print("\n  段级评估（每段取该手「最长连续握拳」时长，再扫保持时间）：")
        print(f"  {'保持ms':>8}{'命中正样本段':>14}{'误触发负样本段':>16}")

        def seg_runs(want: str):
            """返回 (trial, 最长连续命中ms, 命中占比)。占比用来找「疑似标错」的段。"""
            out = []
            for trial, segs in groups.items():
                for idx, s in enumerate(segs):
                    per_side: dict[str, list[tuple[float, bool]]] = {}
                    for r in s:
                        for hd in r["hands"]:
                            side = hd.get("side", "")
                            if label_of(set_name, trial, side) != want:
                                continue
                            v = finger_ratios_3d(hd)
                            if not v:
                                continue
                            per_side.setdefault(side, []).append((r["t"], is_fist(v)))
                    for side, ser in per_side.items():
                        ser.sort()
                        frac = sum(1 for _t, h in ser if h) / max(1, len(ser))
                        out.append((trial, max_run_ms(ser), frac, side, idx))
            return out

        pos_runs, neg_runs = seg_runs("pos"), seg_runs("neg")
        # 负样本段里「整段都被判成握拳」= 采集时没按提示做（例：open_palm 第 5 段其实还在握拳）。
        # 这类段不是判据的问题，混进误判率会误导阈值，所以单独列出并从清洗后统计里剔除。
        suspect = [x for x in neg_runs if x[2] > 0.5]
        clean_neg = [x for x in neg_runs if x[2] <= 0.5]
        if suspect:
            print("\n  ⚠ 疑似标错的负样本段（整段 >50% 都被判成握拳，多半是采集时没按提示做）：")
            for trial, ms, frac, side, idx in suspect:
                print(f"    {trial:<16}{side:<6}第{idx}段  命中占比 {frac*100:.0f}%  "
                      f"最长 {ms:.0f}ms  → 建议重采")
        print(f"\n    正样本段 {len(pos_runs)}，负样本段 {len(neg_runs)}"
              f"（清洗后 {len(clean_neg)}）")
        print(f"  {'保持ms':>8}{'命中正样本段':>14}{'误触发(全部)':>14}{'误触发(清洗后)':>16}")
        best_hold = None
        for hold in (0, 50, 100, 150, 200, 300, 400):
            tpr = sum(1 for x in pos_runs if x[1] >= hold) / max(1, len(pos_runs))
            fpr = sum(1 for x in neg_runs if x[1] >= hold) / max(1, len(neg_runs))
            fpr_c = sum(1 for x in clean_neg if x[1] >= hold) / max(1, len(clean_neg))
            mark = ""
            if best_hold is None or tpr - fpr_c > best_hold[0]:
                best_hold = (tpr - fpr_c, hold, tpr, fpr_c)
                mark = "  ←"
            print(f"  {hold:>8d}{tpr*100:>13.1f}%{fpr*100:>13.1f}%{fpr_c*100:>15.1f}%{mark}")
        if best_hold:
            print(f"  推荐 hold_ms={best_hold[1]}  段命中 {best_hold[2]*100:.1f}% / "
                  f"段误触发(清洗后) {best_hold[3]*100:.1f}%")
        print("  各动作最长连续握拳时长（毫秒，p10/p50/p90）：")
        for trial in groups:
            pv = [ms for t, ms, _f, _s, _i in pos_runs if t == trial]
            nv = [ms for t, ms, _f, _s, _i in clean_neg if t == trial]
            if pv:
                print(f"    {trial:<16} 正 {q(pv,.1):>5.0f}/{q(pv,.5):>5.0f}/{q(pv,.9):>5.0f}")
            if nv:
                print(f"    {trial:<16} 负 {q(nv,.1):>5.0f}/{q(nv,.5):>5.0f}/{q(nv,.9):>5.0f}")

        # 综合推荐：直接按「段命中 − 段误触发」扫 阈值 × 最少蜷指 × 保持时间
        print("\n  综合扫描（3D，段级，清洗后负样本），按 命中−误触发 排序取前 6：")
        combos = []
        for th_x in (1.05, 1.15, 1.25, 1.35):
            for mf_x in (3, 4):
                def isf(rs, th_x=th_x, mf_x=mf_x):
                    return sum(1 for v in rs if v < th_x) >= mf_x
                pr, nr = [], []
                for trial, segs in groups.items():
                    for idx, s in enumerate(segs):
                        per_side: dict[str, list[tuple[float, bool]]] = {}
                        for r in s:
                            for hd in r["hands"]:
                                side = hd.get("side", "")
                                lab = label_of(set_name, trial, side)
                                if lab not in ("pos", "neg"):
                                    continue
                                v = finger_ratios_3d(hd)
                                if v:
                                    per_side.setdefault(side, []).append((r["t"], isf(v)))
                        for side, ser in per_side.items():
                            ser.sort()
                            frac = sum(1 for _t, h in ser if h) / max(1, len(ser))
                            lab = label_of(set_name, trial, side)
                            if lab == "pos":
                                pr.append(max_run_ms(ser))
                            elif frac <= 0.5:
                                nr.append(max_run_ms(ser))
                for hold in (100, 150, 200, 300):
                    tpr = sum(1 for ms in pr if ms >= hold) / max(1, len(pr))
                    fpr = sum(1 for ms in nr if ms >= hold) / max(1, len(nr))
                    combos.append((tpr - fpr, th_x, mf_x, hold, tpr, fpr))
        combos.sort(reverse=True)
        print(f"    {'ratio阈值':>9}{'蜷指':>5}{'保持ms':>8}{'段命中':>9}{'段误触发':>10}")
        for _sc, th_x, mf_x, hold, tpr, fpr in combos[:6]:
            print(f"    {th_x:>9.2f}{mf_x:>5d}{hold:>8d}{tpr*100:>8.1f}%{fpr*100:>9.1f}%")


def analyze_peace(frames, groups, set_name: str = "peace") -> None:
    """比耶：食指+中指伸直、环指+小指蜷曲。扫两组阈值（3D 比值）。"""
    print("\n== 比耶（攻击）==")
    hand_table(groups, set_name)

    def rows_of(want: str):
        out = []
        for _t, _side, hd, _r in labeled_hands(groups, set_name, want):
            v = finger_ratios_3d(hd)
            if v:
                out.append(v)
        return out

    pos_r, neg_r = rows_of("pos"), rows_of("neg")
    print(f"\n  正样本手帧 {len(pos_r)}，负样本手帧 {len(neg_r)}（3D 比值，按手侧贴标签）")
    if not pos_r or not neg_r:
        print("  [跳过] 样本不足：正样本或负样本里没有检测到手")
        return
    print(f"\n  {'伸直≥':>7}{'蜷曲<':>7}{'命中正样本':>12}{'误判负样本':>12}")
    best = None
    for ext in (1.4, 1.5, 1.6, 1.7):
        for cur in (1.1, 1.2, 1.3, 1.4):
            def is_peace(rs):
                return rs[0] >= ext and rs[1] >= ext and rs[2] < cur and rs[3] < cur
            tpr = sum(1 for rs in pos_r if is_peace(rs)) / max(1, len(pos_r))
            fpr = sum(1 for rs in neg_r if is_peace(rs)) / max(1, len(neg_r))
            mark = ""
            if best is None or tpr - fpr > best[0]:
                best = (tpr - fpr, ext, cur, tpr, fpr)
                mark = "  ←"
            print(f"  {ext:>7.2f}{cur:>7.2f}{tpr*100:>11.1f}%{fpr*100:>11.1f}%{mark}")
    if best:
        print(f"\n  推荐 伸直≥{best[1]:.2f} 且 蜷曲<{best[2]:.2f}"
              f"  命中 {best[3]*100:.1f}% / 误判 {best[4]*100:.1f}%")
    print("\n  逐指分位（正 vs 负）：")
    for i, nm in enumerate(("食指", "中指", "环指", "小指")):
        pv = [rs[i] for rs in pos_r]
        nv = [rs[i] for rs in neg_r]
        print(f"    {nm}  正 {q(pv,.1):.2f}/{q(pv,.5):.2f}/{q(pv,.9):.2f}"
              f"   负 {q(nv,.1):.2f}/{q(nv,.5):.2f}/{q(nv,.9):.2f}")

    if not best:
        return
    ext0, cur0 = best[1], best[2]

    def is_peace(rs, ext=ext0, cur=cur0):
        return shapes.is_peace(rs, ext, cur)

    print(f"\n  分动作命中（3D，伸直≥{ext0:.2f} / 蜷曲<{cur0:.2f}）：")
    for trial in groups:
        rs = [v for t, _s, hd, _r in labeled_hands(groups, set_name, "pos")
              if t == trial for v in [finger_ratios_3d(hd)] if v]
        if rs:
            hit = sum(1 for v in rs if is_peace(v)) / len(rs)
            print(f"    {trial:<16} 正样本手帧 {len(rs):>5}  命中 {hit*100:>5.1f}%"
                  f"{'  ← 偏低' if hit < 0.85 else ''}")
    print("  分动作误判（同阈值）：")
    for trial in groups:
        rs = [v for t, _s, hd, _r in labeled_hands(groups, set_name, "neg")
              if t == trial for v in [finger_ratios_3d(hd)] if v]
        if rs:
            bad = sum(1 for v in rs if is_peace(v)) / len(rs)
            print(f"    {trial:<16} 负样本手帧 {len(rs):>5}  误判 {bad*100:>5.1f}%"
                  f"{'  ← 易误判' if bad > 0.1 else ''}")

    # 段级 + 保持时间：攻击是「按住连击」，判定单位是稳定保持多久，不是单帧
    def seg_runs(want: str):
        """返回 (trial, 最长连续命中ms, 命中占比, side, 段序号)。"""
        out = []
        for trial, segs in groups.items():
            for idx, s in enumerate(segs):
                per_side: dict[str, list[tuple[float, bool]]] = {}
                for r in s:
                    for hd in r["hands"]:
                        side = hd.get("side", "")
                        if label_of(set_name, trial, side) != want:
                            continue
                        v = finger_ratios_3d(hd)
                        if not v:
                            continue
                        per_side.setdefault(side, []).append((r["t"], is_peace(v)))
                for side, ser in per_side.items():
                    ser.sort()
                    frac = sum(1 for _t, h in ser if h) / max(1, len(ser))
                    out.append((trial, max_run_ms(ser), frac, side, idx))
        return out

    pos_runs, neg_runs = seg_runs("pos"), seg_runs("neg")
    suspect = [x for x in neg_runs if x[2] > 0.5]
    clean_neg = [x for x in neg_runs if x[2] <= 0.5]
    if suspect:
        print("\n  ⚠ 疑似标错的负样本段（整段 >50% 都被判成比耶，多半是采集时没按提示做）：")
        for trial, ms, frac, side, idx in suspect:
            print(f"    {trial:<16}{side:<6}第{idx}段  命中占比 {frac*100:.0f}%  "
                  f"最长 {ms:.0f}ms  → 建议重采")
    print(f"\n  段级评估：正样本段 {len(pos_runs)}，负样本段 {len(neg_runs)}"
          f"（清洗后 {len(clean_neg)}）")
    print(f"  {'保持ms':>8}{'命中正样本段':>14}{'误触发(全部)':>14}{'误触发(清洗后)':>16}")
    best_hold = None
    for hold in (0, 50, 100, 150, 200, 300):
        tpr = sum(1 for x in pos_runs if x[1] >= hold) / max(1, len(pos_runs))
        fpr = sum(1 for x in neg_runs if x[1] >= hold) / max(1, len(neg_runs))
        fpr_c = sum(1 for x in clean_neg if x[1] >= hold) / max(1, len(clean_neg))
        mark = ""
        if best_hold is None or tpr - fpr_c > best_hold[0]:
            best_hold = (tpr - fpr_c, hold, tpr, fpr_c)
            mark = "  ←"
        print(f"  {hold:>8d}{tpr*100:>13.1f}%{fpr*100:>13.1f}%{fpr_c*100:>15.1f}%{mark}")
    if best_hold:
        print(f"  推荐 hold_ms={best_hold[1]}  段命中 {best_hold[2]*100:.1f}% / "
              f"段误触发(清洗后) {best_hold[3]*100:.1f}%")
    print("  各动作最长连续比耶时长（毫秒，p10/p50/p90）：")
    for trial in groups:
        pv = [ms for t, ms, _f, _s, _i in pos_runs if t == trial]
        nv = [ms for t, ms, _f, _s, _i in clean_neg if t == trial]
        if pv:
            print(f"    {trial:<16} 正 {q(pv,.1):>5.0f}/{q(pv,.5):>5.0f}/{q(pv,.9):>5.0f}")
        if nv:
            print(f"    {trial:<16} 负 {q(nv,.1):>5.0f}/{q(nv,.5):>5.0f}/{q(nv,.9):>5.0f}")

    print("\n  综合扫描（3D，段级，清洗后负样本），按 命中−误触发 排序取前 6：")
    combos = []
    for ext in (1.4, 1.5, 1.6, 1.7):
        for cur in (1.1, 1.2, 1.3, 1.4):
            pr, nr = [], []
            for trial, segs in groups.items():
                for s in segs:
                    per_side: dict[str, list[tuple[float, bool]]] = {}
                    for r in s:
                        for hd in r["hands"]:
                            side = hd.get("side", "")
                            lab = label_of(set_name, trial, side)
                            if lab not in ("pos", "neg"):
                                continue
                            v = finger_ratios_3d(hd)
                            if v:
                                per_side.setdefault(side, []).append(
                                    (r["t"], shapes.is_peace(v, ext, cur)))
                    for side, ser in per_side.items():
                        ser.sort()
                        frac = sum(1 for _t, h in ser if h) / max(1, len(ser))
                        lab = label_of(set_name, trial, side)
                        if lab == "pos":
                            pr.append(max_run_ms(ser))
                        elif frac <= 0.5:
                            nr.append(max_run_ms(ser))
            for hold in (50, 100, 150, 200):
                tpr = sum(1 for ms in pr if ms >= hold) / max(1, len(pr))
                fpr = sum(1 for ms in nr if ms >= hold) / max(1, len(nr))
                combos.append((tpr - fpr, ext, cur, hold, tpr, fpr))
    combos.sort(reverse=True)
    print(f"    {'伸直≥':>7}{'蜷曲<':>7}{'保持ms':>8}{'段命中':>9}{'段误触发':>10}")
    for _sc, ext, cur, hold, tpr, fpr in combos[:6]:
        print(f"    {ext:>7.2f}{cur:>7.2f}{hold:>8d}{tpr*100:>8.1f}%{fpr*100:>9.1f}%")


def analyze_palmdown(frames, groups, set_name: str = "palmdown") -> None:
    """手面朝下：ny（掌心法向量 y，按手侧校正）+ |nz| 二维判据。

    单看 ny 分不开「掌心朝下」和「侧立（拇指朝上）」——实测侧立 ny -0.65~-0.74，
    和正样本（-0.79~-0.99）重叠；但侧立 |nz|≈0.75，正样本只有 0.20~0.34。
    所以必须两个条件一起用。符号约定仍由数据判定，不写死。
    """
    print("\n== 手面朝下（下蹲）==")

    # 三种符号约定：叉积方向随手侧翻转，而「哪一侧该翻」取决于 mirror/swap_hands 的组合
    CONV = {
        "A 左手不翻/右手翻": lambda ny, side: ny if side == "left" else -ny,
        "B 右手不翻/左手翻": lambda ny, side: -ny if side == "left" else ny,
        "C 不校正": lambda ny, side: ny,
    }

    def feats_of(want: str, conv) -> list[tuple[float, float]]:
        fn = CONV[conv]
        out = []
        for _t, side, hd, _r in labeled_hands(groups, set_name, want):
            n = shapes.palm_normal(hd.get("world") or [])
            if n is not None:
                out.append((fn(n[1], side), abs(n[2])))
        return out

    print("  检出率（3D 坐标是否拿到）：")
    for t in groups:
        rows = [r for s in groups[t] for r in s]
        hands = sum(len(r["hands"]) for r in rows)
        got = sum(1 for r in rows for hd in r["hands"] if hd.get("world"))
        print(f"    {t:<18} 手帧 {hands:>5}  有3D {got/max(1,hands)*100:>5.1f}%")

    # --- 第一步：用 ny 选出符号约定 ---
    cands = [x / 100 for x in range(-90, -19, 5)]
    results = []
    for conv in CONV:
        pos, neg = feats_of("pos", conv), feats_of("neg", conv)
        if not pos or not neg:
            continue
        for th in cands:
            tpr = sum(1 for f in pos if f[0] <= th) / len(pos)
            fpr = sum(1 for f in neg if f[0] <= th) / len(neg)
            results.append((tpr - fpr, conv, th, tpr, fpr))
    if not results:
        print("  [跳过] 样本不足")
        return
    results.sort(reverse=True)
    _, conv, _th, tpr, fpr = results[0]
    print(f"\n  ★ 符号约定：{conv}  （单看 ny 最好也只有 命中 {tpr*100:.1f}% / 误判 {fpr*100:.1f}%）")
    print("    其余约定可分性明显更差 → 说明必须按手侧校正，且本机应采用上面这一种。")

    fn = CONV[conv]
    pos, neg = feats_of("pos", conv), feats_of("neg", conv)
    print(f"    正样本手帧 {len(pos)} / 组内负样本手帧 {len(neg)}")

    # --- 第二步：ny × |nz| 二维扫描 ---
    print(f"\n  {'ny≤':>7}{'|nz|≤':>8}{'命中正样本':>12}{'误判负样本':>12}")
    best = None
    for th in (-0.90, -0.85, -0.80, -0.75, -0.70, -0.65, -0.60):
        for nz in (0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.99):
            tpr2 = sum(1 for f in pos if f[0] <= th and f[1] <= nz) / len(pos)
            fpr2 = sum(1 for f in neg if f[0] <= th and f[1] <= nz) / len(neg)
            mark = ""
            if best is None or tpr2 - fpr2 > best[0]:
                best = (tpr2 - fpr2, th, nz, tpr2, fpr2)
                mark = "  ←"
            print(f"  {th:>7.2f}{nz:>8.2f}{tpr2*100:>11.1f}%{fpr2*100:>11.2f}%{mark}")
    if best:
        print(f"\n  ★ 推荐 palmdown_ny_threshold={best[1]:.2f} "
              f"palmdown_nz_threshold={best[2]:.2f}  "
              f"命中 {best[3]*100:.1f}% / 误判 {best[4]*100:.2f}%")

    # --- 逐动作分位 ---
    print("\n  逐动作 ny / |nz| 分位（按最佳约定）：")
    for t in groups:
        for side in ("left", "right"):
            lab = label_of(set_name, t, side)
            if lab not in ("pos", "neg"):
                continue
            v = []
            for s in groups[t]:
                for r in s:
                    for hd in r["hands"]:
                        if hd.get("side") != side:
                            continue
                        n = shapes.palm_normal(hd.get("world") or [])
                        if n is not None:
                            v.append((fn(n[1], side), abs(n[2])))
            if v:
                nys = [x[0] for x in v]
                nzs = [x[1] for x in v]
                print(f"    {t:<18}{side:<6}{lab:<5} ny {q(nys,.1):+.2f}/{q(nys,.5):+.2f}/"
                      f"{q(nys,.9):+.2f}   |nz| {q(nzs,.1):.2f}/{q(nzs,.5):.2f}/{q(nzs,.9):.2f}")

    # --- 第三步：段级保持时间 ---
    if best:
        _th, _nz = best[1], best[2]
        print(f"\n  段级评估（ny≤{_th:.2f} 且 |nz|≤{_nz:.2f}）：")

        def seg_runs(want: str):
            """返回 (trial, 最长连续命中ms, 命中占比, side, idx)。占比用来找「疑似标错」的段。"""
            out = []
            for trial, segs in groups.items():
                for idx, s in enumerate(segs):
                    per_side: dict[str, list[tuple[float, bool]]] = {}
                    for r in s:
                        for hd in r["hands"]:
                            side = hd.get("side", "")
                            if label_of(set_name, trial, side) != want:
                                continue
                            n = shapes.palm_normal(hd.get("world") or [])
                            if n is None:
                                continue
                            per_side.setdefault(side, []).append(
                                (r["t"], fn(n[1], side) <= _th and abs(n[2]) <= _nz))
                    for side, ser in per_side.items():
                        ser.sort()
                        frac = sum(1 for _t, h in ser if h) / max(1, len(ser))
                        out.append((trial, max_run_ms(ser), frac, side, idx))
            return out

        pos_runs, neg_runs = seg_runs("pos"), seg_runs("neg")
        # 「整段都被判成朝下」的负样本段 = 采集时没按提示做（例：palmup 第 0 段其实手还朝下）。
        # 「整段都没被判成朝下」的正样本段同理（例：right_palmdown 第 0 段手还没翻过来）。
        # 这类段不是判据的问题，混进统计会误导阈值，单独列出并从清洗后统计里剔除。
        bad_neg = [x for x in neg_runs if x[2] > 0.5]
        bad_pos = [x for x in pos_runs if x[2] < 0.5]
        clean_neg = [x for x in neg_runs if x[2] <= 0.5]
        clean_pos = [x for x in pos_runs if x[2] >= 0.5]
        if bad_neg or bad_pos:
            print("\n  ⚠ 疑似标错的段（多半是采集时没按提示做）：")
            for trial, ms, frac, side, idx in bad_neg:
                print(f"    [负] {trial:<16}{side:<6}第{idx}段  命中占比 {frac*100:.0f}%  "
                      f"最长 {ms:.0f}ms  → 建议重采")
            for trial, ms, frac, side, idx in bad_pos:
                print(f"    [正] {trial:<16}{side:<6}第{idx}段  命中占比 {frac*100:.0f}%  "
                      f"最长 {ms:.0f}ms  → 建议重采")
        print(f"\n    正样本段 {len(pos_runs)}（清洗后 {len(clean_pos)}），"
              f"负样本段 {len(neg_runs)}（清洗后 {len(clean_neg)}）")
        print(f"  {'保持ms':>8}{'命中正样本段':>14}{'误触发(全部)':>14}{'误触发(清洗后)':>16}")
        best_hold = None
        for hold in (0, 50, 100, 150, 200, 300, 400):
            tpr_s = sum(1 for x in pos_runs if x[1] >= hold) / max(1, len(pos_runs))
            fpr_s = sum(1 for x in neg_runs if x[1] >= hold) / max(1, len(neg_runs))
            fpr_c = sum(1 for x in clean_neg if x[1] >= hold) / max(1, len(clean_neg))
            mark = ""
            if best_hold is None or tpr_s - fpr_c > best_hold[0]:
                best_hold = (tpr_s - fpr_c, hold, tpr_s, fpr_c)
                mark = "  ←"
            print(f"  {hold:>8d}{tpr_s*100:>13.1f}%{fpr_s*100:>13.1f}%{fpr_c*100:>15.1f}%{mark}")
        if best_hold:
            print(f"  推荐 hold_ms={best_hold[1]}  段命中 {best_hold[2]*100:.1f}% / "
                  f"段误触发(清洗后) {best_hold[3]*100:.1f}%")
        print("  各动作最长连续朝下时长（毫秒，p10/p50/p90）：")
        for trial in groups:
            pv = [ms for t, ms, _f, _s, _i in clean_pos if t == trial]
            nv = [ms for t, ms, _f, _s, _i in clean_neg if t == trial]
            if pv:
                print(f"    {trial:<16} 正 {q(pv,.1):>5.0f}/{q(pv,.5):>5.0f}/{q(pv,.9):>5.0f}")
            if nv:
                print(f"    {trial:<16} 负 {q(nv,.1):>5.0f}/{q(nv,.5):>5.0f}/{q(nv,.9):>5.0f}")


def _series(seg: list[dict], side: str) -> list[tuple[float, float, float]]:
    out = []
    for r in seg:
        for hd in r["hands"]:
            if hd["side"] == side:
                x, y = palm_xy(hd, r["w"], r["h"])
                out.append((r["t"], x, y))
                break
    return out


def _peak_speed(series, axis: int, window_s: float = 0.1, sign: int = 0):
    """窗口斜率的峰值（永远返回**非负速率**）。

    axis: 1=x 2=y；sign: +1 只看正向，-1 只看负向，0 看绝对值。

    ⚠ sign=-1 必须把负斜率取绝对值后再比较大小。早期版本保留负号再取 max，
    结果选到「最接近 0 的那个负斜率」（如 -2 px/s），拍手收缩速度全被算成几乎不动，
    阈值扫描命中 0%——数据没问题，是分析器写错了。
    """
    if len(series) < 3:
        return float("nan")
    best = float("nan")
    for i in range(len(series)):
        t1, v1 = series[i][0], series[i][axis]
        for j in range(i - 1, -1, -1):
            if t1 - series[j][0] > window_s:
                break
            dt = t1 - series[j][0]
            if dt < 0.03:
                continue
            sp = (v1 - series[j][axis]) / dt
            if sign > 0 and sp <= 0:
                continue
            if sign < 0 and sp >= 0:
                continue
            sp = abs(sp)
            if best != best or sp > best:
                best = sp
    return best


def analyze_clap(frames, groups, set_name: str = "clap") -> None:
    """拍手：双手间距收缩速度峰值 + 最小间距。"""
    print("\n== 拍手（跳跃）==")
    pos_t = [t for t in groups if t.startswith("clap")]

    def stats(trials):
        speeds, gaps = [], []
        for t in trials:
            for s in groups.get(t, []):
                L, R = _series(s, "left"), _series(s, "right")
                if not L or not R:
                    continue
                # 双手间距序列（按时间对齐）
                rt = {round(x[0], 3): x for x in R}
                gap_series = []
                for (t0, lx, ly) in L:
                    cand = [v for k, v in rt.items() if abs(k - round(t0, 3)) <= 0.02]
                    if cand:
                        _, rx, ry = cand[0]
                        gap_series.append((t0, math.dist((lx, ly), (rx, ry)), 0.0))
                if len(gap_series) < 3:
                    continue
                sp = _peak_speed(gap_series, 1, sign=-1)     # 间距缩小 = 负向
                speeds.append(sp if sp == sp else 0.0)
                gaps.append(min(g[1] for g in gap_series))
        return speeds, gaps

    ps, pg = stats(pos_t)
    ns, ng = stats([t for t in groups if t not in pos_t and t != "neutral"])
    print(f"  正样本段 {len(ps)}，负样本段 {len(ns)}")
    print(f"  收缩速度峰值  正 p10/p50/p90 = {q(ps,.1):.0f}/{q(ps,.5):.0f}/{q(ps,.9):.0f} px/s"
          f"   负 = {q(ns,.1):.0f}/{q(ns,.5):.0f}/{q(ns,.9):.0f}")
    print(f"  最小间距      正 p10/p50/p90 = {q(pg,.1):.0f}/{q(pg,.5):.0f}/{q(pg,.9):.0f} px"
          f"   负 = {q(ng,.1):.0f}/{q(ng,.5):.0f}/{q(ng,.9):.0f}")
    scan("clap_speed_px_s", ps, ns, [x for x in range(100, 901, 50)], "ge", " px/s")
    scan("clap_min_gap_px", pg, ng, [x for x in range(20, 201, 20)], "le", " px")


def analyze_dodge(frames, groups, set_name: str = "dodge") -> None:
    """横甩：**方向决定突进方向、不看手型**。按动作指定的手与方向取速度峰值。

    2026-12-07 用户改判据后，握拳横甩是正样本；左右手四个方向都单独统计，
    这样既能定统一速度阈值，也能验证「方向决定方向」的语义是否成立。
    """
    print("\n== 突进（横甩，方向决定）==")
    # 动作 id -> (取样手, 期望方向符号)；只取做动作的那只手
    SPEC = {
        "right_flick_right": ("right", +1),
        "right_flick_left": ("right", -1),
        "left_flick_left": ("left", -1),
        "left_flick_right": ("left", +1),
        "fist_flick_right": ("right", +1),
    }
    NEG_SIDE = {"slow_move": ("right", +1), "jitter": ("right", +1),
                "clap": ("right", +1), "fist_hold": ("right", +1)}
    pos_t = [t for t in groups if t in SPEC]
    neg_t = [t for t in groups if t in NEG_SIDE]

    def peaks(trials, table):
        out = []
        for t in trials:
            side, sign = table[t]
            for s in groups.get(t, []):
                ser = _series(s, side)
                v = _peak_speed(ser, 1, sign=sign)
                out.append(v if v == v else 0.0)
        return out

    pp, np_ = peaks(pos_t, SPEC), peaks(neg_t, NEG_SIDE)
    print(f"  正样本段 {len(pp)}，负样本段 {len(np_)}")
    print(f"  横向速度峰值  正 p10/p50/p90 = {q(pp,.1):.0f}/{q(pp,.5):.0f}/{q(pp,.9):.0f} px/s"
          f"   负 = {q(np_,.1):.0f}/{q(np_,.5):.0f}/{q(np_,.9):.0f}")
    scan("dodge_speed_px_s", pp, np_, [x for x in range(200, 1401, 100)], "ge", " px/s")
    for t in pos_t:
        vals = peaks([t], SPEC)
        if vals:
            print(f"  {t:20s} 段数={len(vals):2d}  速度 p50={q(vals,.5):.0f} px/s")


def analyze_lift(frames, groups, set_name: str = "lift") -> None:
    """双手上举：两只手**各自**在 250ms 窗口内的上升量与上升速度。

    ⚠ 单位用**归一化比例**（÷画面高度），不用像素——运行时判据 `lift_min_dy=0.18`
    就是归一化量。拍手那次踩过坑：分析器用 px/s、运行时用归一化，两边数字对不上。
    两手取**较弱的那只**：判据要求「双手同时达标」，一只手抬很高不算。
    """
    print("\n== 双手上举（跳跃）==")
    win = 0.25
    POS = ("both_lift", "both_lift_fist", "both_lift_small")

    def one(seg, side):
        ser = [(t, y / BASE) for t, _x, y in _series(seg, side)]
        best_dy, best_v = 0.0, 0.0
        for i, (t1, y1) in enumerate(ser):
            for j in range(i - 1, -1, -1):
                dt = t1 - ser[j][0]
                if dt > win:
                    break
                if dt <= 1e-6:
                    continue
                dy = ser[j][1] - y1            # 正值 = 上升了这么多
                if dy > best_dy:
                    best_dy = dy
                    best_v = dy / dt
        return best_dy, best_v, len(ser)

    def stat(seg):
        dl, vl, nl = one(seg, "left")
        dr, vr, nr = one(seg, "right")
        if nl < 3 or nr < 3:
            return None
        return min(dl, dr), min(vl, vr)

    pos = [stat(s) for t in POS for s in groups.get(t, [])]
    neg = [stat(s) for t in groups if t not in POS and t != "neutral"
           for s in groups.get(t, [])]
    pos = [x for x in pos if x]
    neg = [x for x in neg if x]
    pd, pv = [x[0] for x in pos], [x[1] for x in pos]
    nd, nv = [x[0] for x in neg], [x[1] for x in neg]
    print(f"  正样本段 {len(pd)}，负样本段 {len(nd)}")
    print(f"  上升量(归一化)  正 p10/p50/p90 = {q(pd,.1):.3f}/{q(pd,.5):.3f}/{q(pd,.9):.3f}"
          f"   负 = {q(nd,.1):.3f}/{q(nd,.5):.3f}/{q(nd,.9):.3f}")
    print(f"  上升速度(/s)    正 p10/p50/p90 = {q(pv,.1):.2f}/{q(pv,.5):.2f}/{q(pv,.9):.2f}"
          f"   负 = {q(nv,.1):.2f}/{q(nv,.5):.2f}/{q(nv,.9):.2f}")
    scan("lift_min_dy", pd, nd, [round(x * 0.02, 2) for x in range(5, 16)], "ge")
    scan("lift_speed_threshold", pv, nv, [round(x * 0.2, 1) for x in range(3, 12)], "ge")
    for t in POS:
        vals = [stat(s) for s in groups.get(t, [])]
        vals = [v for v in vals if v]
        if vals:
            print(f"  {t:16s} 段数={len(vals):2d}  dy p50={q([v[0] for v in vals],.5):.3f}"
                  f"  v p50={q([v[1] for v in vals],.5):.2f}")


ANALYZERS = {
    "fist": analyze_fist,
    "peace": analyze_peace,
    "clap": analyze_clap,
    "dodge": analyze_dodge,
    "lift": analyze_lift,
    "palmdown": analyze_palmdown,
}


def main() -> int:
    ap = argparse.ArgumentParser(description="采集数据分析：特征分布 + 推荐阈值")
    ap.add_argument("files", nargs="*", help="collect-*.jsonl（可多个）")
    ap.add_argument("--set", dest="set_name", help="强制指定组（默认读文件 meta）")
    ap.add_argument("--list", action="store_true", help="列出支持的组")
    args = ap.parse_args()

    if args.list:
        print("支持的组：" + " ".join(sorted(ANALYZERS)))
        return 0
    if not args.files:
        ap.print_help()
        return 1

    paths: list[str] = []
    for f in args.files:
        paths.extend(sorted(glob.glob(f)) or [f])
    frames: list[dict] = []
    meta: dict = {}
    for p in paths:
        m, fr = load(p)
        meta = meta or m
        frames.extend(fr)
        print(f"[analyze] {p}  帧 {len(fr)}  组 {m.get('set')}")
    if not frames:
        print("[analyze] 没有可用帧（检查是否采到了 phase=rec 的数据）")
        return 1

    set_name = args.set_name or meta.get("set")
    print(f"[analyze] 合计 {len(frames)} 帧  mirror={meta.get('mirror')} "
          f"swap_hands={meta.get('swap_hands')}  帧尺寸 {meta.get('frame_w')}x{meta.get('frame_h')}")
    groups = segs_of(frames)
    overview(frames, groups)
    fn = ANALYZERS.get(set_name or "")
    if fn is None:
        print(f"\n[analyze] 未知组 {set_name!r}，只输出概览。可用：{' '.join(sorted(ANALYZERS))}")
        return 0
    fn(frames, groups, set_name or "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
