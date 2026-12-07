"""手势轨迹回看：把 `logs/gesture-*.jsonl`（v2 手型日志）画成时序图。

调参不用再靠猜——四指比值曲线、进入/退出阈值线、握拳状态、触发点画在同一张图上，
「握松了没识别出来」「松手停得干不干脆」「双拳有没有误判」一眼归因。

用法（在 drumbeat-m0 目录下）：
    python tools/gesture_trace.py                 # 自动取 logs/ 里最新一条
    python tools/gesture_trace.py logs/gesture-20261206-210000.jsonl
    python tools/gesture_trace.py xxx.jsonl --show
输出：与 jsonl 同目录的 `<同名>.png`
"""
from __future__ import annotations

import glob
import json
import os
import sys


def latest_log() -> str:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = sorted(glob.glob(os.path.join(here, "logs", "gesture-*.jsonl")))
    if not cands:
        cands = sorted(glob.glob(os.path.join(os.getcwd(), "logs", "gesture-*.jsonl")))
    if not cands:
        raise SystemExit("[err] 没找到 logs/gesture-*.jsonl —— 先用 --pose 跑一局手势模式")
    return cands[-1]


def load(path: str) -> tuple[dict, list[dict]]:
    meta: dict = {}
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "meta":
                meta = obj
            else:
                rows.append(obj)
    return meta, rows


def _mean_ratios(row: dict, key: str) -> float | None:
    v = row.get(key)
    if not isinstance(v, list) or len(v) < 4:
        return None
    return sum(float(x) for x in v[:4]) / 4.0


def main(argv: list[str]) -> int:
    import matplotlib

    if "--show" not in argv:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    args = [a for a in argv[1:] if not a.startswith("--")]
    path = args[0] if args else latest_log()
    meta, rows = load(path)
    if not rows:
        raise SystemExit(f"[err] {path} 里没有样本")
    if meta.get("v") != 2:
        raise SystemExit("[err] 这是旧版位移日志（v1），新手型方案下已无法回看。"
                         "请用 --pose 重新跑一局生成 v2 日志。")

    params = meta.get("params", {})
    th_in = float(params.get("fist_ratio_threshold", 1.15))
    th_out = float(params.get("fist_exit_ratio_threshold", 1.45))

    t = [r["t"] for r in rows]
    rl = [_mean_ratios(r, "l") for r in rows]
    rr = [_mean_ratios(r, "r") for r in rows]

    fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.4, 1.0]})
    ax = axes[0]
    ax.plot(t, rr, color="#c0392b", lw=1.2, label="右手 四指比值均值")
    ax.plot(t, rl, color="#2c6fbb", lw=1.2, label="左手 四指比值均值")
    ax.axhline(th_in, color="#c0392b", ls="--", lw=0.9, label=f"进入阈值 {th_in}")
    ax.axhline(th_out, color="#999", ls=":", lw=0.9, label=f"退出阈值 {th_out}")
    ax.axhspan(0.0, th_in, color="#fdecea", zorder=0)
    ax.set_ylabel("比值（越小越蜷）")
    ax.set_title("手型轨迹回看 — 比值落到红区并保持即握拳；虚线=进入阈值，点线=退出阈值")
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1]
    fl = [r.get("f", [0, 0])[0] for r in rows]
    fr = [r.get("f", [0, 0])[1] for r in rows]
    ax.step(t, fr, where="post", color="#c0392b", lw=1.2, label="右手 已确认握拳")
    ax.step(t, fl, where="post", color="#2c6fbb", lw=1.2, label="左手 已确认握拳")
    ax.fill_between(t, 0, [r.get("b", 0) for r in rows], step="post",
                    color="#8e44ad", alpha=0.18, label="双拳")
    colors = {"attack": "#d35400", "finisher": "#8e44ad",
              "jump": "#16a085", "dash": "#2d3436"}
    for r in rows:
        for ev in r.get("ev", []) or []:
            a = ev.get("a")
            ax.axvline(ev.get("t", r["t"]), color=colors.get(a, "#666"), lw=1.0, alpha=0.85)
            ax.text(ev.get("t", r["t"]), 1.05, a, rotation=90, fontsize=7,
                    color=colors.get(a, "#666"), va="bottom")
    ax.set_ylabel("状态")
    ax.set_xlabel("时间 (s)")
    ax.set_ylim(-0.2, 1.8)
    ax.legend(loc="upper right", fontsize=8)

    out = os.path.splitext(path)[0] + ".png"
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"已输出 {out}（{len(rows)} 帧）")
    if "--show" in argv:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
