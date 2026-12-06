"""实时敲击判定训练器（带可见反馈灯 + y/n 标注）。

界面顶部两个指示灯：左灯=左槌(左手)、右灯=右槌(右手)。
- 程序判定一次敲击 → 对应灯亮绿色，并把这条判定写入 jsonl
- 用户按 y → 判对了（灯变蓝）；按 n → 判错了（灯变红）；q → 结束
- 每条判定的反馈会回写进 jsonl，供事后分析分歧

用法：
    python gesture_trainer_live.py
    python gesture_trainer_live.py --out output/live_feedback.jsonl --video output/live_feedback.mp4
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

import gesture_drum as gd


def draw_lamps(img, lamp: dict, judgments: list) -> None:
    """在画面顶部画左右判定灯 + 最近判定信息。"""
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 100), (35, 35, 35), -1)
    colors = {
        "green": ((60, 220, 80), (150, 255, 160)),
        "blue": ((230, 170, 60), (255, 215, 150)),
        "red": ((60, 60, 230), (150, 150, 255)),
        "gray": ((90, 90, 90), (120, 120, 120)),
    }
    for hand, cx, label in (("left", 150, "L 左槌"), ("right", 490, "R 右槌")):
        st = lamp.get(hand, "gray")
        core, glow = colors[st]
        cv2.circle(img, (cx, 44), 36, glow, -1)
        cv2.circle(img, (cx, 44), 27, core, -1)
        cv2.putText(img, label, (cx - 48, 92), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (240, 240, 240), 2)
    if judgments:
        j = judgments[-1]
        fb = j["feedback"] or "待定"
        cv2.putText(img, f"#{j['idx']} {j['hand']} {j['zone']}区 反馈={fb}",
                    (255, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(img, "y=判对  n=判错  q=结束", (255, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140, 230, 140), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/live_feedback.jsonl")
    ap.add_argument("--video", default="output/live_feedback.mp4")
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--single-hand", action="store_true")
    args = ap.parse_args()

    cfg = gd.GestureConfig()
    if args.no_mirror:
        cfg.mirror = False
    if args.single_hand:
        cfg.two_hands = False

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    video_path = Path(args.video)
    video_path.parent.mkdir(parents=True, exist_ok=True)

    ctrl = gd.GestureController(cfg)
    ctrl._init_detector()
    cap = cv2.VideoCapture(cfg.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头 {cfg.camera_index}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             max(1, cfg.target_fps), (w, h))

    judgments: list[dict] = []
    seen_taps: set[tuple] = set()
    lamp: dict[str, str] = {}
    start_ms = gd._now_ms()
    start_mono = time.monotonic()
    frame_i = 0

    print("[live] 就绪：左灯=左槌 右灯=右槌；判定敲击时对应灯亮绿")
    print("[live] y=判对(蓝)  n=判错(红)  q=结束")
    print(f"[live] 输出：{out_path.resolve()}")

    def flush() -> None:
        with out_path.open("w", encoding="utf-8") as f:
            for j in judgments:
                f.write(json.dumps(j, ensure_ascii=False) + "\n")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rec = ctrl.recognizer
            # 记住调用前的 stroke（tap 产生时 stroke 已被清空，用它还原行程/回弹）
            prev_strokes = {hh: dict(s) for hh, s in rec._strokes.items() if s}
            state, actions = ctrl.process_frame(frame)
            now = gd._now_ms()

            # 检测本帧新产生的 tap
            for tap in rec._taps:
                key = (tap.t_ms, tap.hand, tap.zone)
                if key in seen_taps:
                    continue
                seen_taps.add(key)

                hist = list(rec._history(tap.hand))
                ys = [p[2] for p in hist] or [tap.y]
                peak = max(ys)
                travel = round(peak - ys[0], 1)
                rebound = round(peak - ys[-1], 1)
                s = prev_strokes.get(tap.hand, {})
                if s:
                    travel = round(s["peak_y"] - s["start_y"], 1)

                j = {
                    "idx": len(judgments) + 1,
                    "t": round((now - start_ms) / 1000.0, 2),
                    "ts_ms": tap.t_ms,
                    "hand": tap.hand,
                    "zone": tap.zone,
                    "conf": tap.confidence,
                    "travel": travel,
                    "rebound": rebound,
                    "feedback": None,
                }
                judgments.append(j)
                lamp[tap.hand] = "green"
                flush()
                print(f"[判定#{j['idx']}] {tap.hand}/{tap.zone} "
                      f"travel={travel} rebound={rebound} conf={tap.confidence} —— 请按 y/n")

            # 键盘反馈
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k in (ord("y"), ord("n")):
                target = None
                for j in reversed(judgments):
                    if j["feedback"] is None:
                        target = j
                        break
                if target:
                    target["feedback"] = "y" if k == ord("y") else "n"
                    lamp[target["hand"]] = "blue" if k == ord("y") else "red"
                    flush()
                    print(f"[反馈] 判定#{target['idx']} -> {target['feedback']}")
                else:
                    print("[反馈] 暂无待反馈的判定")

            # 绘制
            disp = cv2.flip(frame, 1) if cfg.mirror else frame
            shown = ctrl.draw_overlay(disp, state)
            draw_lamps(shown, lamp, judgments)
            writer.write(shown)
            cv2.imshow("DrumBeat Live Trainer", shown)

            frame_i += 1
            target_t = frame_i / max(1, cfg.target_fps)
            elapsed = time.monotonic() - start_mono
            if elapsed < target_t:
                time.sleep(target_t - elapsed)
    finally:
        cap.release()
        writer.release()
        ctrl.stop()

    dur = (gd._now_ms() - start_ms) / 1000.0
    yc = sum(1 for j in judgments if j["feedback"] == "y")
    nc = sum(1 for j in judgments if j["feedback"] == "n")
    print(f"[live] 结束：{frame_i} 帧 / {dur:.1f}s / 判定 {len(judgments)} 条 "
          f"(判对 {yc} / 判错 {nc} / 未反馈 {len(judgments)-yc-nc})")
    print(f"[live] 数据：{out_path.resolve()}")


if __name__ == "__main__":
    main()
