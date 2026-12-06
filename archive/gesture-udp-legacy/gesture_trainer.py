"""敲击判定训练录制器。
用途：用户对着摄像头做一串敲击/非敲击动作，脚本逐帧记录双手的完整轨迹
与程序判定细节，同时录一段带 AR 叠加的视频。结束后由 AI 回放分析，
独立判断"哪几下算敲到"，与程序判定对照，用于校准阈值。

用法：
    python gesture_trainer.py --display
    python gesture_trainer.py --display --seconds 40
按 q 提前结束；或到 --seconds 秒数自动结束。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

import gesture_drum as gd


def _vy_from_history(hist, now_ms: int, window_ms: int) -> float:
    """用与程序相同的口径重算垂直速度（px/s，向下为正）。"""
    if len(hist) < 2:
        return 0.0
    t0, _, y0 = hist[0]
    dt = (now_ms - t0) / 1000.0
    return 0.0 if dt <= 0.004 else (float(hist[-1][2]) - y0) / dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--display", action="store_true", help="显示 AR 叠加预览窗")
    ap.add_argument("--seconds", type=int, default=0, help="录制秒数，0=按q结束")
    ap.add_argument("--out", default="output/train_session.jsonl", help="帧数据输出")
    ap.add_argument("--video", default="output/train_session.mp4", help="视频输出(带叠加)")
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

    start_ms = gd._now_ms()
    start_mono = time.monotonic()
    frame_i = 0
    print(f"[trainer] 录制开始 out={out_path} video={video_path}")
    print("[trainer] 请在椭圆内做敲击/非敲击动作；按 q 结束")
    print(f"[trainer] 椭圆={ctrl.recognizer.geo or '等待首帧自动计算'}")

    try:
        with out_path.open("w", encoding="utf-8") as f:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                now = gd._now_ms()
                state, actions = ctrl.process_frame(frame)

                rec = ctrl.recognizer
                # 每只手的原始轨迹 + 程序内部判定量
                hands_rec: dict[str, dict] = {}
                for hkey in ("left", "right", "single"):
                    hist = rec._history(hkey)
                    if not hist:
                        continue
                    stroke = rec._strokes.get(hkey)
                    s_rec = None
                    if stroke:
                        travel = stroke["peak_y"] - stroke["start_y"]
                        rebound = stroke["peak_y"] - hist[-1][2]
                        s_rec = {
                            "start_t": stroke["start_t"],
                            "start_y": round(stroke["start_y"], 1),
                            "peak_y": round(stroke["peak_y"], 1),
                            "travel": round(travel, 1),
                            "rebound": round(rebound, 1),
                        }
                    tip = ctrl._hand_tips.get(hkey, {})
                    hands_rec[hkey] = {
                        "x": round(hist[-1][1], 1),
                        "y": round(hist[-1][2], 1),
                        "vy": round(_vy_from_history(hist, now, cfg.velocity_window_ms), 1),
                        "inside": bool(tip.get("inside", False)),
                        "zone": tip.get("zone", ""),
                        "score": round(tip.get("score", 0.0), 3),
                        "stroke": s_rec,
                        "cooldown_left": max(0, rec._cooldowns.get(hkey, 0) - now),
                    }

                frame_rec = {
                    "frame": frame_i,
                    "t": now - start_ms,
                    "state": state.get("state"),
                    "hands": hands_rec,
                    "taps": [{"t": t.t_ms - start_ms, "zone": t.zone,
                              "hand": t.hand} for t in rec._taps],
                    "actions": [{"action": a["action"],
                                 "params": a.get("params", {})}
                                for a in actions],
                }
                f.write(json.dumps(frame_rec, ensure_ascii=False) + "\n")

                disp = cv2.flip(frame, 1) if cfg.mirror else frame
                shown = ctrl.draw_overlay(disp, state)
                # 顶部叠加训练信息
                cv2.putText(shown, f"TRAIN t={(now-start_ms)/1000:.1f}s  q:quit",
                            (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (120, 220, 120), 2)
                writer.write(shown)
                if args.display:
                    cv2.imshow("DrumBeat Trainer", shown)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_i += 1
                if args.seconds and (time.monotonic() - start_mono) >= args.seconds:
                    break

                # 维持目标帧率
                loop_dt = time.monotonic() - start_mono
                target_t = frame_i / max(1, cfg.target_fps)
                if loop_dt < target_t:
                    time.sleep(target_t - loop_dt)
    finally:
        cap.release()
        writer.release()
        ctrl.stop()

    dur = (gd._now_ms() - start_ms) / 1000.0
    print(f"[trainer] 结束：{frame_i} 帧 / {dur:.1f}s")
    print(f"[trainer] 帧数据：{out_path.resolve()}")
    print(f"[trainer] 视频：{video_path.resolve()}")


if __name__ == "__main__":
    main()
