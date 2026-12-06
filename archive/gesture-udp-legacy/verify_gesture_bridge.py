#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""手势 UDP 桥接层验证（游戏虚拟环境即可运行，不需要摄像头依赖）。"""
from __future__ import annotations

import json
import os
import socket
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

sys.path.insert(0, "drumbeat-m0")
import pygame  # noqa: E402

pygame.init()

from drumbeat.gesture_bridge import GestureBridge, SCHEMA  # noqa: E402
from drumbeat.inputs import InputFrame, InputManager  # noqa: E402

PASS = 0
FAIL = 0
PORT = 19977


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"[PASS] {name}")
    else:
        FAIL += 1
        print(f"[FAIL] {name}  {detail}")


def send(action: str, event_id: int, latency: float = 0.0, params: dict | None = None) -> None:
    payload = {
        "schema": SCHEMA,
        "type": "action",
        "event_id": event_id,
        "ts_ms": int(time.monotonic() * 1000),
        "action": action,
        "params": params or {"zone": "center", "tap_count": 1},
        "confidence": 0.91,
    }
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.sendto(json.dumps(payload).encode("utf-8"), ("127.0.0.1", PORT))
    sock.close()


def main() -> int:
    bridge = GestureBridge(port=PORT, latency_ms=120.0)
    inputs = InputManager()
    inputs.attach_gesture(bridge, facing_provider=lambda: -1)
    bridge.start()
    time.sleep(0.15)

    send("attack", 1)
    send("forward", 2, params={"hold_ms": 1200})
    send("attack", 1)          # 重复 event_id，应被丢弃
    send("unknown_action", 3)  # 未知动作，应被忽略
    time.sleep(0.25)

    frame = InputFrame()
    inputs.apply_gesture(frame, audio_time=10.0)

    names = [p.action for p in frame.presses]
    check("攻击映射为 attack", "attack" in names, str(names))
    check("面向左时前进映射为 left", "left" in names, str(names))
    check("重复 event_id 未重复触发", names.count("attack") == 1, str(names))
    check("未知动作被忽略", "unknown_action" not in names, str(names))
    check("延迟补偿写入时间戳",
          any(abs(p.audio_time - 9.88) < 1e-6 for p in frame.presses if p.action == "attack"),
          str([(p.action, p.audio_time) for p in frame.presses]))
    check("持续状态保持", frame.held.get("left") is True, str(frame.held))
    check("桥接状态可查询", bridge.status()["last_action"] == "forward", str(bridge.status()))

    frame2 = InputFrame()
    inputs.apply_gesture(frame2, audio_time=11.0)
    check("事件消费后不重复", frame2.presses == [], str(frame2.presses))

    # 左右鼓面敲击 = 走位 + 攻击判定；同帧双敲只结算一次
    send("left", 10)
    send("right", 11)
    send("turn_right", 12)
    time.sleep(0.25)
    frame3 = InputFrame()
    inputs.apply_gesture(frame3, audio_time=12.0)
    names3 = [p.action for p in frame3.presses]
    check("敲鼓面注入 attack 判定", "attack" in names3, str(names3))
    check("同帧多敲只结算一次攻击", names3.count("attack") == 1, str(names3))
    check("敲鼓面同时保留走位", "left" in names3 and "right" in names3, str(names3))
    check("走位与攻击时间戳一致",
          len({round(p.audio_time, 4) for p in frame3.presses
               if p.action in ("left", "right", "attack")}) == 1,
          str([(p.action, p.audio_time) for p in frame3.presses]))

    bridge.stop()
    check("停止后监听关闭", bridge.status()["running"] is False)
    print(f"\n结果：{PASS} 通过 / {FAIL} 失败")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
