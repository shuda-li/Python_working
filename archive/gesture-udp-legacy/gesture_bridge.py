"""手势事件 → 游戏虚拟输入桥接层。

手势识别运行在独立进程（gesture_drum.py），通过 UDP 发送 drumbeat.gesture.v1 JSON。
本模块只依赖标准库，不引入 OpenCV / MediaPipe，避免污染游戏虚拟环境。

设计约定：
- 事件按 event_id 去重，UDP 丢包不会造成重复触发。
- Press 的时间戳用「消费时刻 - latency_ms」，把视觉链路延迟回填到现有判定数学里。
- 持续状态（left/right/jump）用单调时钟维护 TTL，帧循环通过 InputManager.apply_gesture 注入。
"""
from __future__ import annotations

import json
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

SCHEMA = "drumbeat.gesture.v1"


@dataclass
class GestureEvent:
    event_id: int
    action: str
    params: dict
    confidence: float
    received_at: float


class GestureBridge:
    """后台 UDP 监听器，缓存动作事件与持续状态。"""

    # 动作 → (游戏动作, 持续时长秒)。None 表示由 facing_provider 决定方向。
    ACTION_MAP: dict[str, tuple[str | None, float]] = {
        "left": ("left", 0.22),
        "right": ("right", 0.22),
        "forward": (None, 1.20),
        "attack": ("attack", 0.06),
        "jump": ("jump", 0.22),
        "crouch": ("down", 0.25),
        "dodge": ("dash", 0.12),
        "finisher": ("finisher", 0.12),
        "turn_left": ("left", 0.09),
        "turn_right": ("right", 0.09),
    }

    def __init__(self, host: str = "127.0.0.1", port: int = 9977,
                 latency_ms: float = 0.0, max_events: int = 64) -> None:
        self.host = host
        self.port = int(port)
        self.latency_ms = float(latency_ms)
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._lock = threading.Lock()
        self._queue: deque[GestureEvent] = deque(maxlen=max_events)
        self._seen_ids: set[int] = set()
        self._holds: dict[str, float] = {}
        self._last_event: GestureEvent | None = None
        self.last_error: str | None = None

    # ------------------------------------------------------------------ 生命周期
    def start(self) -> None:
        if self._running:
            return
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((self.host, self.port))
        self._sock.settimeout(0.25)
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="gesture-udp", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._sock is not None:
            self._sock.close()
            self._sock = None
        with self._lock:
            self._queue.clear()
            self._holds.clear()

    # ------------------------------------------------------------------ 接收
    def _loop(self) -> None:
        while self._running:
            try:
                data, _ = self._sock.recvfrom(8192)  # type: ignore[union-attr]
                event = json.loads(data.decode("utf-8"))
            except socket.timeout:
                continue
            except Exception as exc:
                self.last_error = str(exc)
                continue
            if event.get("schema") != SCHEMA or event.get("type") != "action":
                continue
            action = event.get("action")
            if action not in self.ACTION_MAP:
                continue
            eid = int(event.get("event_id", -1))
            with self._lock:
                if eid in self._seen_ids:
                    continue
                self._seen_ids.add(eid)
                if len(self._seen_ids) > 512:
                    self._seen_ids = set(list(self._seen_ids)[-256:])
                ge = GestureEvent(
                    event_id=eid,
                    action=action,
                    params=dict(event.get("params") or {}),
                    confidence=float(event.get("confidence", 0.0)),
                    received_at=time.monotonic(),
                )
                self._queue.append(ge)
                self._last_event = ge
                game_action, duration = self.ACTION_MAP[action]
                if game_action is None:
                    # forward 的方向在 apply() 时由 facing_provider 决定，这里先不写 holds
                    continue
                # params.hold_ms 可覆盖默认时长（姿态控制的持续按住刷新用）
                hold_ms = ge.params.get("hold_ms")
                if hold_ms is not None:
                    try:
                        duration = max(0.05, float(hold_ms) / 1000.0)
                    except (TypeError, ValueError):
                        pass
                self._holds[game_action] = ge.received_at + duration

    # ------------------------------------------------------------------ 消费
    def drain(self) -> list[GestureEvent]:
        with self._lock:
            events = list(self._queue)
            self._queue.clear()
        return events

    def active_holds(self) -> dict[str, bool]:
        now = time.monotonic()
        with self._lock:
            expired = [k for k, until in self._holds.items() if until <= now]
            for k in expired:
                self._holds.pop(k, None)
            return {k: True for k in self._holds}

    def last_event(self) -> GestureEvent | None:
        with self._lock:
            return self._last_event

    def status(self) -> dict:
        ev = self.last_event()
        return {
            "running": self._running,
            "endpoint": f"{self.host}:{self.port}",
            "queued": len(self._queue),
            "holds": list(self.active_holds().keys()),
            "last_action": None if ev is None else ev.action,
            "last_confidence": None if ev is None else ev.confidence,
            "error": self.last_error,
        }

    def clear_holds(self) -> None:
        with self._lock:
            self._holds.clear()
