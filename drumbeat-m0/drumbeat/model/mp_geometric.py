"""后端实现：MediaPipe **HandLandmarker + 3D world 几何量**（现役后端）。

它与 `mp_gesture` 实现同一个 `HandSource` 协议。区别只在「手型怎么判」：

| | `mp_geometric` | `mp_gesture` |
| --- | --- | --- |
| 手型来源 | Presenter 用四指 3D 比值算 | 模型直接给 `Closed_Fist` / `Victory` 标签 |
| 阈值 | 采集数据定的（`fist_*` / `peace_*`） | 模型自带，无需调参 |
| 双手/时序动作 | 关键点时序 | 关键点时序（模型没有这类标签） |
| 可解释性 | 每一帧都有连续量，HUD 能画松紧条 | 只有离散标签 + 置信度 |

几何后端多给一个 `label=""`（没有标签），Presenter 的 `static_backend="auto"`
看到没有标签就自动退回几何判据——所以**换后端不需要改识别器**。
"""
from __future__ import annotations

import queue
import time

from .hand_source import HandFrame, frame_from_sample


class GeometricSource:
    """`HandSource` 实现：复用现役的 `PoseTracker` 线程，输出 `HandFrame`。"""

    name = "mp_geometric"

    def __init__(self, params: dict) -> None:
        self.p = dict(params)
        self.error = ""
        self.fps = 0.0
        self.latency_ms = 0.0
        self.started_ok = False
        self.preview_frame = None
        self.preview_frame_data: HandFrame | None = None
        self._queue: queue.Queue = queue.Queue(maxsize=60)
        self._tracker = None

    # ------------------------------------------------------------------ 协议
    def start(self) -> bool:
        if self._tracker is not None:
            return True
        from ..gesture.tracker import PoseTracker

        self.error = ""
        tracker = PoseTracker(self.p, self._queue)
        tracker.start()
        deadline = time.perf_counter() + 0.8
        while time.perf_counter() < deadline:
            if tracker.error or tracker.started_ok:
                break
            time.sleep(0.02)
        if tracker.error:
            self.error = tracker.error
            tracker.stop()
            return False
        self._tracker = tracker
        return True

    def stop(self) -> None:
        if self._tracker is not None:
            self._tracker.stop()
            self._tracker = None
        self.started_ok = False

    def poll(self) -> HandFrame | None:
        latest = None
        for data in self.drain():
            latest = data
        return latest

    def drain(self) -> list:
        out = []
        while True:
            try:
                sample = self._queue.get_nowait()
            except queue.Empty:
                break
            out.append(frame_from_sample(sample))
        self._sync_stats()
        return out

    # ------------------------------------------------------------------ 预览
    def _sync_stats(self) -> None:
        t = self._tracker
        if t is None:
            return
        self.fps = float(getattr(t, "fps", 0.0) or 0.0)
        self.latency_ms = float(getattr(t, "latency_ms", 0.0) or 0.0)
        self.started_ok = bool(getattr(t, "started_ok", False))
        if getattr(t, "error", ""):
            self.error = t.error
        frame = getattr(t, "preview_frame", None)
        sample = getattr(t, "preview_sample", None)
        if frame is not None and sample is not None:
            self.preview_frame = frame
            self.preview_frame_data = frame_from_sample(sample)
