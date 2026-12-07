"""后端实现：MediaPipe **Gesture Recognizer**（开源预训练模型）。

与 `mp_geometric` 实现同一个 `HandSource` 协议，Presenter 与 View 一行都不用改——
这就是「后端替换」的落地点：运行时按 F7 在两个后端之间切换。

**它给什么**：每只手的 21 点关键点 + world 坐标 + **手型标签**
（`Closed_Fist` / `Victory` / `Open_Palm` / `Thumb_Up` / `Thumb_Down` /
`Pointing_Up` / `ILoveYou` / `None`）与置信度。标签是模型给的，Presenter 层的
`StaticGestureRecognizer` 在 `static_backend="auto"` 时优先用它。

**它给不了什么**：拍手（双手时序）与横甩（单手速度）没有对应标签，
这两类动作**必须**在 Presenter 层用关键点时序算——换后端不影响它们。
标签只覆盖静态手型：握拳（走位/满堂彩）与比耶（攻击）。

模型：`models/gesture_recognizer.task`（8.4 MB，内含 hand_landmarker +
hand_gesture_recognizer 两个子模型）。中文路径下 C++ 侧打不开带中文的路径，
所以同样用 `model_asset_buffer` 读成 bytes 再传进去。
"""
from __future__ import annotations

import os
import queue
import threading
import time

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from .hand_source import PALM_IDX, HandData, HandFrame  # noqa: E402

MODEL_NAME = "gesture_recognizer.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
             "gesture_recognizer/float16/1/gesture_recognizer.task")


def model_path() -> str:
    from ..config import asset_dir

    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    dev = os.path.join(here, "models", MODEL_NAME)
    if os.path.isfile(dev):
        return dev
    packed = os.path.join(asset_dir(), "models", MODEL_NAME)
    return packed if os.path.isfile(packed) else dev


def ensure_model() -> str:
    path = model_path()
    if os.path.isfile(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    import urllib.request

    urllib.request.urlretrieve(MODEL_URL, path)
    return path


class GestureRecognizerSource:
    """`HandSource` 实现：摄像头线程 + Gesture Recognizer。"""

    name = "mp_gesture"

    def __init__(self, params: dict) -> None:
        self.p = dict(params)
        self.error = ""
        self.fps = 0.0
        self.latency_ms = 0.0
        self.started_ok = False
        self.preview_frame = None
        self.preview_frame_data: HandFrame | None = None
        self._queue: queue.Queue = queue.Queue(maxsize=60)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap = None
        self._rec = None
        self._cv2 = None
        self._mp = None

    # ------------------------------------------------------------------ 协议
    def start(self) -> bool:
        if self._thread is not None:
            return True
        self.error = ""
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="gesture-recognizer")
        self._thread.start()
        deadline = time.perf_counter() + 0.8
        while time.perf_counter() < deadline:
            if self.error or self.started_ok:
                break
            time.sleep(0.02)
        if self.error:
            self._thread = None
            return False
        return True

    def stop(self) -> None:
        self._stop.set()
        self._thread = None
        self.started_ok = False

    def poll(self) -> HandFrame | None:
        """取最新一帧观测；队列里积压的旧帧直接丢弃（只关心「现在」）。"""
        latest = None
        while True:
            try:
                latest = self._queue.get_nowait()
            except queue.Empty:
                break
        return latest

    def drain(self) -> list:
        """把队列里积压的帧全部取出来（时序判据要逐帧喂，不能丢）。"""
        out = []
        while True:
            try:
                out.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return out

    # ------------------------------------------------------------------ 线程
    def _run(self) -> None:
        try:
            self._open()
        except Exception as exc:
            self.error = str(exc)
            return
        self.started_ok = True
        last_t = time.perf_counter()
        frames = 0
        try:
            while not self._stop.is_set():
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    time.sleep(0.01)
                    continue
                ts = time.perf_counter()
                if self.p.get("mirror", True):
                    frame = self._cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                rgb = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
                img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
                res = self._rec.recognize_for_video(img, int(ts * 1000))
                data = self._build_frame(res, w, h, ts)
                try:
                    self._queue.put_nowait(data)
                except Exception:
                    pass
                self.latency_ms = (time.perf_counter() - ts) * 1000.0
                frames += 1
                now = time.perf_counter()
                if now - last_t >= 0.5:
                    self.fps = frames / (now - last_t)
                    frames = 0
                    last_t = now
                if self.p.get("preview", True):
                    self.preview_frame = frame
                    self.preview_frame_data = data
        finally:
            for closer in (getattr(self._rec, "close", None),
                           getattr(self._cap, "release", None)):
                try:
                    if closer is not None:
                        closer()
                except Exception:
                    pass

    def _open(self) -> None:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        from ..gesture.tracker import PoseTracker

        self._cv2, self._mp = cv2, mp
        w = int(self.p.get("frame_width", 640))
        h = int(self.p.get("frame_height", 480))
        idx = int(self.p.get("camera_index", 0))
        cap = PoseTracker._open_camera(cv2, idx, w, h)
        if cap is None:
            raise RuntimeError(f"打不开摄像头（index={idx}），请检查设备占用或权限")
        if self.p.get("reopen_camera", True):
            cap.release()
            again = PoseTracker._open_camera(cv2, idx, w, h)
            if again is None:
                again = PoseTracker._open_camera(cv2, idx, w, h)
            if again is None:
                raise RuntimeError("摄像头重开后不可用，可能被其他程序占用")
            cap = again
        self._cap = cap

        path = ensure_model()
        with open(path, "rb") as f:
            model_bytes = f.read()
        opts = vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=float(self.p.get("hand_detection_conf", 0.35)),
            min_hand_presence_confidence=float(self.p.get("hand_detection_conf", 0.35)),
            min_tracking_confidence=float(self.p.get("hand_tracking_conf", 0.40)),
        )
        self._rec = vision.GestureRecognizer.create_from_options(opts)

    # ------------------------------------------------------------------ 取样
    def _build_frame(self, res, w: int, h: int, ts: float) -> HandFrame:
        hands: dict = {}
        swap = bool(self.p.get("swap_hands", False))
        lms_all = getattr(res, "hand_landmarks", []) or []
        worlds = getattr(res, "hand_world_landmarks", []) or []
        for i, lms in enumerate(lms_all):
            if len(lms) < 21:
                continue
            label_side = "right"
            try:
                label_side = res.handedness[i][0].category_name.lower()
            except Exception:
                label_side = "right" if i == 0 else "left"
            side = label_side
            if swap:
                side = "left" if label_side == "right" else "right"
            if side in hands:
                continue
            lm = [(float(q.x), float(q.y), float(q.z)) for q in lms]
            world = None
            if i < len(worlds) and len(worlds[i]) >= 21:
                world = [(float(q.x), float(q.y), float(q.z)) for q in worlds[i]]
            gesture, gscore = "", 0.0
            try:
                cats = res.gestures[i]
                if cats:
                    gesture = str(cats[0].category_name)
                    gscore = float(cats[0].score)
            except Exception:
                pass
            conf = 1.0
            try:
                conf = float(res.handedness[i][0].score)
            except Exception:
                pass
            n = len(PALM_IDX)
            hands[side] = HandData(
                side=side,
                lm=lm,
                world=world,
                score=conf,
                label=gesture,
                label_score=gscore,
                x=sum(lm[k][0] for k in PALM_IDX) / n * w,
                y=sum(lm[k][1] for k in PALM_IDX) / n * h,
            )
        return HandFrame(t=ts, hands=hands, frame_w=int(w), frame_h=int(h))
