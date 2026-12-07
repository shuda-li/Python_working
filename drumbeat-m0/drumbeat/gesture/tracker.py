"""摄像头线程：MediaPipe 手部关键点 → `PoseSample`。

这一层**只负责取样**：不判断动作、不碰 pygame。线程产出两样东西：
* 姿态样本塞进队列，由游戏线程消费（保证映射与游戏帧同步）
* 一帧镜像画面给标定预览窗

为什么不用 `mp.solutions.hands`：mediapipe 1.x 已经移除旧 solutions API，
这里走 `tasks` 的 HandLandmarker，模型文件 `models/hand_landmarker.task`。
模型用 `model_asset_buffer` 读进来——工程放在中文路径下时，C++ 侧打不开
带中文的路径（errno=-1），读成 bytes 传进去就绕开了。
"""
from __future__ import annotations

import os
import threading
import time

# mediapipe 的 C++ 侧日志会刷屏，也会在重复创建时打一条无害的 ALREADY_EXISTS
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

MODEL_NAME = "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

# 手部 21 点连线（只用于预览窗画骨架）
HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
PALM_IDX = (0, 5, 9, 13, 17)
FINGERS = ((5, 8), (9, 12), (13, 16), (17, 20))   # (mcp, tip)
WRIST = 0


def model_path() -> str:
    from ..config import asset_dir

    # 模型跟素材放一起：assets/models/；开发期在 drumbeat-m0/models
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    dev = os.path.join(here, "models", MODEL_NAME)
    if os.path.isfile(dev):
        return dev
    packed = os.path.join(asset_dir(), "models", MODEL_NAME)
    return packed if os.path.isfile(packed) else dev


def _ensure_model() -> str:
    path = model_path()
    if os.path.isfile(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    import urllib.request

    urllib.request.urlretrieve(MODEL_URL, path)
    return path


class PoseTracker(threading.Thread):
    def __init__(self, params: dict, out_queue, read_state=None) -> None:
        super().__init__(daemon=True, name="pose-tracker")
        self.p = dict(params)
        self.queue = out_queue
        self.read_state = read_state or (lambda: ({}, {}))
        self.error = ""
        self.fps = 0.0
        self.latency_ms = 0.0
        self.started_ok = False
        self.preview_ok: bool | None = None
        self.preview_frame = None
        self.preview_sample = None
        self._stop_flag = threading.Event()
        self._cap = None
        self._landmarker = None

    # ------------------------------------------------------------------ 线程
    def stop(self) -> None:
        self._stop_flag.set()

    def run(self) -> None:
        try:
            self._open()
        except Exception as exc:
            self.error = str(exc)
            return
        self.started_ok = True
        last_t = time.perf_counter()
        frames = 0
        try:
            while not self._stop_flag.is_set():
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    time.sleep(0.01)
                    continue
                ts = time.perf_counter()
                if self.p.get("mirror", True):
                    frame = self._cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                rgb = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
                mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
                res = self._landmarker.detect_for_video(mp_img, int(ts * 1000))
                sample = self._build_sample(res, w, h, ts)
                try:
                    self.queue.put_nowait(sample)
                except Exception:
                    pass                      # 队列满就丢新样本，宁可旧不要积压
                self.latency_ms = (time.perf_counter() - ts) * 1000.0
                frames += 1
                now = time.perf_counter()
                if now - last_t >= 0.5:
                    self.fps = frames / (now - last_t)
                    frames = 0
                    last_t = now
                if self.p.get("preview", True):
                    # 只把最新一帧交出去，真正的 imshow 在主线程做（见 preview.py 说明）
                    self.preview_frame = frame
                    self.preview_sample = sample
        finally:
            try:
                self._landmarker.close()
            except Exception:
                pass
            try:
                self._cap.release()
            except Exception:
                pass
            try:
                self._cv2.destroyWindow("Drumbeat Pose Preview")
            except Exception:
                pass

    # ------------------------------------------------------------------ 初始化
    def _open(self) -> None:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._cv2, self._mp = cv2, mp
        w = int(self.p.get("frame_width", 640))
        h = int(self.p.get("frame_height", 480))
        idx = int(self.p.get("camera_index", 0))
        cap = self._open_camera(cv2, idx, w, h)
        if cap is None:
            raise RuntimeError(f"打不开摄像头（index={idx}），请检查设备占用或权限")
        # DirectShow 首次打开常常只按 ~1fps 出流（格式协商懒执行），关掉重开一次就回到 25–30fps。
        # 本机实测：单次打开 1fps、重开 30fps，与 MJPG/分辨率设置无关。
        # 重开失败要能兜回来——所以是「先放掉再开，开不出来就再试一次」。
        if self.p.get("reopen_camera", True):
            cap.release()
            again = self._open_camera(cv2, idx, w, h)
            if again is None:
                again = self._open_camera(cv2, idx, w, h)
            if again is None:
                raise RuntimeError("摄像头重开后不可用，可能被其他程序占用（微信/腾讯会议/QQ）")
            cap = again
        self._cap = cap

        path = _ensure_model()
        with open(path, "rb") as f:
            model_bytes = f.read()
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            # 默认 0.5 时坐在桌前这种背光/手在画面下缘的场景漏检很严重
            # （实测有一局 83% 的帧根本检不到手），调低到 0.35/0.4 换召回率。
            min_hand_detection_confidence=float(self.p.get("hand_detection_conf", 0.35)),
            min_hand_presence_confidence=float(self.p.get("hand_detection_conf", 0.35)),
            min_tracking_confidence=float(self.p.get("hand_tracking_conf", 0.40)),
        )
        self._landmarker = vision.HandLandmarker.create_from_options(opts)

    @staticmethod
    def _open_camera(cv2, idx: int, w: int, h: int):
        """按 DSHOW → 默认后端依次尝试，配置成 MJPG + 目标分辨率 + 30fps。"""
        for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
            cap = None
            try:
                cap = cv2.VideoCapture(idx, backend)
                if cap is None or not cap.isOpened():
                    continue
                # 不设 MJPG 时很多摄像头按 YUY2 出 640×480，帧率会被压到 1–2fps
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                cap.set(cv2.CAP_PROP_FPS, 30)
                ok, _ = cap.read()
                if ok:
                    return cap
            except Exception:
                pass
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
        return None

    # ------------------------------------------------------------------ 取样
    def _build_sample(self, res, w: int, h: int, ts: float):
        from . import shapes
        from .mapping import HandPose, PoseSample

        hands: dict[str, HandPose] = {}
        p = self.p
        threshold = float(p.get("fist_ratio_threshold", 1.15))
        min_fingers = int(p.get("fist_min_fingers", 4))
        use_3d = bool(p.get("fist_use_3d", True))
        swap = bool(p.get("swap_hands", False))
        worlds = getattr(res, "hand_world_landmarks", []) or []
        for i, lms in enumerate(getattr(res, "hand_landmarks", []) or []):
            if len(lms) < 21:
                continue
            label = "right"
            try:
                label = res.handedness[i][0].category_name.lower()
            except Exception:
                label = "right" if i == 0 else "left"
            side = label
            if swap:
                side = "left" if label == "right" else "right"
            if side in hands:
                continue                      # 同一侧重复检测：保留第一个
            lm = [(float(q.x), float(q.y), float(q.z)) for q in lms]
            px = sum(lm[k][0] for k in PALM_IDX) / len(PALM_IDX) * w
            py = sum(lm[k][1] for k in PALM_IDX) / len(PALM_IDX) * h

            # 3D world（米制真实形状，视角无关）优先；拿不到才退回 2D 投影。
            # 注意是 hand_world_landmarks，不是 world_landmarks——后者是 2D 归一点带 z，
            # 第一次接的时候用错过，两者在手转向摄像头时结论完全相反。
            world = None
            if i < len(worlds) and len(worlds[i]) >= 21:
                world = [(float(q.x), float(q.y), float(q.z)) for q in worlds[i]]
            ratios = shapes.ratios_3d(world) if (use_3d and world) else None
            has_3d = ratios is not None
            if ratios is None:
                ratios = shapes.ratios_2d(lm, w, h)
            angles = shapes.curl_angles_3d(world) or []
            ny = shapes.palm_normal(world)
            # 手面朝下用 (ny, |nz|) 二维判据；flip_left 由分析器比较三种约定后定
            pd = shapes.palm_down_features(world, side,
                                           bool(p.get("palmdown_flip_left", True)))
            conf = 1.0
            try:
                conf = float(res.handedness[i][0].score)
            except Exception:
                pass
            hands[side] = HandPose(
                side=side, x=px, y=py,
                fist=shapes.is_fist(ratios, threshold, min_fingers),
                fist_ratio=sum(ratios) / max(1, len(ratios)),
                confidence=conf,
                ratios=list(ratios),
                has_3d=has_3d,
                angles=list(angles),
                normal_y=None if ny is None else ny[1],
                palm_down=pd,
                # 原始观测一并带上：Presenter 层的 HandFrame 契约以关键点为准，
                # 派生量只是「允许后端预计算」，缺了也能由 presenter.features 补齐。
                lm=lm,
                world=world,
            )
        return PoseSample(t=ts, hands=hands, frame_w=int(w), frame_h=int(h))
