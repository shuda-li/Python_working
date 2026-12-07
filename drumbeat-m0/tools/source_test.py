"""后端替换自测：两个 `HandSource` 实现 + 工厂 + 注入链路（不开摄像头）。

验证的是「换后端不用改 Presenter 与 View」这件事：
1. 两个后端都满足 `HandSource` 协议；
2. 工厂按名字造出正确的实现，未知名字报错；
3. Gesture Recognizer 模型能真正加载并出结果（喂一张合成图，不开摄像头）；
4. `PoseService` 对任意后端一视同仁：注入的动作名与方向突进都正确。

用法（在 drumbeat-m0 目录下）：
    python tools/source_test.py
验收标准：最后一行打印 `SOURCE: PASS`。
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drumbeat.gesture.params import load_params              # noqa: E402
from drumbeat.gesture.service import PoseService             # noqa: E402
from drumbeat.inputs import InputFrame                       # noqa: E402
from drumbeat.model.hand_source import HandData, HandFrame, HandSource  # noqa: E402
from drumbeat.model.sources import KINDS, make_source, next_kind  # noqa: E402

FIST = [0.82, 0.84, 0.80, 0.90]
OPEN = [1.70, 1.85, 1.80, 1.65]

_fails: list[str] = []
_checks = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global _checks
    _checks += 1
    if cond:
        print(f"  [ok] {name}" + (f"  ({detail})" if detail else ""))
    else:
        print(f"  [FAIL] {name}  ({detail})")
        _fails.append(name)


class FakeSource:
    """测试用的假后端：按脚本吐 `HandFrame`。"""

    name = "fake"

    def __init__(self, frames):
        self._frames = list(frames)
        self.error = ""
        self.fps = 30.0
        self.latency_ms = 5.0
        self.preview_frame = None
        self.preview_frame_data = None
        self.started = False

    def start(self) -> bool:
        self.started = True
        return True

    def stop(self) -> None:
        self.started = False

    def poll(self):
        return self._frames[0] if self._frames else None

    def drain(self):
        out, self._frames = self._frames, []
        return out


def frames(seq, fps: float = 30.0):
    """[(持续秒数, {side: (ratios, x)})] → HandFrame 列表。"""
    out = []
    t = 0.0
    dt = 1.0 / fps
    for dur, hands in seq:
        steps = max(1, int(round(dur / dt)))
        for _ in range(steps):
            t += dt
            hs = {}
            for side, spec in hands.items():
                ratios, x = spec if isinstance(spec, tuple) else (spec, 0.5)
                h = HandData(side=side, ratios=list(ratios), has_3d=True)
                h.x = x * 640
                h.y = 0.5 * 480
                hs[side] = h
            out.append(HandFrame(t=t, hands=hs, frame_w=640, frame_h=480))
    return out


def main() -> int:
    p = load_params()

    print("两个后端都实现 HandSource 协议")
    geo = make_source("mp_geometric", p)
    ges = make_source("mp_gesture", p)
    check("几何后端满足协议", isinstance(geo, HandSource), type(geo).__name__)
    check("模型后端满足协议", isinstance(ges, HandSource), type(ges).__name__)
    check("工厂认得全部后端", set(KINDS) == {"mp_geometric", "mp_gesture"},
          f"KINDS={KINDS}")
    try:
        make_source("nope", p)
        check("未知后端报错", False)
    except ValueError as exc:
        check("未知后端报错", True, str(exc))
    check("F7 轮换", next_kind("mp_geometric") == "mp_gesture"
          and next_kind("mp_gesture") == "mp_geometric")

    print("\n模型能加载并出结果（合成图，不开摄像头）")
    try:
        import numpy as np
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        from drumbeat.model.mp_gesture import ensure_model

        path = ensure_model()
        with open(path, "rb") as f:
            buf = f.read()
        opts = vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=buf),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
        )
        rec = vision.GestureRecognizer.create_from_options(opts)
        img = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=np.zeros((240, 320, 3), dtype=np.uint8))
        res = rec.recognize(img)
        check("模型文件可加载", True, f"{os.path.basename(path)} {len(buf) / 1e6:.1f}MB")
        check("空白图不产出误检", not getattr(res, "hand_landmarks", []))
        rec.close()
    except Exception as exc:
        check("模型文件可加载", False, f"{type(exc).__name__}: {exc}")

    print("\n标签解析（构造一份模型结果）")

    class Cat:
        def __init__(self, name, score):
            self.category_name = name
            self.score = score

    class Pt:
        def __init__(self, x, y, z):
            self.x, self.y, self.z = x, y, z

    class Res:
        hand_landmarks = [[Pt(0.5, 0.5, 0.0)] * 21]
        hand_world_landmarks = [[Pt(0.0, 0.0, 0.0)] * 21]
        handedness = [[Cat("Right", 0.97)]]
        gestures = [[Cat("Closed_Fist", 0.91)]]

    data = ges._build_frame(Res(), 640, 480, 1.0)
    check("镜像补偿后手侧翻转（swap_hands=true）", "left" in data.hands,
          f"hands={list(data.hands)}")
    hand = next(iter(data.hands.values()), None)
    check("标签与置信度传到 HandData",
          hand is not None and hand.label == "Closed_Fist"
          and abs(hand.label_score - 0.91) < 1e-6,
          f"label={getattr(hand, 'label', None)} score={getattr(hand, 'label_score', None)}")
    check("关键点与 world 坐标都在",
          hand is not None and bool(hand.lm) and hand.world is not None)

    print("\nPoseService 对任意后端一视同仁")
    svc = PoseService(p)
    svc.enabled = True
    svc.source = FakeSource(frames([(0.6, {"right": FIST})]))
    f = InputFrame()
    fired = svc.poll_into(f, 10.0, {})
    check("握拳 → 注入 right", "right" in f.held, f"held={f.held}")
    check("走位是持续状态，不产生边沿 Press", not f.presses,
          f"presses={[x.action for x in f.presses]}")

    print("\n按住状态跨摄像头帧保持（走位 = 一直走，不是「一帧走一下」）")
    svc_hold = PoseService(p)
    svc_hold.enabled = True
    svc_hold.source = FakeSource(frames([(0.4, {"right": FIST})]))
    ticks = [InputFrame() for _ in range(8)]
    for f_h in ticks:
        svc_hold.poll_into(f_h, 10.0, {})
    check("无新帧的 tick 仍保持走位（摄像头 30fps / 主循环 240fps）",
          all("right" in f_h.held for f_h in ticks),
          f"held={[sorted(f_h.held) for f_h in ticks]}")

    svc_leave = PoseService(p)
    svc_leave.enabled = True
    svc_leave.source = FakeSource(frames([(0.3, {"right": FIST}), (0.3, {})]))
    f_l1, f_l2 = InputFrame(), InputFrame()
    svc_leave.poll_into(f_l1, 10.0, {})
    svc_leave.poll_into(f_l2, 10.0, {})
    check("手离开画面后走位立即停止（松手要停）",
          "right" not in f_l1.held and "right" not in f_l2.held,
          f"held={sorted(f_l1.held)} / {sorted(f_l2.held)}")

    svc_a = PoseService(p)
    svc_a.enabled = True
    svc_a.source = FakeSource(frames([(0.6, {"right": [1.73, 1.87, 1.07, 0.97]})]))
    fa = InputFrame()
    svc_a.poll_into(fa, 10.0, {})
    check("比耶 → 边沿事件转成 attack Press",
          any(x.action == "attack" for x in fa.presses),
          f"presses={[x.action for x in fa.presses]}")

    p_dash = dict(p)
    p_dash["enable_dodge"] = True
    svc2 = PoseService(p_dash)
    svc2.enabled = True
    svc2.source = FakeSource(frames([
        (0.3, {"right": (FIST, 0.30)}),
        (0.2, {"right": (FIST, 0.75)}),
    ]))
    f2 = InputFrame()
    svc2.poll_into(f2, 10.0, {})
    check("右甩 → 注入 dash_right（方向突进）",
          any(x.action == "dash_right" for x in f2.presses),
          f"presses={[x.action for x in f2.presses]}")

    print(f"\n共 {_checks} 项，失败 {len(_fails)} 项")
    print("SOURCE: PASS" if not _fails else "SOURCE: FAIL")
    return 0 if not _fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
