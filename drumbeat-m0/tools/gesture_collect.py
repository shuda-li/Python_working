"""手势引导采集：按提示做动作，逐帧记录**原始 21 点**（2D 归一 + 3D world）。

为什么不复用游戏里的 tracker：tracker 只输出手掌中心和握拳比值，
没有逐指比值、没有 3D 坐标、没有 MediaPipe 原始 handedness 标签。
规则会反复改（这轮已经从「位移」整体换成「手型」），只记特征的话每改一次判据就得重采一遍。
记原始点则可以离线反复试各种判据。

用法（在 drumbeat-m0 目录下）：
    python tools/gesture_collect.py --set fist          # 采第 1 组：握拳
    python tools/gesture_collect.py --set peace         # 第 2 组：比耶
    python tools/gesture_collect.py --list              # 看有哪些组
    python tools/gesture_collect.py --set fist --smoke  # 链路自检（1 次、0.5 秒、不弹窗）

按键：
    R = 重做当前这一次      S = 跳过当前动作      ESC = 结束（已采的都会落盘）

输出：`logs/collect-<组名>-<时间戳>.jsonl`
    第一行是 meta（参数、镜像/换手开关、帧尺寸），其后每行一帧：
    {"type":"frame","trial":动作id,"kind":"pos|neg","rep":第几次,"phase":"prep|rec|rest",
     "hands":[{"raw":MediaPipe原始标签,"side":换手补偿后的左右,"score":置信度,
               "lm":[[x,y,z]×21] 归一化坐标,"world":[[x,y,z]×21] 米制3D,"ratios":[四指比值]}]}

分析用 `tools/gesture_analyze.py`。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drumbeat.gesture.params import load_params  # noqa: E402
from drumbeat.gesture.tracker import (  # noqa: E402
    FINGERS, HAND_EDGES, PALM_IDX, WRIST, PoseTracker, _ensure_model,
)

# ---------------------------------------------------------------- 采集计划
# kind: pos = 应该触发该手势；neg = 不该触发（负样本比正样本更重要，误触发几乎都来自负样本没覆盖到）
# dur: 单次录制时长（秒）；reps: 重复次数；gap: 两次之间的准备时间（秒）
PLAN: dict[str, list[dict]] = {
    "fist": [
        {"id": "neutral", "kind": "base", "dur": 3.0, "reps": 1, "gap": 1.0,
         "text": "双手自然张开，放在你舒服的位置"},
        {"id": "right_fist", "kind": "pos", "dur": 2.0, "reps": 8, "gap": 1.2,
         "text": "右手握拳，保持不动（左手张开）"},
        {"id": "left_fist", "kind": "pos", "dur": 2.0, "reps": 8, "gap": 1.2,
         "text": "左手握拳，保持不动（右手张开）"},
        {"id": "both_fist", "kind": "pos", "dur": 1.5, "reps": 8, "gap": 1.2,
         "text": "双手同时握拳，保持"},
        {"id": "open_palm", "kind": "neg", "dur": 1.5, "reps": 6, "gap": 1.0,
         "text": "双手五指张开"},
        {"id": "half_fist", "kind": "neg", "dur": 1.5, "reps": 6, "gap": 1.0,
         "text": "双手半握：手指自然弯曲，但不要握紧"},
        {"id": "relaxed", "kind": "neg", "dur": 2.0, "reps": 6, "gap": 1.0,
         "text": "双手完全放松，像搭在桌上"},
        {"id": "fist_moving", "kind": "neg", "dur": 2.0, "reps": 6, "gap": 1.2,
         "text": "右手握拳，同时左右来回移动"},
        {"id": "fist_toggle", "kind": "neg", "dur": 3.0, "reps": 4, "gap": 1.2,
         "text": "右手反复握拳→松开→握拳（抓过渡过程）"},
        {"id": "point_index", "kind": "neg", "dur": 1.5, "reps": 5, "gap": 1.0,
         "text": "只伸出食指（其余三指蜷曲）"},
    ],
    "peace": [
        {"id": "neutral", "kind": "base", "dur": 3.0, "reps": 1, "gap": 1.0,
         "text": "双手自然张开"},
        {"id": "right_peace", "kind": "pos", "dur": 2.0, "reps": 8, "gap": 1.2,
         "text": "右手比耶（食指+中指伸直，环指+小指蜷曲）"},
        {"id": "left_peace", "kind": "pos", "dur": 2.0, "reps": 8, "gap": 1.2,
         "text": "左手比耶"},
        {"id": "both_peace", "kind": "pos", "dur": 1.5, "reps": 6, "gap": 1.2,
         "text": "双手同时比耶"},
        {"id": "open_palm", "kind": "neg", "dur": 1.5, "reps": 6, "gap": 1.0,
         "text": "双手五指张开"},
        {"id": "point_index", "kind": "neg", "dur": 1.5, "reps": 6, "gap": 1.0,
         "text": "只伸食指"},
        {"id": "three_fingers", "kind": "neg", "dur": 1.5, "reps": 6, "gap": 1.0,
         "text": "伸三根手指（食+中+环）"},
        {"id": "fist", "kind": "neg", "dur": 1.5, "reps": 6, "gap": 1.0,
         "text": "双手握拳"},
        {"id": "peace_moving", "kind": "neg", "dur": 2.0, "reps": 5, "gap": 1.2,
         "text": "右手比耶同时左右移动"},
        {"id": "peace_toggle", "kind": "neg", "dur": 3.0, "reps": 4, "gap": 1.2,
         "text": "右手反复比耶→张开→比耶"},
    ],
    "clap": [
        {"id": "neutral", "kind": "base", "dur": 3.0, "reps": 1, "gap": 1.0,
         "text": "双手自然张开，掌心相对"},
        {"id": "clap", "kind": "pos", "dur": 2.5, "reps": 10, "gap": 1.5,
         "text": "双手拍手（拍 2~3 下）"},
        {"id": "clap_single", "kind": "pos", "dur": 2.0, "reps": 8, "gap": 1.5,
         "text": "只拍一下，然后双手分开停住"},
        {"id": "slow_close", "kind": "neg", "dur": 3.0, "reps": 6, "gap": 1.2,
         "text": "慢慢把两手合拢（不要拍）"},
        {"id": "fist_close", "kind": "neg", "dur": 2.5, "reps": 6, "gap": 1.2,
         "text": "双手握拳，两拳互相靠近再分开"},
        {"id": "one_hand_wave", "kind": "neg", "dur": 2.5, "reps": 6, "gap": 1.2,
         "text": "只有右手在挥动，左手不动"},
        {"id": "both_swing", "kind": "neg", "dur": 2.5, "reps": 6, "gap": 1.2,
         "text": "双手同向左右摆动（像走路摆臂）"},
        {"id": "open_palm", "kind": "neg", "dur": 2.0, "reps": 5, "gap": 1.0,
         "text": "双手张开保持不动"},
    ],
    # 突进按用户 2026-12-07 拍板的定义：**任意手型、方向决定突进方向**。
    # 所以「握拳快速甩」是正样本（不是负样本），左右手四个方向都要采。
    "dodge": [
        {"id": "neutral", "kind": "base", "dur": 3.0, "reps": 1, "gap": 1.0,
         "text": "双手自然张开，放在画面中央"},
        {"id": "right_flick_right", "kind": "pos", "dur": 2.0, "reps": 10, "gap": 1.5,
         "text": "右手快速向右甩一下，然后停住（手型随意）"},
        {"id": "left_flick_left", "kind": "pos", "dur": 2.0, "reps": 10, "gap": 1.5,
         "text": "左手快速向左甩一下，然后停住（手型随意）"},
        {"id": "right_flick_left", "kind": "pos", "dur": 2.0, "reps": 8, "gap": 1.5,
         "text": "右手快速向左甩一下（这也算左突进）"},
        {"id": "left_flick_right", "kind": "pos", "dur": 2.0, "reps": 8, "gap": 1.5,
         "text": "左手快速向右甩一下（这也算右突进）"},
        {"id": "fist_flick_right", "kind": "pos", "dur": 2.0, "reps": 8, "gap": 1.5,
         "text": "右手握成拳，快速向右甩（握拳也算突进）"},
        {"id": "slow_move", "kind": "neg", "dur": 2.5, "reps": 6, "gap": 1.2,
         "text": "右手慢慢向右移，再慢慢移回（不要突然）"},
        {"id": "jitter", "kind": "neg", "dur": 2.0, "reps": 6, "gap": 1.2,
         "text": "右手在原地小幅来回抖，不要真的甩出去"},
        {"id": "clap", "kind": "neg", "dur": 2.5, "reps": 6, "gap": 1.2,
         "text": "双手拍手（应判跳跃，不能顺带判突进）"},
        {"id": "fist_hold", "kind": "neg", "dur": 2.0, "reps": 6, "gap": 1.0,
         "text": "右手握拳保持不动（只算走位）"},
    ],
    # 双手同时上举（跳跃现役判据）：2026-12-07 用户实测后替换掉拍手。
    # 正样本强调「突然、双手一起、抬到肩以上」；负样本覆盖「只抬一只手 / 慢慢抬 /
    # 胸前晃动 / 握拳静止 / 拍手 / 横向甩」——这些在实战里最容易误触。
    "lift": [
        {"id": "neutral", "kind": "base", "dur": 3.0, "reps": 1, "gap": 1.0,
         "text": "双手自然张开，放在胸前"},
        {"id": "both_lift", "kind": "pos", "dur": 2.0, "reps": 10, "gap": 1.5,
         "text": "双手同时快速上举到肩以上，然后放下"},
        {"id": "both_lift_fist", "kind": "pos", "dur": 2.0, "reps": 8, "gap": 1.5,
         "text": "双手握拳，同时快速上举（握拳也要能跳）"},
        {"id": "both_lift_small", "kind": "pos", "dur": 2.0, "reps": 8, "gap": 1.5,
         "text": "双手同时上举，幅度小一点（只到下巴）"},
        {"id": "one_hand_lift", "kind": "neg", "dur": 2.0, "reps": 8, "gap": 1.2,
         "text": "只抬右手，左手不动"},
        {"id": "slow_lift", "kind": "neg", "dur": 3.0, "reps": 6, "gap": 1.2,
         "text": "双手慢慢抬高，再慢慢放下"},
        {"id": "chest_sway", "kind": "neg", "dur": 2.5, "reps": 6, "gap": 1.2,
         "text": "双手在胸前小幅晃动"},
        {"id": "fist_hold", "kind": "neg", "dur": 2.0, "reps": 6, "gap": 1.0,
         "text": "双手握拳保持不动（只算满堂彩）"},
        {"id": "clap", "kind": "neg", "dur": 2.5, "reps": 6, "gap": 1.2,
         "text": "双手拍手（旧判据，不应触发上举）"},
        {"id": "flick", "kind": "neg", "dur": 2.0, "reps": 6, "gap": 1.2,
         "text": "右手快速向右甩（应判突进，不是跳跃）"},
    ],
    "palmdown": [
        {"id": "neutral", "kind": "base", "dur": 3.0, "reps": 1, "gap": 1.0,
         "text": "双手自然张开，掌心朝向摄像头"},
        {"id": "right_palmdown", "kind": "pos", "dur": 2.5, "reps": 8, "gap": 1.5,
         "text": "右手手面朝下（掌心朝下平放），保持"},
        {"id": "left_palmdown", "kind": "pos", "dur": 2.5, "reps": 8, "gap": 1.5,
         "text": "左手手面朝下，保持"},
        {"id": "both_palmdown", "kind": "pos", "dur": 2.5, "reps": 6, "gap": 1.5,
         "text": "双手手面朝下，保持"},
        {"id": "palmup", "kind": "neg", "dur": 2.5, "reps": 8, "gap": 1.5,
         "text": "右手掌心朝上（手背朝下），保持"},
        {"id": "palm_to_cam", "kind": "neg", "dur": 2.0, "reps": 6, "gap": 1.0,
         "text": "右手掌心正对摄像头"},
        {"id": "palm_side", "kind": "neg", "dur": 2.0, "reps": 6, "gap": 1.0,
         "text": "右手侧立（拇指朝上，掌心朝左）"},
        {"id": "fist", "kind": "neg", "dur": 2.0, "reps": 6, "gap": 1.0,
         "text": "双手握拳"},
        {"id": "relaxed", "kind": "neg", "dur": 2.0, "reps": 6, "gap": 1.0,
         "text": "双手自然下垂/搭在桌上"},
    ],
}

# 这些动作要求**双手同时在画面内**（新规则里满堂彩=双拳、跳跃=拍手都硬性依赖双手）。
# 实测（2026-12-06 首次采集）：双手同时入画很不稳定——8 次「双手握拳」里只有 2 次全程双手，
# 3 次全程单手、2 次完全无手；而且双手贴近（间距 24px）时 MediaPipe 会因遮挡只剩一只手。
# 所以采集时必须盯着预览窗右上角的 L/R 指示，缺手就重做（按 R）。
NEED_BOTH = {
    "neutral", "right_fist", "left_fist", "both_fist", "open_palm", "half_fist",
    "relaxed", "both_peace", "fist", "clap", "clap_single", "slow_close",
    "fist_close", "both_swing", "both_flick", "both_palmdown",
}

# 预览窗配色（BGR）
C_BG = (32, 30, 28)
C_TEXT = (235, 235, 235)
C_DIM = (150, 150, 155)
C_POS = (120, 200, 120)
C_NEG = (120, 170, 240)
C_BASE = (200, 200, 200)
C_WARN = (0, 200, 255)
KIND_COLOR = {"pos": C_POS, "neg": C_NEG, "base": C_BASE}


def _font(size: int):
    """中文得用 PIL 画（cv2.putText 不支持 CJK）。"""
    from PIL import ImageFont

    for name in ("msyhbd.ttc", "msyh.ttc", "simhei.ttf", "simsun.ttc"):
        path = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", name)
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


class TextLayer:
    """收集文字，最后一次性贴到画面上（避免每帧来回转 PIL 图像）。"""

    def __init__(self) -> None:
        self.items: list[tuple] = []

    def add(self, xy, text, size=18, color=C_TEXT) -> None:
        self.items.append((xy, str(text), size, color))

    def render(self, img):
        if not self.items:
            return img
        import numpy as np
        from PIL import Image, ImageDraw

        pil = Image.fromarray(img[:, :, ::-1])
        d = ImageDraw.Draw(pil)
        cache: dict = {}
        for (x, y), text, size, color in self.items:
            if size not in cache:
                cache[size] = _font(size)
            d.text((x, y), text, font=cache[size], fill=(color[2], color[1], color[0]))
        return np.asarray(pil)[:, :, ::-1].copy()


def draw_skeleton(cv2, img, hand: dict, w: int, h: int, color) -> None:
    pts = [(int(p[0] * w), int(p[1] * h)) for p in hand["lm"]]
    for a, b in HAND_EDGES:
        cv2.line(img, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        cv2.circle(img, (x, y), 4 if i in (0, 8, 12, 16, 20) else 3,
                   (255, 255, 255) if i in (8, 12, 16, 20) else color, -1, cv2.LINE_AA)


class Collector:
    def __init__(self, args) -> None:
        self.args = args
        self.p = load_params()
        self.cv2 = None
        self.cap = None
        self.landmarker = None
        self.fps = 0.0
        self.frames = 0
        self.out = None
        self.w = int(self.p.get("frame_width", 640))
        self.h = int(self.p.get("frame_height", 480))
        self.mirror = bool(self.p.get("mirror", True))
        self.swap = bool(self.p.get("swap_hands", False))
        self._disp_prev: dict = {}       # 仅用于窗口上显示实时速度，不写进数据

    # ------------------------------------------------------------ 初始化
    def open(self) -> None:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.cv2, self.mp = cv2, mp
        cap = PoseTracker._open_camera(cv2, int(self.p.get("camera_index", 0)), self.w, self.h)
        if cap is None:
            raise RuntimeError("打不开摄像头")
        # DirectShow 首次打开常只出 ~1fps，放掉重开一次回到 30fps（与 tracker 同一处理）
        cap.release()
        again = PoseTracker._open_camera(cv2, int(self.p.get("camera_index", 0)), self.w, self.h)
        if again is None:
            again = PoseTracker._open_camera(cv2, int(self.p.get("camera_index", 0)), self.w, self.h)
        if again is None:
            raise RuntimeError("摄像头重开后不可用，可能被其他程序占用")
        self.cap = again

        with open(_ensure_model(), "rb") as f:
            model_bytes = f.read()
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=float(self.p.get("hand_detection_conf", 0.35)),
            min_hand_presence_confidence=float(self.p.get("hand_detection_conf", 0.35)),
            min_tracking_confidence=float(self.p.get("hand_tracking_conf", 0.40)),
        )
        self.landmarker = vision.HandLandmarker.create_from_options(opts)

    def close(self) -> None:
        for fn in (getattr(self.landmarker, "close", None),
                   getattr(self.cap, "release", None)):
            try:
                if fn:
                    fn()
            except Exception:
                pass
        try:
            self.cv2.destroyAllWindows()
        except Exception:
            pass

    # ------------------------------------------------------------ 取样
    def grab(self, ts: float) -> tuple:
        """返回 (镜像后画面, hands 列表)。hands 里是原始数据，未做任何判据。"""
        cv2, mp = self.cv2, self.mp
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None, []
        if self.mirror:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        self.w, self.h = w, h
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect_for_video(mp_img, int(ts * 1000))

        hands = []
        lms = getattr(res, "hand_landmarks", []) or []
        # 注意属性名：mediapipe 1.1.1 是 `hand_world_landmarks`，不是 `world_landmarks`
        # （后者在这个版本上取不到，3D 坐标会全空——手面朝下的判据就废了）
        worlds = getattr(res, "hand_world_landmarks", None) or []
        for i, lm in enumerate(lms):
            if len(lm) < 21:
                continue
            raw, score = "right", 1.0
            try:
                raw = res.handedness[i][0].category_name.lower()
                score = float(res.handedness[i][0].score)
            except Exception:
                raw = "right" if i == 0 else "left"
            side = ("left" if raw == "right" else "right") if self.swap else raw

            pts = [(float(q.x) * w, float(q.y) * h) for q in lm]
            wx, wy = pts[WRIST]
            ratios = []
            for mcp, tip in FINGERS:
                d_mcp = ((pts[mcp][0] - wx) ** 2 + (pts[mcp][1] - wy) ** 2) ** 0.5
                d_tip = ((pts[tip][0] - wx) ** 2 + (pts[tip][1] - wy) ** 2) ** 0.5
                ratios.append(round(d_tip / max(1e-6, d_mcp), 4))

            world = []
            if i < len(worlds) and len(worlds[i]) >= 21:
                world = [[round(float(q.x), 5), round(float(q.y), 5), round(float(q.z), 5)]
                         for q in worlds[i]]
            hands.append({
                "raw": raw, "side": side, "score": round(score, 4),
                "lm": [[round(float(q.x), 5), round(float(q.y), 5), round(float(q.z), 5)]
                       for q in lm],
                "world": world,
                "ratios": ratios,
            })
        return frame, hands

    # ------------------------------------------------------------ 输出
    def write_meta(self, set_name: str) -> None:
        meta = {
            "type": "meta", "set": set_name, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mirror": self.mirror, "swap_hands": self.swap,
            "frame_w": self.w, "frame_h": self.h,
            "params": {k: self.p[k] for k in (
                "hand_detection_conf", "hand_tracking_conf", "fist_ratio_threshold",
                "fist_min_fingers", "camera_index", "frame_width", "frame_height")},
            "note": "lm=归一化2D(含z)，world=米制3D；ratios=四指(食/中/环/小)指尖腕距÷指根腕距",
        }
        self.out.write(json.dumps(meta, ensure_ascii=False) + "\n")
        self.out.flush()

    def write_frame(self, ts: float, trial: dict, rep: int, seg: int,
                    phase: str, hands: list) -> None:
        rec = {
            "type": "frame", "t": round(ts, 4),
            "trial": trial["id"], "kind": trial["kind"], "rep": rep, "seg": seg,
            "phase": phase, "need_both": trial["id"] in NEED_BOTH,
            "hands": hands, "w": self.w, "h": self.h,
        }
        self.out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------ 预览
    def render(self, frame, hands: list, trial: dict, rep: int, phase: str,
               left_s: float, total_s: float, note: str = "",
               step: str = "", next_text: str = "") -> None:
        cv2 = self.cv2
        img = frame.copy()
        h, w = img.shape[:2]
        now = time.perf_counter()
        present = {hd["side"] for hd in hands}
        for hd in hands:
            col = (120, 200, 120) if hd["side"] == "right" else (240, 170, 120)
            draw_skeleton(cv2, img, hd, w, h, col)

        # 顶部/底部压暗：让动作文字在复杂画面上也读得清
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 116), (18, 17, 16), -1)
        cv2.rectangle(overlay, (0, h - 96), (w, h), (18, 17, 16), -1)
        cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)

        # 右上角 L/R 在场指示：缺哪只手一眼看出来（双手动作缺手 = 这次白采）
        for i, side in enumerate(("left", "right")):
            x0 = w - 96 + i * 46
            ok = side in present
            cv2.rectangle(img, (x0, 8), (x0 + 38, 40),
                          (80, 200, 80) if ok else (60, 60, 200), -1 if ok else 2)
        tl = TextLayer()
        tl.add((w - 88, 12), "L", 20, C_TEXT)
        tl.add((w - 42, 12), "R", 20, C_TEXT)

        # 顶部：大字写清「现在做什么动作」，不让人对着窗口猜
        col = KIND_COLOR.get(trial["kind"], C_TEXT)
        tag = {"pos": "正样本·应该触发", "neg": "负样本·不该触发", "base": "基线"}[trial["kind"]]
        tl.add((10, 6), f"{step}  [{tag}]  第 {rep}/{trial['reps']} 次", 18, col)
        tl.add((10, 30), trial["text"], 28, C_TEXT)
        if next_text:
            tl.add((10, 68), f"下一动作：{next_text}", 15, C_DIM)
        # 阶段与进度
        if phase == "prep":
            tl.add((10, 92), f"准备… {left_s:.1f}s 后开始录制", 18, C_WARN)
        elif phase == "rec":
            bar = int((1.0 - left_s / max(0.01, total_s)) * (w - 20))
            cv2.rectangle(img, (10, 96), (w - 10, 104), (60, 60, 60), -1)
            cv2.rectangle(img, (10, 96), (10 + max(2, bar), 104), col, -1)
            tl.add((10, 106), f"录制中 {left_s:.1f}s", 16, C_TEXT)
        else:
            tl.add((10, 92), "休息…", 18, C_DIM)

        # 底部：实时量（采集时照着数值调整动作幅度）+ 按键帮助
        centers = {}
        for hd in hands:
            pts = [hd["lm"][i] for i in PALM_IDX]
            centers[hd["side"]] = (sum(p[0] for p in pts) / len(pts) * w,
                                   sum(p[1] for p in pts) / len(pts) * h)
        dynamic = []
        if {"left", "right"} <= centers.keys():
            gap_px = math.dist(centers["left"], centers["right"])
            dynamic.append(f"双手间距 {gap_px:.0f}px (合拢<{0.12 * w:.0f}px)")
        for side in ("left", "right"):
            c = centers.get(side)
            if c is None:
                self._disp_prev.pop(side, None)
                continue
            prev = self._disp_prev.get(side)
            vx = (c[0] - prev[0]) / max(1e-3, now - prev[1]) if prev else 0.0
            self._disp_prev[side] = (c[0], now)
            dynamic.append(f"{'左' if side == 'left' else '右'}手速度 {vx:+.0f}px/s")
        if dynamic:
            tl.add((10, h - 88), "  ".join(dynamic), 17, C_WARN)
        tl.add((10, h - 62), "R=重做本次   S=跳过这个动作   ESC=结束并保存", 16, C_DIM)

        # 每只手：原始标签 / 补偿后左右 / 四指比值
        y = 138
        for hd in hands:
            r = hd["ratios"]
            curled = sum(1 for v in r if v < float(self.p.get("fist_ratio_threshold", 1.45)))
            line = (f"{hd['side'].upper()}  (mp:{hd['raw']} {hd['score']:.2f})  "
                    f"食{r[0]:.2f} 中{r[1]:.2f} 环{r[2]:.2f} 小{r[3]:.2f}  蜷{curled}/4")
            tl.add((10, y), line, 17,
                   (120, 200, 120) if curled >= 3 else C_TEXT)
            y += 24
        if not hands:
            tl.add((10, 124), "未检测到手（hands=0）", 20, C_WARN)
        elif trial["id"] in NEED_BOTH and len(present) < 2:
            tl.add((10, 124), f"需要双手同时在画面内！当前只检出 {len(present)} 只"
                              "（缺手就按 R 重做）", 20, (60, 60, 255))
        if note:
            tl.add((10, h - 38), note, 19, (60, 60, 255))
        tl.add((w - 120, h - 30), f"{self.fps:4.1f} fps", 16, C_DIM)
        img = tl.render(img)
        cv2.imshow("手势采集", img)

    # ------------------------------------------------------------ 开录前等手入画
    def _wait_hands(self, trial: dict, need: int, timeout: float = 12.0) -> None:
        """开录前先等手进画面。

        缺手采出来的段是废数据：2026-12-07 第一份 clap 日志 460 帧里 447 帧没手，
        第二份 dodge 日志 169 帧里 152 帧没手——都是在人还没就位时就开始计时。
        宁可在这里多等 12 秒，也不要白录一遍再分析出「检出 0%」。
        """
        t0 = time.perf_counter()
        while True:
            now = time.perf_counter()
            frame, hands = self.grab(now)
            n = len({h["side"] for h in hands})
            if n >= need:
                return
            if now - t0 > timeout:
                return
            if self.args.no_preview or frame is None:
                time.sleep(0.02)
                continue
            img = frame.copy()
            h, w = img.shape[:2]
            tl = TextLayer()
            tl.add((10, 10), f"请把手放进画面：已检出 {n}/{need} 只", 28, (60, 60, 255))
            tl.add((10, 52), trial["text"], 22, C_TEXT)
            tl.add((10, 86), f"手入画后自动开始（最多再等 {timeout - (now - t0):.0f}s）",
                   16, C_DIM)
            img = tl.render(img)
            self.cv2.imshow("手势采集", img)
            if (self.cv2.waitKey(1) & 0xFF) == 27:
                self._esc_until = 0.0
                return

    # ------------------------------------------------------------ ESC 二次确认
    def _remaining(self, trial: dict, trials: list[dict]) -> int:
        """还没开始采的动作数（含当前这个）。"""
        ids = [t["id"] for t in trials]
        try:
            return len(ids) - ids.index(trial["id"])
        except ValueError:
            return 0

    def _esc_note(self, trial: dict, trials: list[dict]) -> str:
        if time.perf_counter() < getattr(self, "_esc_until", 0.0):
            left = self._remaining(trial, trials)
            return f"还有 {left} 个动作没采（含负样本）——再按一次 ESC 才真结束"
        return ""

    def _esc_confirm(self, trial: dict, trials: list[dict]) -> bool:
        """第一次按 ESC 只弹警告；3 秒内再按一次才结束。"""
        now = time.perf_counter()
        if now < getattr(self, "_esc_until", 0.0):
            return True
        self._esc_until = now + 3.0
        left = self._remaining(trial, trials)
        print(f"[collect] ESC：还有 {left} 个动作没采。3 秒内再按一次 ESC 才结束。")
        return False

    # ------------------------------------------------------------ 主流程
    def run(self, set_name: str) -> int:
        trials = PLAN[set_name]
        args = self.args
        os.makedirs("logs", exist_ok=True)
        path = args.out or os.path.join(
            "logs", f"collect-{set_name}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
        self.out = open(path, "w", encoding="utf-8")
        self.write_meta(set_name)
        print(f"[collect] 组={set_name}  输出={path}")
        print("[collect] 摄像头与模型初始化中（约 6~10 秒）…")

        self.open()
        # 预热：让模型建图，并确认摄像头真的在出流
        t0 = time.perf_counter()
        warm = 0
        while time.perf_counter() - t0 < 1.5 or warm < 5:
            ts = time.perf_counter()
            frame, hands = self.grab(ts)
            if frame is not None:
                warm += 1
                if not args.no_preview:
                    self.cv2.imshow("手势采集", frame)
                    self.cv2.waitKey(1)
            if warm >= 5 and time.perf_counter() - t0 > 1.5:
                break
        print(f"[collect] 就绪，{self.w}x{self.h}  mirror={self.mirror} swap={self.swap}")

        recorded = 0
        seg = 0                      # 录制段序号：按 R 重做会新开一段，旧段留在文件里但分析时取最后一段
        aborted = False
        last_fps_t, fps_frames = time.perf_counter(), 0
        try:
            for ti, trial in enumerate(trials, 1):
                reps = 1 if args.smoke else trial["reps"]
                dur = 0.5 if args.smoke else trial["dur"]
                gap = 0.3 if args.smoke else trial["gap"]
                if args.only and trial["id"] not in args.only:
                    continue
                nxt = next((t for t in trials[ti:] if not args.only
                            or t["id"] in args.only), None)
                step_txt = f"动作 {ti}/{len(trials)}"
                next_txt = nxt["text"] if nxt else ""
                skip_trial = False
                rep = 1
                while rep <= reps:
                    if rep == 1 and not args.smoke:
                        self._wait_hands(trial, 2 if trial["id"] in NEED_BOTH else 1)
                    redo = False
                    for phase, length in (("prep", gap), ("rec", dur), ("rest", 0.6)):
                        if phase == "rec":
                            seg += 1
                        start = time.perf_counter()
                        while True:
                            now = time.perf_counter()
                            left = length - (now - start)
                            if left <= 0:
                                break
                            frame, hands = self.grab(now)
                            if frame is None:
                                time.sleep(0.01)
                                continue
                            if phase == "rec":
                                self.write_frame(now, trial, rep, seg, phase, hands)
                                recorded += 1
                            fps_frames += 1
                            if now - last_fps_t >= 0.5:
                                self.fps = fps_frames / (now - last_fps_t)
                                fps_frames, last_fps_t = 0, now
                            key = -1
                            note = ""
                            if not args.no_preview:
                                self.render(frame, hands, trial, rep, phase, left, length,
                                            note=self._esc_note(trial, trials),
                                            step=step_txt, next_text=next_txt)
                                key = self.cv2.waitKey(1) & 0xFF
                            elif phase == "rec":
                                time.sleep(0.02)     # 无头模式下别把摄像头读爆
                            if key == 27:                      # ESC：第一次只警告
                                if self._esc_confirm(trial, trials):
                                    aborted = True
                                    break
                                continue
                            if key in (ord("r"), ord("R")):    # 重做本次（新开一段）
                                redo = True
                                break
                            if key in (ord("s"), ord("S")):    # 跳过整个动作
                                skip_trial = True
                                break
                        if aborted or redo or skip_trial:
                            break
                    if aborted or skip_trial:
                        break
                    if redo:
                        continue                            # 同一 rep 再来一遍
                    rep += 1
                    self.out.flush()
                if aborted or skip_trial:
                    break
        except KeyboardInterrupt:
            print("\n[collect] 中断")
        finally:
            self.out.flush()
            self.out.close()
            self.close()
        print(f"[collect] 录制帧数={recorded}  已保存 {path}")
        if aborted:
            print("[collect] 提前结束（已采内容完整落盘）")
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="手势引导采集（记录原始 21 点）")
    ap.add_argument("--set", dest="set_name", default="fist", choices=sorted(PLAN),
                    help="采集哪一组手势")
    ap.add_argument("--list", action="store_true", help="列出所有组与动作")
    ap.add_argument("--only", nargs="*", help="只采这些动作 id")
    ap.add_argument("--out", help="输出文件路径（默认 logs/collect-<组>-<时间>.jsonl）")
    ap.add_argument("--no-preview", action="store_true", help="不弹预览窗")
    ap.add_argument("--smoke", action="store_true", help="链路自检：每个动作 1 次、0.5 秒")
    args = ap.parse_args()

    if args.list:
        for name, trials in PLAN.items():
            print(f"\n== {name} ==")
            for t in trials:
                print(f"  {t['kind']:5s} {t['id']:18s} x{t['reps']:<2d} {t['dur']:.1f}s  {t['text']}")
        return 0

    c = Collector(args)
    try:
        return c.run(args.set_name)
    except Exception as exc:
        print(f"[collect] 失败：{exc}")
        c.close()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
