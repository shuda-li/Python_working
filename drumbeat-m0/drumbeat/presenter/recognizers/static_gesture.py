"""静态手型识别器：握拳 / 比耶 / 双拳。

**这是唯一有实测数据支撑的识别器**（2026-12-06 三组采集，见 `docs/agent/GESTURE_INPUT.md`）：

| 手型 | 动作 | 判据 | 实测 |
| --- | --- | --- | --- |
| 右拳 / 左拳保持 | 右走 / 左走 | 四指 3D 比值全部 < 1.15（进入）/ < 1.45（保持） | 握拳 0.79~0.95，半握 1.23~1.37 |
| 单手比耶 | 攻击（按住连击） | 食指+中指 ≥ 1.6，环指+小指 < 1.3 | 帧命中 97.7%，段级 33/33 |
| 双拳 | 满堂彩（按住重复） | 两只手同时处于握拳状态 | 段级全命中 |

**滞回为什么必要**：握着拳移动时手会不自觉松一点，没有滞回就会「停—走—停」。
代价是半握（≈1.3）永远进不去，所以 Debug HUD 给了松紧条。

**这里只产出候选**：走位与满堂彩互斥、攻击连击间隔、双拳期间屏蔽拍手，
全部在 `ActionArbitrator` 里，识别器不做任何仲裁。

**手型来源可切换**（`static_backend`）：
* `auto`（默认）：后端给了标签就用标签，否则用几何比值——换后端不用改这里；
* `label`：只用模型标签（`mp_gesture` 后端）；
* `geometry`：只用 3D 比值（`mp_geometric` 后端）。
标签是离散量，滞回改用置信度：进入要 ≥`label_min_score`，保持只要 ≥`label_exit_score`。
"""
from __future__ import annotations

from ...gesture import shapes
from ..actions import HOLD, Action, Detection
from .base import ShapeState, step_shape

SIDES = ("left", "right")


class StaticGestureRecognizer:
    name = "static"

    def __init__(self, params: dict) -> None:
        self.p = dict(params)
        self._fist = {s: ShapeState() for s in SIDES}
        self._peace = {s: ShapeState() for s in SIDES}
        self._dbg: dict = {}

    def reset(self) -> None:
        for s in SIDES:
            self._fist[s].reset()
            self._peace[s].reset()
        self._dbg = {}

    # ------------------------------------------------------------------ 主入口
    def update(self, frame) -> list:
        p = self.p
        t = float(frame.t)
        present = frame.hands

        th_in = float(p.get("fist_ratio_threshold", 1.15))
        th_out = float(p.get("fist_exit_ratio_threshold", 1.45))
        min_fingers = int(p.get("fist_min_fingers", 4))
        enter_s = max(0.0, float(p.get("fist_enter_ms", 150.0)) / 1000.0)
        exit_s = max(0.0, float(p.get("fist_exit_ms", 80.0)) / 1000.0)
        lost_s = max(0.0, float(p.get("fist_lost_ms", 200.0)) / 1000.0)

        pe_ext = float(p.get("peace_extend_threshold", 1.6))
        pe_cur = float(p.get("peace_curl_threshold", 1.3))
        pe_ext_out = float(p.get("peace_exit_extend_threshold", 1.4))
        pe_cur_out = float(p.get("peace_exit_curl_threshold", 1.5))
        pe_enter_s = max(0.0, float(p.get("peace_enter_ms", 100.0)) / 1000.0)
        pe_exit_s = max(0.0, float(p.get("peace_exit_ms", 80.0)) / 1000.0)
        pe_lost_s = max(0.0, float(p.get("peace_lost_ms", 200.0)) / 1000.0)
        attack_on = bool(p.get("enable_attack", False))
        mode = str(p.get("static_backend", "auto"))       # auto / label / geometry
        lab_in = float(p.get("label_min_score", 0.6))
        lab_out = float(p.get("label_exit_score", 0.4))

        raw: dict = {}
        loose: dict = {}
        tight: dict = {}
        p_raw: dict = {}
        p_loose: dict = {}
        label_used: dict = {}
        labels: dict = {}
        for side in SIDES:
            hand = present.get(side)
            if hand is None:
                continue
            label = str(getattr(hand, "label", "") or "")
            lscore = float(getattr(hand, "label_score", 0.0) or 0.0)
            labels[side] = f"{label}:{lscore:.2f}" if label else ""
            has_label = bool(label) and label != "None"
            if mode == "label":
                use_label = True
            elif mode == "geometry":
                use_label = False
            else:
                use_label = has_label
            label_used[side] = use_label

            if use_label:
                # 模型后端：直接用标签，置信度当滞回量（进入严、保持宽）
                raw[side] = label == "Closed_Fist" and lscore >= lab_in
                loose[side] = label == "Closed_Fist" and lscore >= lab_out
                p_raw[side] = label == "Victory" and lscore >= lab_in
                p_loose[side] = label == "Victory" and lscore >= lab_out
                ratios = hand.ratios
                tight[side] = shapes.tightness(ratios) if ratios else (
                    1.0 if raw[side] else 0.0)
                continue

            ratios = hand.ratios
            if ratios:
                raw[side] = shapes.is_fist(ratios, th_in, min_fingers)
                loose[side] = shapes.is_fist(ratios, th_out, min_fingers)
                tight[side] = shapes.tightness(ratios)
                p_raw[side] = shapes.is_peace(ratios, pe_ext, pe_cur)
                p_loose[side] = shapes.is_peace(ratios, pe_ext_out, pe_cur_out)
            else:
                # 没有比值（world 缺失且没算 2D）：沿用后端给的单帧标志
                raw[side] = bool(hand.raw_fist)
                loose[side] = bool(hand.raw_fist)
                tight[side] = 1.0 if hand.raw_fist else 0.0
                p_raw[side] = False
                p_loose[side] = False

        for side in SIDES:
            step_shape(self._fist[side], side in present, raw.get(side, False),
                       loose.get(side, False), t, enter_s, exit_s, lost_s)
            step_shape(self._peace[side], side in present, p_raw.get(side, False),
                       p_loose.get(side, False), t, pe_enter_s, pe_exit_s, pe_lost_s)

        fists = [s for s in SIDES if self._fist[s].on]
        peaces = [s for s in SIDES if self._peace[s].on]
        both = len(fists) == 2

        dets: list = []
        for side in fists:
            dets.append(Detection(Action.LEFT if side == "left" else Action.RIGHT,
                                  HOLD, t, f"fist_{side}", side))
        if both:
            dets.append(Detection(Action.FINISHER, HOLD, t, "double_fist", ""))
        if peaces and attack_on:
            dets.append(Detection(Action.ATTACK, HOLD, t, "peace_" + "+".join(peaces),
                                  peaces[0]))

        self._dbg = {
            "fists": len(fists),
            "fist": {s: self._fist[s].on for s in SIDES},
            "raw_fist": {s: bool(raw.get(s, False)) for s in SIDES},
            "pending": {s: (self._fist[s].raw_since is not None and not self._fist[s].on)
                        for s in SIDES},
            "tightness": {s: float(tight.get(s, 0.0)) for s in SIDES},
            "both_fist": both,
            "peace": {s: self._peace[s].on for s in SIDES},
            "raw_peace": {s: bool(p_raw.get(s, False)) for s in SIDES},
            "attack": bool(peaces) and attack_on,
            "label_used": dict(label_used),
            "labels": dict(labels),
        }
        return dets

    def debug(self) -> dict:
        return dict(self._dbg)
