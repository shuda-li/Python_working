"""手势服务：后端取样（`HandSource`）+ Presenter 流水线 + 注入 + jsonl 记录。

游戏主循环每帧调一次 `poll_into(frame, t_audio)`：

1. 从后端把积压的观测帧**逐帧**喂给 `ActionPipeline`（不是只取最新一帧——
   滞回判定、确认窗、滑动窗口都按帧时间算，丢帧会让阈值行为变样）；
2. 仲裁出的边沿事件转成 `Press`，时间戳换算回**音频时钟**：
   `t_audio - (now_perf - event_perf)`。这就是「按键帧锚点」的桥接点，
   判定层完全不知道自己收到的是键盘还是手势；
3. `held` 与键盘状态做并集后写回 `frame.held`，所以「边走边出槌」天然并发。

**后端可替换**：`hand_source` 决定用哪个 `HandSource` 实现
（`mp_geometric` / `mp_gesture`），运行时 `switch_source()`（F7）切换。
两个后端吐的都是 `HandFrame`，这一层与 Presenter 一行都不用改。

录制：每次启动一条 `logs/gesture-*.jsonl`，每帧记四指比值 / 标签 / 判定状态 / 触发的动作，
`tools/gesture_trace.py` 直接把它画成时序图，`tools/gesture_verify.py` 拿它做离线回放。
"""
from __future__ import annotations

import json
import os
import time

from ..model.sources import make_source, next_kind
from ..presenter.actions import Action
from ..presenter.pipeline import ActionPipeline
from .params import load_params

# Presenter 的动作 → 游戏输入层认识的动作名。
# 突进在 Presenter 里分左右（手势方向决定），游戏侧按方向突进处理。
ACTION_TO_INPUT = {
    Action.LEFT: "left",
    Action.RIGHT: "right",
    Action.UP: "up",
    Action.DOWN: "down",
    Action.JUMP: "jump",
    Action.ATTACK: "attack",
    Action.FINISHER: "finisher",
    Action.DASH_LEFT: "dash_left",
    Action.DASH_RIGHT: "dash_right",
}

# 后端断流多久算「真的没了」：超过这个时间就把按住状态清掉（摄像头拔掉/阻塞时防止角色一直走）。
HOLD_STALE_S = 0.5


class PoseService:
    def __init__(self, params: dict | None = None) -> None:
        self.p = dict(params or load_params())
        self.pipeline = ActionPipeline(self.p)
        self.source = None
        self.source_kind = str(self.p.get("hand_source", "mp_geometric"))
        self.enabled = False
        self.error = ""
        self.recent: list[str] = []
        self.log_path = ""
        self._held_out: dict = {}
        self._held_t = 0.0
        self._log = None
        self._log_buf: list[str] = []
        self._t0 = 0.0
        self._preview_t = 0.0
        self.injected = 0

    # ------------------------------------------------------------------ 生命周期
    def start(self) -> bool:
        if self.enabled:
            return True
        self.error = ""
        self.pipeline.reset()
        try:
            src = make_source(self.source_kind, self.p)
        except Exception as exc:
            self.error = str(exc)
            return False
        # 只等「摄像头打不开」这类会立刻失败的情况；模型加载要好几秒，
        # 不能把主循环卡在那儿，让它在线程里慢慢起，样本到了自然就通了。
        if not src.start():
            self.error = src.error or "手势后端启动失败"
            return False
        self.source = src
        self.enabled = True
        self._t0 = time.perf_counter()
        if self.p.get("log_jsonl", True):
            self._open_log()
        return True

    def stop(self) -> None:
        if self.source is not None:
            self.source.stop()
            self.source = None
        self.enabled = False
        try:
            import cv2

            cv2.destroyWindow("Drumbeat Pose Preview")
        except Exception:
            pass
        if self._log is not None:
            try:
                self._flush_log()
                self._log.close()
            except Exception:
                pass
            self._log = None

    def toggle(self) -> bool:
        if self.enabled:
            self.stop()
            return False
        return self.start()

    def switch_source(self, kind: str | None = None) -> bool:
        """运行时换后端：停掉当前后端，起新后端。失败时退回原后端。"""
        target = kind or next_kind(self.source_kind)
        was_enabled = self.enabled
        if was_enabled:
            self.stop()
        self.source_kind = target
        self.p["hand_source"] = target
        if not was_enabled:
            return True
        if self.start():
            return True
        self.source_kind = next_kind(target)
        self.p["hand_source"] = self.source_kind
        return self.start()

    # ------------------------------------------------------------------ 预览窗
    def preview_tick(self) -> None:
        """在主线程里刷新标定预览窗（cv2 的 GUI 调用不能跨线程）。

        节流到 ~25fps：游戏主循环跑到 240fps，按帧 imshow 是白烧时间。
        """
        if not self.enabled or self.source is None or not self.p.get("preview", True):
            return
        now = time.perf_counter()
        if now - self._preview_t < 1.0 / 25.0:
            return
        frame = getattr(self.source, "preview_frame", None)
        data = getattr(self.source, "preview_frame_data", None)
        if frame is None or data is None:
            return
        self._preview_t = now
        try:
            import cv2

            from . import preview as preview_mod

            img = preview_mod.draw(frame, data, self.snapshot(), self.p,
                                   float(getattr(self.source, "fps", 0.0)),
                                   float(getattr(self.source, "latency_ms", 0.0)))
            cv2.imshow("Drumbeat Pose Preview", img)
            cv2.waitKey(1)
        except Exception as exc:
            self.p["preview"] = False          # 没有 GUI 后端就别再试了
            print(f"[warn] 手势预览窗不可用（不影响操作）：{exc}")

    # ------------------------------------------------------------------ 快照
    def snapshot(self) -> dict:
        dbg = self.pipeline.debug
        return {
            "debug": dbg,
            "held": dict(self._held_out),
            "recent": list(self.recent[-6:]),
            "fps": float(getattr(self.source, "fps", 0.0) or 0.0),
            "latency_ms": float(getattr(self.source, "latency_ms", 0.0) or 0.0),
            "source": self.source_kind,
        }

    def recenter(self) -> None:
        self.pipeline.reset()

    # ------------------------------------------------------------------ 每帧注入
    def poll_into(self, frame, t_audio: float, kbd_held: dict | None = None) -> list[str]:
        if not self.enabled or self.source is None:
            return []
        # 线程迟到失败（模型缺失、摄像头被别的程序抢走）时在这里收尾
        if getattr(self.source, "error", ""):
            self.error = self.source.error
            self.stop()
            return []
        now = time.perf_counter()
        fired: list[str] = []
        held_out: dict = {}
        frames = self.source.drain() if hasattr(self.source, "drain") else []
        if not frames:
            latest = self.source.poll()
            frames = [latest] if latest is not None else []
        for data in frames:
            out = self.pipeline.feed(data)
            # 按住状态**按帧覆盖**，不是累加：一帧里累积 True 会让「松手」永远清不掉。
            held_out = {}
            for ev in out.events:
                name = ACTION_TO_INPUT.get(ev.action)
                if name is None:
                    continue
                # 摄像头到按键的延迟记在事件上：判定按「玩家真正握拳/举手那一刻」算，
                # 而不是按我们看到的那一帧算，否则手势模式的判定会整体晚 100ms。
                latency = max(0.0, min(0.35, now - ev.t))
                t_ev = t_audio - latency
                frame.presses.append(_press(name, t_ev))
                fired.append(name)
                self.injected += 1
            for action, on in out.held.items():
                name = ACTION_TO_INPUT.get(action)
                if name and on:
                    held_out[name] = True
            self._log_frame(data, out)
        if len(self.recent) > 16:
            self.recent = self.recent[-16:]

        # **按住状态必须跨摄像头帧保持**。主循环 ~240fps，摄像头只有 15~32fps：
        # 绝大多数 tick 这一轮没有新帧，若此时把 held 清空，走位就变成「一帧走一下」，
        # 速度只有持续按住的 1/8 左右（实测手感就是「不跟手」）。
        # 所以无新帧时沿用上一帧的按住状态；只有在断流超过 HOLD_STALE_S 才主动清掉，
        # 免得后端卡死后角色一直往前走。
        if frames:
            self._held_out = dict(held_out)
            self._held_t = now
        elif self._held_out and now - self._held_t > HOLD_STALE_S:
            self._held_out = {}
            held_out = {}
        else:
            held_out = dict(self._held_out)

        merged = dict(kbd_held or {})
        merged.update(held_out)
        frame.held = merged
        return fired

    # ------------------------------------------------------------------ 录制
    def _open_log(self) -> None:
        try:
            from ..config import app_dir

            folder = os.path.join(app_dir(), "logs")
            os.makedirs(folder, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            self.log_path = os.path.join(folder, f"gesture-{stamp}.jsonl")
            self._log = open(self.log_path, "w", encoding="utf-8")
            keys = ("hand_source", "static_backend", "label_min_score", "label_exit_score",
                    "fist_ratio_threshold", "fist_min_fingers", "fist_exit_ratio_threshold",
                    "fist_enter_ms", "fist_exit_ms", "finisher_repeat_ms",
                    "peace_extend_threshold", "peace_curl_threshold",
                    "peace_exit_extend_threshold", "peace_exit_curl_threshold",
                    "peace_enter_ms", "peace_exit_ms", "attack_autorepeat_ms",
                    "swipe_min_dx", "swipe_speed_threshold", "swipe_min_directness",
                    "clap_close_threshold", "clap_open_threshold",
                    "enable_attack", "enable_jump", "enable_dodge", "enable_crouch")
            self._log.write(json.dumps({
                "type": "meta", "v": 3,
                "params": {k: self.p[k] for k in keys if k in self.p},
            }, ensure_ascii=False) + "\n")
        except Exception as exc:
            self._log = None
            self.log_path = ""
            print(f"[warn] 手势轨迹记录不可用：{exc}")

    def _log_frame(self, data, out) -> None:
        """每帧记手型原始量 + 判定状态。

        记**原始比值**而不只是判定结果：阈值以后还会调，存了原始量就能离线回放重算
        （`tools/gesture_verify.py`），不用为了试一个新阈值再采一次。
        """
        if self._log is None:
            return
        dbg = self.pipeline.debug

        def hand(side: str):
            hp = data.hands.get(side)
            if hp is None:
                return None
            return ([round(v, 3) for v in hp.ratios] + [int(hp.has_3d)]
                    + [hp.label, round(hp.label_score, 3)])

        row = {
            "t": round(data.t - self._t0, 3),
            "n": dbg.get("hands", 0),
            "l": hand("left"),
            "r": hand("right"),
            "f": [int(bool(dbg.get("fist", {}).get("left"))),
                  int(bool(dbg.get("fist", {}).get("right")))],
            "b": int(bool(dbg.get("both_fist"))),
            "p": [int(bool(dbg.get("peace", {}).get("left"))),
                  int(bool(dbg.get("peace", {}).get("right")))],
            "a": int(bool(dbg.get("attack"))),
            "src": self.source_kind,
        }
        if out.events:
            row["ev"] = [{"a": e.action.value, "r": e.reason,
                          "t": round(e.t - self._t0, 3)} for e in out.events]
        if out.rejected:
            row["rej"] = [[a, r] for a, r in out.rejected]
        self._log_buf.append(json.dumps(row, ensure_ascii=False))
        if len(self._log_buf) >= 30:
            self._flush_log()

    def _flush_log(self) -> None:
        if self._log is None or not self._log_buf:
            return
        self._log.write("\n".join(self._log_buf) + "\n")
        self._log_buf.clear()
        try:
            self._log.flush()
        except Exception:
            pass


def _press(action: str, t: float):
    from ..inputs import Press

    return Press(action, t)
