"""动作流水线：`HandFrame` → 识别器 → 仲裁器 → `ActionFrame`。

这一层是 Presenter 的入口，也是「换后端不用改逻辑」的落点：
上游只要给 `HandFrame`（关键点 + 可选标签），下游拿到的就是 `ActionFrame`。

    后端 HandSource ──HandFrame──▶ ActionPipeline ──ActionFrame──▶ GamePresenter / HUD

`debug` 汇总了识别器内部状态与仲裁被拒原因，Debug HUD 与离线验证工具共用这一份。
"""
from __future__ import annotations

from . import features
from .actions import Action, ActionFrame
from .arbitrator import ActionArbitrator
from .recognizers import default_recognizers


class ActionPipeline:
    def __init__(self, params: dict, recognizers: list | None = None) -> None:
        self.p = dict(params)
        self.recognizers = (list(recognizers) if recognizers is not None
                            else default_recognizers(self.p))
        self.arbitrator = ActionArbitrator(self.p)
        self._dbg: dict = {}

    def reset(self) -> None:
        for r in self.recognizers:
            r.reset()
        self.arbitrator.reset()
        self._dbg = {}

    def feed(self, frame) -> ActionFrame:
        features.ensure_frame(frame, self.p)
        dets: list = []
        for r in self.recognizers:
            dets.extend(r.update(frame))
        out = self.arbitrator.arbitrate(float(frame.t), dets)

        dbg: dict = {"hands": len(frame.hands)}
        for r in self.recognizers:
            dbg.update(r.debug())
        dbg.update(self.arbitrator.debug())
        dbg["held_left"] = bool(out.held.get(Action.LEFT, False))
        dbg["held_right"] = bool(out.held.get(Action.RIGHT, False))
        dbg["rejected"] = list(out.rejected)
        self._dbg = dbg
        return out

    @property
    def debug(self) -> dict:
        return dict(self._dbg)
