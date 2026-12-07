"""动作仲裁器：把识别器的候选变成真正下发的动作。

**这是 Presenter 层的核心，也是报告里「如何解决动作冲突」的落地实现。**
8 个（或 6 个）动作放在一起必然互相干扰：想比耶结果手一滑被判成横甩、
想握拳走位结果瞬间触发双拳大招。解决办法是三件事，全部集中在这里：

1. **优先级仲裁**：动态 > 组合 > 静态（见 `actions.PRIORITY`）。同一帧多个候选并存时，
   高优先级动作可以按规则表屏蔽低优先级动作。
2. **冷却时间**：一次性动作（突进 / 跳跃）触发后进入冷却，冷却内的重复候选被拒。
   持续型动作（攻击 / 满堂彩）的「按住重复间隔」也统一在这里管理——
   识别器只说「还按着」，**多久出一次由仲裁器说了算**。
3. **可解释性**：每个被拒候选都带原因写进 `ActionFrame.rejected`，
   Debug HUD 直接显示「右突进被拒：冷却中 0.4s」。演示时这是最有说服力的一屏。

**屏蔽规则表**（显式列出，不写成一堆 if 嵌套）：

| 被屏蔽 | 条件 | 原因 |
| --- | --- | --- |
| 左/右走位 | 满堂彩（双拳）按住中 | 双拳的语义是大招，两只手同时往两边走没有意义 |
| 某只手的走位 | **那只手**触发了突进后 300ms 内 | 动态优先：突进期间这只手不走位 |
| 跳跃（拍手） | 满堂彩（双拳）按住中 | 双拳期间屏蔽拍手 |
| 左/右突进 | 跳跃（**拍手**）成立后 250ms 内（含同帧） | 拍手时两只手必然快速内收，不能顺带判成突进 |
| — | 跳跃（**上举**）不屏蔽突进 | 上举是竖直动作，与横甩正交；跳起来往左/右快甩照样该突进 |

注意三点：
* **攻击与走位不互斥**（可以边走边打），所以规则表是显式的，
  而不是「高优先级一律压死低优先级」。
* 突进屏蔽的是**产生突进的那只手**的走位（按手侧，不是按方向、也不是双向）。
  突进不看手型，所以「右手握着拳走位、手突然往右一甩」会同时产出右走位和右突进
  ——这是真实冲突，由这条规则裁掉；另一只手不受影响，
  「左手握拳往左走 + 右手甩出右突进」仍然允许。
* 拍手与突进是**互相压制**的一对：突进只要求一只手，跳跃要求两只手对称内收，
  后者证据更强，所以跳跃成立后短暂屏蔽突进（而不是反过来）。
  这条**只管拍手**：上举（现役跳跃判据）是竖直动作，与横甩正交，不参与压制
  （2026-12-07 用户要求：上挥跳跃时手快速左右移动也要能同时触发突进）。
"""
from __future__ import annotations

from .actions import EDGE, HOLD, PRIORITY, Action, ActionEvent, ActionFrame

WALK = (Action.LEFT, Action.RIGHT)


class ActionArbitrator:
    def __init__(self, params: dict) -> None:
        self.p = dict(params)
        self.reset()

    def reset(self) -> None:
        p = self.p
        # 持续型动作的按住重复间隔 / 冷却（ms）
        self.repeat_ms: dict = {
            Action.ATTACK: float(p.get("attack_autorepeat_ms", 200.0)),
            Action.FINISHER: float(p.get("finisher_repeat_ms", 400.0)),
        }
        self.cooldown_ms: dict = {
            Action.ATTACK: float(p.get("attack_cooldown_ms", 150.0)),
        }
        # 一次性动作的边沿冷却（ms）
        self.edge_cooldown_ms: dict = {
            Action.JUMP: float(p.get("jump_cooldown_ms", 300.0)),
            Action.DASH_LEFT: float(p.get("dash_cooldown_ms", 800.0)),
            Action.DASH_RIGHT: float(p.get("dash_cooldown_ms", 800.0)),
        }
        self.suppress_walk_on_both_fist = bool(p.get("suppress_walk_on_both_fist", True))
        self.dash_suppress_walk_s = max(
            0.0, float(p.get("dash_suppress_walk_ms", 300.0)) / 1000.0)
        self.block_clap_on_finisher = bool(p.get("block_clap_on_finisher", True))
        # 双手上举 = 跳跃，语义上"手已经离开满堂彩的位置"，所以上举期间临时取消满堂彩，
        # 否则握拳上举会被「双拳期间屏蔽跳跃」挡住（用户要求：握拳上举也要能跳）。
        self.lift_suppress_finisher_s = max(
            0.0, float(p.get("lift_suppress_finisher_ms", 500.0)) / 1000.0)
        self.block_dash_on_clap = bool(p.get("block_dash_on_clap", True))
        self.clap_suppress_dash_s = max(
            0.0, float(p.get("clap_suppress_dash_ms", 250.0)) / 1000.0)
        # 跳跃瞬间「保持前进」：抬手时这只手常常被画面上沿裁掉 / 手型被误判，
        # 走位会随之断掉，手感就是「一跳就停」。跳跃成立时把当时正在走的走位
        # 额外保持一小段时间，落地时接得上（2026-12-07 用户要求：保持前进的同时也能跳跃）。
        self.jump_keep_walk_s = max(
            0.0, float(p.get("jump_keep_walk_ms", 350.0)) / 1000.0)
        self._prev_held: dict = {}
        self._last_fire: dict = {}
        self._last_edge: dict = {}
        self._last_edge_by_side: dict = {}      # 手侧 -> 该手最近一次突进的时间
        self._last_dash_of_side: dict = {}      # 手侧 -> 该手最近一次突进的动作
        self._clap_times: list = []             # 最近几次跳跃成立的时间（压制突进用）
        self._last_lift: float | None = None     # 最近一次上举跳跃
        self._walk_keep_until: dict = {}         # 手侧 -> 走位保持到什么时候
        self._walk_last_on: dict = {}            # 手侧 -> 最近一次走位有效的时间
        self._last_rejected: list = []
        self._last_t: float = 0.0

    # ------------------------------------------------------------------ 规则
    def _block_reason(self, action: Action, held_now: set, t: float,
                      side: str = "", src: str = "") -> str:
        """这个动作此刻为什么不能生效；能生效返回空串。

        `side` 是候选动作来自哪只手——走位按手侧屏蔽，所以必须传。
        `src` 是识别器给的来源标记（`clap` / `both_lift`），只有跳跃会用到：
        上举和拍手都是跳跃，但上举允许在双拳期间生效。
        """
        if action in WALK:
            if self.suppress_walk_on_both_fist and Action.FINISHER in held_now:
                return "双拳=满堂彩，不再走位"
            if side:
                te = self._last_edge_by_side.get(side)
                if te is not None and 0.0 <= t - te <= self.dash_suppress_walk_s:
                    left_ms = (self.dash_suppress_walk_s - (t - te)) * 1000.0
                    dash = self._last_dash_of_side.get(side)
                    name = dash.value if dash is not None else "突进"
                    return f"动态优先：{name} 触发后屏蔽该手走位（剩 {left_ms:.0f}ms）"
        if action is Action.JUMP and self.block_clap_on_finisher \
                and not src.startswith("lift") and Action.FINISHER in held_now:
            return "双拳期间屏蔽拍手"
        if action in (Action.DASH_LEFT, Action.DASH_RIGHT) and self.block_dash_on_clap:
            # 拍手成立后的一小段时间内不判突进：拍手时两只手必然快速内收，
            # 同帧里跳跃优先级更高（见 actions.PRIORITY），先处理，突进随后被这条规则拒掉。
            # 上举跳跃不进 `_clap_times`，所以这条规则不会牵连上挥——见 arbitrate()。
            for tj in self._clap_times:
                if 0.0 <= t - tj <= self.clap_suppress_dash_s:
                    return "拍手优先：双手合拢不判突进"
        return ""

    def _edge_block_reason(self, action: Action, held_now: set, t: float,
                           side: str = "", src: str = "") -> str:
        reason = self._block_reason(action, held_now, t, side, src)
        if reason:
            return reason
        cd = self.edge_cooldown_ms.get(action, 0.0) / 1000.0
        last = self._last_fire.get(action)
        if cd > 0 and last is not None and 0.0 <= t - last < cd:
            return f"冷却中（剩 {(cd - (t - last)) * 1000.0:.0f}ms）"
        return ""

    # ------------------------------------------------------------------ 主入口
    def arbitrate(self, t: float, detections: list) -> ActionFrame:
        self._last_t = float(t)
        # 双手上举：手已经离开「满堂彩」的位置，此刻不再算满堂彩
        # （否则握拳上举会被「双拳期间屏蔽跳跃」挡掉）。取消只持续一小段时间，
        # 手放回身前继续双拳，满堂彩照常成立。
        if any(d.action is Action.JUMP and str(d.reason).startswith("lift")
               for d in detections):
            self._last_lift = float(t)
        if (self._last_lift is not None
                and 0.0 <= t - self._last_lift <= self.lift_suppress_finisher_s):
            detections = [d for d in detections if d.action is not Action.FINISHER]

        held_now = {d.action for d in detections if d.kind == HOLD}
        edges = sorted((d for d in detections if d.kind == EDGE),
                       key=lambda d: -PRIORITY.get(d.action, 0))
        holds = sorted((d for d in detections if d.kind == HOLD),
                       key=lambda d: -PRIORITY.get(d.action, 0))

        events: list = []
        rejected: list = []
        accepted_holds: dict = {}

        # 边沿先处理：动态动作要抢在静态动作前面生效（突进才能屏蔽该手走位）
        for d in edges:
            reason = self._edge_block_reason(d.action, held_now, t, d.side, d.reason)
            if reason:
                rejected.append((d.action.value, reason))
                continue
            events.append(ActionEvent(d.action, t, d.reason))
            self._last_fire[d.action] = t
            self._last_edge[d.action] = t
            if d.action is Action.JUMP:
                # **只有「拍手」才压制突进**：拍手时双手必然快速内收，那正是横甩的形状。
                # 上举（现役跳跃判据）是竖直动作，与横甩在坐标轴上正交，不该连坐——
                # 2026-12-07 用户要求：上挥跳跃时手快速向左/右移动也要能同时触发突进。
                if str(d.reason).startswith("clap"):
                    self._clap_times.append(t)
                    del self._clap_times[:-8]
                self._keep_walk_at(t)
            if d.action in (Action.DASH_LEFT, Action.DASH_RIGHT) and d.side:
                self._last_edge_by_side[d.side] = t
                self._last_dash_of_side[d.side] = d.action
                # 「跳跃保持前进」期间又甩出突进：把保持窗口顺延到突进屏蔽结束。
                # 否则 350ms 保持一过、突进那 300ms 走位屏蔽还在，角色会「走着走着停一下」
                # ——2026-12-07 用户要求：跳着也要能甩，甩完还得继续往前走。
                if d.side in self._walk_keep_until:
                    self._walk_keep_until[d.side] = max(
                        self._walk_keep_until[d.side], t + self.dash_suppress_walk_s)

        for d in holds:
            reason = self._block_reason(d.action, held_now, t, d.side)
            if reason:
                rejected.append((d.action.value, reason))
                continue
            accepted_holds[d.action] = d.reason

        # 持续型动作：上升沿必出一次，之后按 max(重复间隔, 冷却) 再出
        for action, reason in accepted_holds.items():
            rep = self.repeat_ms.get(action, 0.0) / 1000.0
            if rep <= 0:
                continue
            cd = self.cooldown_ms.get(action, 0.0) / 1000.0
            rising = not self._prev_held.get(action, False)
            last = self._last_fire.get(action, -99.0)
            if rising or t - last >= max(rep, cd):
                events.append(ActionEvent(action, t,
                                          reason if rising else reason + "_repeat"))
                self._last_fire[action] = t

        self._prev_held = dict.fromkeys(accepted_holds, True)
        self._last_rejected = list(rejected)
        held = self._held_after_keep(accepted_holds, t, rejected)
        self._last_rejected = list(rejected)
        return ActionFrame(
            t=t,
            events=events,
            held=held,
            rejected=rejected,
            detections=list(detections),
        )

    # ------------------------------------------------------------------ 走位保持
    def _keep_walk_at(self, t: float) -> None:
        """跳跃成立的那一刻，把当时正在走的走位多保持一小段时间。"""
        if self.jump_keep_walk_s <= 0:
            return
        for side in ("left", "right"):
            last = self._walk_last_on.get(side)
            # 只有「刚刚还在走」才算——早就松手的不该因为一次跳跃又滑一下
            if last is not None and 0.0 <= t - last <= 0.2:
                self._walk_keep_until[side] = t + self.jump_keep_walk_s

    def _held_after_keep(self, accepted_holds: dict, t: float,
                         rejected: list | None = None) -> dict:
        held = {a: (a in accepted_holds) for a in Action}
        for side, action in (("left", Action.LEFT), ("right", Action.RIGHT)):
            until = self._walk_keep_until.get(side)
            if until is not None and t > until:
                self._walk_keep_until.pop(side, None)
                until = None
            if action in accepted_holds:
                self._walk_last_on[side] = t
            elif until is not None:
                # 保持期间：抬手把这只手裁出画面 / 手型被判丢时，走位照样有效
                held[action] = True
                self._walk_last_on[side] = t
                if rejected is not None:
                    # 这条走位其实没被拒，是「跳跃期间保持前进」，别让 HUD 自相矛盾
                    for i, (name, _why) in enumerate(rejected):
                        if name == action.value:
                            rejected[i] = (name, f"跳跃保持前进（剩 {(until - t) * 1000:.0f}ms）")
        return held

    # ------------------------------------------------------------------ 调试
    def debug(self) -> dict:
        left: dict = {}
        for action, cd_ms in self.edge_cooldown_ms.items():
            last = self._last_fire.get(action)
            if last is None or cd_ms <= 0:
                continue
            remain = cd_ms - (self._last_t - last) * 1000.0
            if remain > 0:
                left[action.value] = round(remain, 1)
        return {"rejected": list(self._last_rejected), "cooldown_left_ms": left}
