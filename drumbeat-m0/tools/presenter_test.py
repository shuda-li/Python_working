"""Presenter 层自测：识别器 + 仲裁器（不开摄像头）。

`gesture_test.py` 验证的是**判据**（握拳/比耶/手面朝下的进入、退出、滞回）；
这里验证的是**仲裁**——多个动作同时成立时谁生效、谁被拒、为什么被拒。
这些规则是报告里「如何解决动作冲突」那一节的实现，必须钉死。

用法（在 drumbeat-m0 目录下）：
    python tools/presenter_test.py
验收标准：最后一行打印 `PRESENTER: PASS`。
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drumbeat.gesture.params import load_params          # noqa: E402
from drumbeat.model.hand_source import HandData, HandFrame  # noqa: E402
from drumbeat.presenter.actions import Action            # noqa: E402
from drumbeat.presenter.pipeline import ActionPipeline   # noqa: E402

FIST = [0.82, 0.84, 0.80, 0.90]
OPEN = [1.70, 1.85, 1.80, 1.65]
PEACE = [1.73, 1.87, 1.07, 0.97]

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


def hand(side: str, ratios, x: float = 0.5, y: float = 0.5,
         label: str = "", label_score: float = 0.0) -> HandData:
    """造一只手：比值直接给（跳过关键点），x/y 用归一化掌心坐标。"""
    h = HandData(side=side, ratios=list(ratios), has_3d=True,
                 label=label, label_score=label_score)
    h.x = x * 640
    h.y = y * 480
    return h


def frame(t: float, hands: dict) -> HandFrame:
    return HandFrame(t=t, hands=hands, frame_w=640, frame_h=480)


def run(seq, params=None, fps: float = 30.0):
    """seq: [(持续秒数, {side: spec})]，返回 (pipeline, 事件名列表, 末帧结果, 被拒清单)。

    spec 可以是：
      * ratios            —— 手型固定，掌心 x 固定在 0.5
      * (ratios, x)       —— 手型固定，掌心 x 固定
      * (ratios, x0, x1)  —— 这一段内掌心 x 从 x0 线性移到 x1（测速度用）
      * dict              —— 直接给 hand() 的关键字（测模型标签后端用）
    """
    pipe = ActionPipeline(params or load_params())
    events: list[str] = []
    rejected: list = []
    t = 0.0
    dt = 1.0 / fps
    out = None
    for dur, hands in seq:
        steps = max(1, int(round(dur / dt)))
        for i in range(steps):
            t += dt
            frac = (i + 1) / steps
            hs = {}
            for side, spec in hands.items():
                if isinstance(spec, dict):
                    hs[side] = hand(side, **spec)
                    continue
                if isinstance(spec, tuple) and len(spec) == 5:
                    ratios, x0, x1, y0, y1 = spec
                    x = x0 + (x1 - x0) * frac
                    hs[side] = hand(side, ratios, x, y0 + (y1 - y0) * frac)
                    continue
                if isinstance(spec, tuple) and len(spec) == 3:
                    ratios, x0, x1 = spec
                    x = x0 + (x1 - x0) * frac
                elif isinstance(spec, tuple):
                    ratios, x = spec
                else:
                    ratios, x = spec, 0.5
                hs[side] = hand(side, ratios, x)
            out = pipe.feed(frame(t, hs))
            events.extend(e.action.value for e in out.events)
            rejected.extend(out.rejected)
    return pipe, events, out, rejected


def main() -> int:
    p = load_params()
    p_swipe = dict(p)
    p_swipe["enable_dodge"] = True
    p_swipe["enable_jump"] = True
    # 跳跃的现役判据是「双手同时上举」（lift）；拍手保留实现但默认关闭，
    # 所以测拍手那几条要显式打开 enable_clap、同时关掉上举，否则两条判据会互相干扰。
    p_clap = dict(p)
    p_clap["enable_dodge"] = True
    p_clap["enable_jump"] = False
    p_clap["enable_clap"] = True
    p_lift = dict(p)
    p_lift["enable_dodge"] = True
    p_lift["enable_jump"] = True

    print("双拳屏蔽走位（组合优先）")
    _, ev, out, rej = run([(0.6, {"left": FIST, "right": FIST})])
    check("双拳 → 满堂彩", "finisher" in ev, f"事件={ev}")
    check("双拳时左右走位都被拒", not out.held[Action.LEFT] and not out.held[Action.RIGHT])
    check("被拒原因写明是双拳", any(a in ("left", "right") and "双拳" in r for a, r in rej),
          f"rejected={rej}")

    print("\n边走边打不互斥（规则表是显式的，不是高优先级一律压死）")
    _, ev, out, _ = run([(0.6, {"left": FIST, "right": PEACE})])
    check("左拳走位 + 右手比耶攻击同时成立",
          out.held[Action.LEFT] and out.held[Action.ATTACK] and "attack" in ev,
          f"held_left={out.held[Action.LEFT]} attack={out.held[Action.ATTACK]} 事件={ev}")

    print("\n动态优先：突进屏蔽「产生突进的那只手」的走位")
    # 右手握着拳（正在往右走），手突然从 x=0.30 甩到 0.75 → 右突进
    _, ev, out, rej = run([
        (0.3, {"right": (FIST, 0.30)}),
        (0.2, {"right": (FIST, 0.75)}),
    ], p_swipe)
    check("握拳状态下大幅横移同样触发突进", "dash_right" in ev, f"事件={ev}")
    check("突进期间该手走位被拒", not out.held[Action.RIGHT],
          f"held_right={out.held[Action.RIGHT]}")
    check("被拒原因写明动态优先",
          any(a == "right" and "动态优先" in r for a, r in rej), f"rejected={rej}")

    _, ev, out, rej = run([
        (0.3, {"right": (FIST, 0.30)}),
        (0.7, {"right": (FIST, 0.75)}),
    ], p_swipe)
    check("屏蔽只持续 300ms，之后恢复走位", out.held[Action.RIGHT],
          f"held_right={out.held[Action.RIGHT]}")

    print("\n另一只手不受影响（左手走位 + 右手甩出右突进）")
    _, ev, out, rej = run([
        (0.3, {"left": FIST, "right": (OPEN, 0.30)}),
        (0.2, {"left": FIST, "right": (OPEN, 0.75)}),
    ], p_swipe)
    check("右甩 → 右突进", "dash_right" in ev, f"事件={ev}")
    check("左手走位照常生效", out.held[Action.LEFT], f"held_left={out.held[Action.LEFT]}")
    check("左手走位没有被突进屏蔽",
          not any(a == "left" and "动态优先" in r for a, r in rej), f"rejected={rej}")

    print("\n突进冷却")
    # 每段 0.4s：识别器要先挂起候选、等 60ms 时间片再提交（见 swipe.py 的
    # swipe_commit_ms），提交后还有 250ms 不应期；段太短会连提交的机会都没有。
    # 这里把冷却放大到 2.5s，让「第二次右甩」稳定落在冷却区间内，
    # 断言本身考的是仲裁器的冷却规则，不是那 800ms 的具体数值。
    p_cd = dict(p_swipe)
    p_cd["dash_cooldown_ms"] = 2500.0
    _, ev, _, rej = run([
        (0.4, {"right": (OPEN, 0.30)}),
        (0.4, {"right": (OPEN, 0.75)}),
        (0.4, {"right": (OPEN, 0.30)}),
        (0.4, {"right": (OPEN, 0.75)}),
    ], p_cd)
    check("冷却内第二次右甩被拒", ev.count("dash_right") == 1, f"事件={ev}")
    check("被拒原因写明冷却", any("冷却" in r for _, r in rej), f"rejected={rej}")

    print("\n方向决定突进方向（不看手侧）")
    _, ev, _, _ = run([
        (0.3, {"right": (OPEN, 0.75)}),
        (0.2, {"right": (OPEN, 0.30)}),
    ], p_swipe)
    check("右手往左甩 → 左突进", "dash_left" in ev, f"事件={ev}")

    print("\n三道防误触")
    _, ev, _, _ = run([
        (0.3, {"right": (FIST, 0.30)}),
        (1.0, {"right": (FIST, 0.30, 0.75)}),
    ], p_swipe)
    check("慢慢移过去不触发突进（位移/速度都不够）", "dash_right" not in ev, f"事件={ev}")

    # 低帧率下位移够但速度不够：专门验速度门（30fps 时位移门几乎已经隐含速度门）
    p_slow = dict(p_swipe)
    p_slow["swipe_max_dt_ms"] = 2000.0
    _, ev, _, _ = run([
        (0.3, {"right": (OPEN, 0.30)}),
        (0.5, {"right": (OPEN, 0.30, 0.75)}),
    ], p_slow, fps=10.0)
    check("低帧率下速度不够不触发突进", "dash_right" not in ev, f"事件={ev}")

    _, ev, _, _ = run([
        (0.4, {"right": (OPEN, 0.45)}),
        (0.034, {"right": (OPEN, 0.55)}),
        (0.034, {"right": (OPEN, 0.35)}),
        (0.034, {"right": (OPEN, 0.55)}),
        (0.034, {"right": (OPEN, 0.35)}),
        (0.1, {"right": (OPEN, 0.45)}),
    ], p_swipe)
    check("小幅来回抖动不触发突进（位移不够）",
          not ({"dash_left", "dash_right"} & set(ev)), f"事件={ev}")

    print("\n直线度判据（直接验函数，避免时序构造的偶然性）")
    from drumbeat.presenter.recognizers.swipe import SwipeRecognizer  # noqa: E402
    clean = [(0.0, 0.30), (0.033, 0.40), (0.066, 0.50), (0.1, 0.62), (0.133, 0.75)]
    jitter = [(0.0, 0.45), (0.033, 0.45), (0.066, 0.45), (0.1, 0.30), (0.133, 0.75)]
    d_clean = SwipeRecognizer._directness(clean, 0.75 - 0.30)
    d_jitter = SwipeRecognizer._directness(jitter, 0.75 - 0.45)
    check("笔直甩出直线度≈1", d_clean > 0.99, f"directness={d_clean:.2f}")
    check("折返抖动直线度低于门限 0.6", d_jitter < 0.6, f"directness={d_jitter:.2f}")

    print("\n拍手优先于突进（双手对称内收不判突进）")
    # 第三段留 0.25s：突进候选要等 60ms 时间片才提交，段太短会「还没提交就结束」，
    # 那样被测的就不是「拍手优先」这条规则了。
    _, ev, _, rej = run([
        (0.4, {"left": (OPEN, 0.30), "right": (OPEN, 0.70)}),
        (0.25, {"left": (OPEN, 0.48), "right": (OPEN, 0.52)}),
    ], p_clap)
    check("合拢只出跳跃、不出突进",
          "jump" in ev and not ({"dash_left", "dash_right"} & set(ev)), f"事件={ev}")
    check("被拒原因写明拍手优先", any("拍手优先" in r for _, r in rej), f"rejected={rej}")

    print("\n双拳期间屏蔽拍手")
    # 双拳保持中（满堂彩按住），两只拳头快速合拢 → 拍手候选应当被仲裁器拒掉
    _, ev, _, rej = run([
        (0.5, {"left": (FIST, 0.30), "right": (FIST, 0.70)}),
        (0.1, {"left": (FIST, 0.48), "right": (FIST, 0.52)}),
    ], p_clap)
    check("双拳期间合拢不触发跳跃", "jump" not in ev, f"事件={ev}")
    check("被拒原因写明双拳屏蔽", any(a == "jump" and "双拳" in r for a, r in rej),
          f"rejected={rej}")

    print("\n拍手 → 跳跃（双手快速合拢）")
    _, ev, _, _ = run([
        (0.4, {"left": (OPEN, 0.30), "right": (OPEN, 0.70)}),
        (0.1, {"left": (OPEN, 0.48), "right": (OPEN, 0.52)}),
    ], p_clap)
    check("快速合拢触发跳跃", "jump" in ev, f"事件={ev}")

    # 慢动作必须是**连续多帧**的小步靠近：直接把两只手从 0.30/0.70 瞬移到
    # 0.42/0.58，单帧速度会非常快，那就是拍手而不是慢慢靠拢了。
    _, ev, _, _ = run([
        (0.4, {"left": (OPEN, 0.30), "right": (OPEN, 0.70)}),
        (0.6, {"left": (OPEN, 0.30, 0.42), "right": (OPEN, 0.70, 0.58)}),
    ], p_clap)
    check("慢慢靠拢不触发跳跃（必须是快速合拢）", "jump" not in ev, f"事件={ev}")

    print("\n连续拍手 → 连续跳跃（2026-12-07 用户需求）")
    # 一轮拍手 = 张开(0.40) → 合拢(0.04) → 再张开。每段 0.15s，约 0.27s 一次，
    # 比 jump_cooldown_ms(200ms) 长、比旧版「200ms 窗口内先后包住分开与合拢」短，
    # 正好卡在旧实现会丢第二下的节奏上。
    clap_cycle = [
        (0.15, {"left": (OPEN, 0.30), "right": (OPEN, 0.70)}),
        (0.12, {"left": (OPEN, 0.48), "right": (OPEN, 0.52)}),
    ]
    _, ev, _, _ = run(clap_cycle * 3, p_clap)
    check("连拍三下 → 三次跳跃", ev.count("jump") == 3, f"事件={ev}")
    check("连拍不产生突进", not ({"dash_left", "dash_right"} & set(ev)), f"事件={ev}")

    # 张开幅度比第一下小（0.34/0.66，距 0.32 > reopen 0.24）也要能续上
    _, ev, _, _ = run([
        (0.15, {"left": (OPEN, 0.30), "right": (OPEN, 0.70)}),
        (0.12, {"left": (OPEN, 0.48), "right": (OPEN, 0.52)}),
        (0.15, {"left": (OPEN, 0.34), "right": (OPEN, 0.66)}),
        (0.12, {"left": (OPEN, 0.48), "right": (OPEN, 0.52)}),
    ], p_clap)
    check("第二下张开幅度较小也能续上", ev.count("jump") == 2, f"事件={ev}")

    print("\n双手同时上举 → 跳跃（现役判据，握拳也认）")
    # 双手各自在 0.25s 内从 y=0.75 抬到 0.35（dy=-0.40、速度 1.6），两只手同时达标
    lift_up = [
        (0.3, {"left": (OPEN, 0.40, 0.40, 0.75, 0.75),
               "right": (OPEN, 0.60, 0.60, 0.75, 0.75)}),
        (0.25, {"left": (OPEN, 0.40, 0.40, 0.75, 0.35),
                "right": (OPEN, 0.60, 0.60, 0.75, 0.35)}),
    ]
    _, ev, _, _ = run(lift_up, p_lift)
    check("双手同时上举 → 跳跃", "jump" in ev, f"事件={ev}")
    check("上举不产生突进（竖直动作不判横甩）",
          not ({"dash_left", "dash_right"} & set(ev)), f"事件={ev}")

    # 单手（握拳）上挥：另一只手正在握着拳走位，不能要求它一起抬起来
    _, ev, _, _ = run([
        (0.4, {"left": (OPEN, 0.30, 0.30, 0.75, 0.75),
               "right": (FIST, 0.70, 0.70, 0.75, 0.75)}),
        (0.25, {"left": (OPEN, 0.30, 0.30, 0.75, 0.75),
                "right": (FIST, 0.70, 0.70, 0.75, 0.35)}),
    ], p_lift)
    check("单手握拳上挥也能跳（另一只手保持走位）", "jump" in ev, f"事件={ev}")

    # 慢抬一只手：速度不够，不该跳
    _, ev, _, _ = run([
        (0.4, {"left": (OPEN, 0.30, 0.30, 0.80, 0.80),
               "right": (FIST, 0.70, 0.70, 0.80, 0.80)}),
        (1.0, {"left": (OPEN, 0.30, 0.30, 0.80, 0.80),
               "right": (FIST, 0.70, 0.70, 0.80, 0.40)}),
    ], p_lift)
    check("单手慢慢抬起不触发（必须是「突然」上挥）", "jump" not in ev, f"事件={ev}")

    # 保持前进：上挥时手被画面上沿裁掉，走位不能跟着断
    _, ev, out, _ = run([
        (0.4, {"left": (OPEN, 0.30, 0.30, 0.75, 0.75),
               "right": (FIST, 0.70, 0.70, 0.75, 0.75)}),
        (0.25, {"left": (OPEN, 0.30, 0.30, 0.75, 0.75),
                "right": (FIST, 0.70, 0.70, 0.75, 0.35)}),
        (0.2, {"left": (OPEN, 0.30)}),      # 抬手途中右手被裁出画面
    ], p_lift)
    check("跳跃成立", "jump" in ev, f"事件={ev}")
    check("跳跃期间走位不停（保持前进）", out.held["right"], f"held={out.held}")

    # 保持窗口过后，走位重新由识别结果决定（不能变成一直往前滑）
    _, ev, out, _ = run([
        (0.4, {"left": (OPEN, 0.30, 0.30, 0.75, 0.75),
               "right": (FIST, 0.70, 0.70, 0.75, 0.75)}),
        (0.25, {"left": (OPEN, 0.30, 0.30, 0.75, 0.75),
                "right": (FIST, 0.70, 0.70, 0.75, 0.35)}),
        (0.8, {"left": (OPEN, 0.30)}),      # 手一直不在
    ], p_lift)
    check("保持窗口过后走位停止（不会一直往前滑）", not out.held["right"],
          f"held={out.held}")

    # 慢慢抬起（1.0s 抬 0.4）：速度与窗口内位移都不够
    _, ev, _, _ = run([
        (0.3, {"left": (OPEN, 0.40, 0.40, 0.80, 0.80),
               "right": (OPEN, 0.60, 0.60, 0.80, 0.80)}),
        (1.0, {"left": (OPEN, 0.40, 0.40, 0.80, 0.40),
               "right": (OPEN, 0.60, 0.60, 0.80, 0.40)}),
    ], p_lift)
    check("慢慢抬起不触发（必须是「突然」上举）", "jump" not in ev, f"事件={ev}")

    # 握拳上举：双拳本来会被判成满堂彩并屏蔽跳跃，上举要能压过这条规则
    _, ev, _, rej = run([
        (0.5, {"left": (FIST, 0.40, 0.40, 0.75, 0.75),
               "right": (FIST, 0.60, 0.60, 0.75, 0.75)}),
        (0.25, {"left": (FIST, 0.40, 0.40, 0.75, 0.35),
                "right": (FIST, 0.60, 0.60, 0.75, 0.35)}),
    ], p_lift)
    check("握拳上举也能跳（不被「双拳屏蔽跳跃」挡住）", "jump" in ev, f"事件={ev}")
    check("握拳上举时不当成满堂彩被拒", not any(a == "jump" and "双拳" in r for a, r in rej),
          f"rejected={rej}")

    print("\n上举跳跃不被突进压制（2026-12-07 用户要求：跳着也能甩）")
    # 上举抬起 → 紧接着 0.2s 内把手横甩出去：横甩的提交点落在跳跃后 250ms 内，
    # 旧实现（_clap_times 连上举一起记）会把这条突进判成「拍手优先」拒掉。
    # 段长取 0.2s 而不是 0.1s：横甩要挂起候选再等 60ms 时间片，段太短会「还没提交就结束」。
    _, ev, _, rej = run([
        (0.3, {"left": (OPEN, 0.30, 0.30, 0.75, 0.75),
               "right": (FIST, 0.40, 0.40, 0.75, 0.75)}),
        (0.25, {"left": (OPEN, 0.30, 0.30, 0.75, 0.35),
                "right": (FIST, 0.40, 0.40, 0.75, 0.35)}),
        (0.2, {"left": (OPEN, 0.30, 0.30, 0.35, 0.35),
               "right": (FIST, 0.40, 0.88, 0.35, 0.35)}),
    ], p_lift)
    check("上举跳跃成立", "jump" in ev, f"事件={ev}")
    check("上举之后横甩照样触发突进", "dash_right" in ev, f"事件={ev}")
    check("突进没有被「拍手优先」拒掉",
          not any(a in ("dash_left", "dash_right") and "拍手优先" in r for a, r in rej),
          f"rejected={rej}")

    # 同帧：一边上举一边往右甩（斜着抬），跳跃与突进都要成立
    _, ev, _, _ = run([
        (0.3, {"left": (OPEN, 0.30, 0.30, 0.75, 0.75),
               "right": (OPEN, 0.40, 0.40, 0.75, 0.75)}),
        (0.2, {"left": (OPEN, 0.30, 0.30, 0.75, 0.45),
                "right": (OPEN, 0.40, 0.80, 0.75, 0.35)}),
    ], p_lift)
    check("上举+横甩同帧 → 跳跃与突进都成立",
          "jump" in ev and "dash_right" in ev, f"事件={ev}")

    # 拍手那条压制必须留着：拍手时双手内收本来就是横甩的形状
    _, ev, _, rej = run([
        (0.4, {"left": (OPEN, 0.30), "right": (OPEN, 0.70)}),
        (0.1, {"left": (OPEN, 0.48), "right": (OPEN, 0.52)}),
        (0.2, {"left": (OPEN, 0.48), "right": (OPEN, 0.52, 0.92)}),
    ], p_clap)
    check("拍手跳跃成立", "jump" in ev, f"事件={ev}")
    check("拍手之后短时间内横甩仍被压制",
          any(a in ("dash_left", "dash_right") and "拍手优先" in r for a, r in rej),
          f"rejected={rej}")

    print("\n跳跃+突进：甩完继续往前走（不留断帧）")
    # 跳跃保持前进的窗口是 350ms、突进的走位屏蔽是 300ms。突进发生在跳跃之后时，
    # 保持窗口先过期、屏蔽还没结束，走位会漏一拍——这帧检查的就是那 100 多毫秒。
    pipe = ActionPipeline(p_lift)
    series: list = []
    t = 0.0
    for dur, spec in ((0.3, (FIST, 0.40, 0.40, 0.75, 0.75)),
                      (0.25, (FIST, 0.40, 0.40, 0.75, 0.35)),
                      (0.2, (FIST, 0.40, 0.88, 0.35, 0.35)),
                      (0.6, (FIST, 0.88, 0.88, 0.35, 0.35))):
        steps = max(1, int(round(dur * 30)))
        ratios, x0, x1, y0, y1 = spec
        for i in range(steps):
            t += 1.0 / 30
            frac = (i + 1) / steps
            o = pipe.feed(frame(t, {"right": hand(
                "right", ratios, x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac)}))
            series.append((t, o.held[Action.RIGHT], [e.action.value for e in o.events]))
    dash_t = next((tt for tt, _, ev in series if "dash_right" in ev), None)
    after = [h for tt, h, _ in series if dash_t is not None and tt > dash_t + 1.0 / 30]
    check("跳跃中甩出突进", dash_t is not None, f"事件={[e for _, _, e in series if e]}")
    check("甩完突进后走位没有断帧", dash_t is not None and bool(after) and all(after),
          f"后续 {sum(after)}/{len(after)} 帧走位为真")

    print("\n握拳长按 → 走位持续（不是只走一下）")
    held_series = []
    pipe = ActionPipeline(p_swipe)

    def _hold_run(dur: float, spec: tuple) -> None:
        t = 0.0
        steps = int(round(dur * 30))
        for i in range(steps):
            t += 1.0 / 30
            hs = {}
            for side, sp in spec.items():
                hs[side] = hand(side, *sp)
            held_series.append(pipe.feed(frame(t, hs)).held[Action.RIGHT])

    _hold_run(2.0, {"right": (FIST, 0.42)})   # 握拳但手静止：测「按住」而不是「甩」
    # 前 150ms 是进入判定（fist_enter_ms），之后应当每一帧都为真
    tail = held_series[10:]
    check("长按 2 秒内走位为真的帧数 = 总帧数 - 进入判定",
          all(tail), f"true {sum(tail)}/{len(tail)}  全序列_true={sum(held_series)}/{len(held_series)}")
    check("长按结束时仍在走位", held_series[-1] is True, f"末帧={held_series[-1]}")

    print("\n显式关闭时新识别器不产出任何候选")
    p_off = dict(p_swipe)
    p_off["enable_jump"] = False
    p_off["enable_dodge"] = False
    _, ev, out, _ = run([
        (0.4, {"left": (OPEN, 0.30), "right": (OPEN, 0.70)}),
        (0.1, {"left": (OPEN, 0.48), "right": (OPEN, 0.52)}),
    ], p_off)
    check("显式关闭 jump/dodge → 无跳跃无突进",
          not ({"jump", "dash_left", "dash_right"} & set(ev)), f"事件={ev}")

    print("\n模型标签后端（mp_gesture）：标签优先于几何比值")
    p_label = dict(p)
    p_label["static_backend"] = "label"
    _, ev, out, _ = run([
        (0.6, {"right": {"ratios": OPEN, "label": "Closed_Fist", "label_score": 0.92}}),
    ], p_label)
    check("标签 Closed_Fist → 右走位（比值是张开手也不管）",
          out.held[Action.RIGHT], f"held_right={out.held[Action.RIGHT]}")

    _, ev, out, _ = run([
        (0.6, {"right": {"ratios": FIST, "label": "Victory", "label_score": 0.88}}),
    ], p_label)
    check("标签 Victory → 攻击（比值是握拳也不管）",
          out.held[Action.ATTACK] and "attack" in ev, f"事件={ev}")

    _, ev, out, _ = run([
        (0.6, {"right": {"ratios": FIST, "label": "Closed_Fist", "label_score": 0.30}}),
    ], p_label)
    check("置信度低于门限不进入", not out.held[Action.RIGHT],
          f"held_right={out.held[Action.RIGHT]}")

    print("\nauto 模式：有标签用标签，没标签退回几何")
    _, ev, out, _ = run([
        (0.6, {"right": {"ratios": FIST, "label": "Victory", "label_score": 0.9}}),
    ])
    check("带标签时走标签", out.held[Action.ATTACK] and not out.held[Action.RIGHT],
          f"attack={out.held[Action.ATTACK]} right={out.held[Action.RIGHT]}")
    _, ev, out, _ = run([(0.6, {"right": FIST})])
    check("无标签时走几何（与重构前一致）", out.held[Action.RIGHT],
          f"held_right={out.held[Action.RIGHT]}")

    print("\n调试快照给 HUD 用")
    pipe, _, out, _ = run([(0.6, {"left": FIST, "right": FIST})])
    dbg = pipe.debug
    check("debug 里有手数/双拳/被拒清单",
          dbg.get("hands") == 2 and dbg.get("both_fist") is True and "rejected" in dbg,
          f"hands={dbg.get('hands')} both={dbg.get('both_fist')}")

    print(f"\n共 {_checks} 项，失败 {len(_fails)} 项")
    print("PRESENTER: PASS" if not _fails else "PRESENTER: FAIL")
    return 0 if not _fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
