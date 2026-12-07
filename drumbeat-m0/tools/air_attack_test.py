"""空中出招 / 对空专项回归（2026-12-07 用户要求）。

要求原文：「跳起来的状态，玩家也要可以触发攻击，这样才可以对空。」

断言：
1. 站立按攻击 → 地面招式，打得到地面目标，**够不着**悬浮目标（所以「对空」必须靠跳）；
2. 跳跃中按攻击 → 空中招式凌空挥槌，**打得到**悬浮目标（对空成立）；
3. 空中判定盒跟着角色走：下落途中的中等高度目标也能吃到（比站立多往下 0.4）；
4. 敌人抬手时按键：地面会被「过早按键」吃键并进入破绽，**空中不被吃**（真出招）；
5. 空中连按第二下 → 衔接凌空二段（atk_a1 → atk_a2）。

用法（在 drumbeat-m0 目录下）：
    python tools/air_attack_test.py
"""
from __future__ import annotations

import os
import sys
import tempfile

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("DRUMBEAT_NULL_AUDIO", "1")
os.environ.setdefault("DRUMBEAT_SAVE_DIR", os.path.join(tempfile.gettempdir(), "drumbeat_air_save"))

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drumbeat.app import Game                # noqa: E402
from drumbeat.audio import NullAudioEngine    # noqa: E402
from drumbeat.inputs import Press             # noqa: E402

FIXED = 1.0 / 120.0
HP0 = 400.0

ERR: list[str] = []


def _boot() -> tuple[Game, dict, object]:
    g = Game()
    g.restart(full=True)
    g.show_help = False
    g.audio.stop()
    g.audio = NullAudioEngine()
    g.audio.start()
    clock = {"t": 0.0}
    g.audio.audio_time = lambda: clock["t"]
    g.music.audio = g.audio
    p = g.player
    # 只留一个靶子，且不让它自己抬手（排除「对击」抢走按键）
    for e in list(g.level.enemies)[1:]:
        e.dead = True
    dummy = g.level.enemies[0]
    dummy.update = lambda *a, **k: {}
    return g, clock, (p, dummy)


def run(g, clock, p, dummy, *, jump: bool, press_air: bool = False,
        target_y: float = 0.0, enemy_startup: bool = False,
        presses: int = 1, secs: float = 0.9) -> dict:
    """跑一段脚本输入，返回这一次挥槌的结果。"""
    dummy.x = p.x + 1.3
    dummy.y = target_y
    dummy.hp = HP0
    dummy.dead = False
    dummy.state = "startup" if enemy_startup else "patrol"
    dummy.t = 0.0
    dummy.startup_s = 0.2                       # 落在「过早按键」判定带内（>对击窗口）
    p.respawn(p.x)

    ids: list[str] = []
    hits = 0
    peak_y = 0.0
    lock_at_press = 0.0
    press_frames = [20] if presses == 1 else [20, 56]
    for i in range(int(secs / FIXED)):
        clock["t"] += FIXED
        t = clock["t"]
        g.inputs.set_frame_time(t)
        f = g.inputs.frame
        f.presses = []
        f.releases = []
        f.held = {}
        if i == 2 and jump:
            f.presses.append(Press("jump", t))
            f.held["jump"] = True
        if i in press_frames:
            f.presses.append(Press("attack", t))
        g._handle_input(f, t)
        if i == press_frames[0]:
            lock_at_press = g.combat.lock_t
        if g.state == "playing":
            g._step(FIXED, t)
        peak_y = max(peak_y, p.y)
        aid = g.combat.attack_id
        if aid and (not ids or ids[-1] != aid):
            ids.append(aid)
        if hits == 0 and dummy.hp < HP0:
            hits = 1
    return {"ids": ids, "dmg": HP0 - dummy.hp, "peak_y": peak_y,
            "lock": lock_at_press}


def expect(name: str, cond: bool, detail: str) -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}：{detail}")
    if not cond:
        ERR.append(name)


def main() -> int:
    g, clock, (p, dummy) = _boot()
    print("=== 空中出招 / 对空 ===")

    r = run(g, clock, p, dummy, jump=False, target_y=0.0)
    expect("站立打地面靶", r["dmg"] > 0 and r["ids"] == ["atk_g1"],
           f"招={r['ids']} 伤害={r['dmg']:.1f}")

    r = run(g, clock, p, dummy, jump=False, target_y=2.6)
    expect("站立够不着悬浮靶", r["dmg"] == 0 and r["ids"] == ["atk_g1"],
           f"招={r['ids']} 伤害={r['dmg']:.1f}")

    r = run(g, clock, p, dummy, jump=True, target_y=2.6)
    expect("跳跃中对空（悬浮靶 y=2.6）", r["dmg"] > 0 and "atk_a1" in r["ids"],
           f"招={r['ids']} 伤害={r['dmg']:.1f} 峰值y={r['peak_y']:.2f}")

    r = run(g, clock, p, dummy, jump=True, target_y=2.0)
    expect("跳跃中打半高靶（y=2.0）", r["dmg"] > 0,
           f"招={r['ids']} 伤害={r['dmg']:.1f}")

    r = run(g, clock, p, dummy, jump=True, target_y=1.2)
    expect("空中判定盒往下补 0.4（y=1.2）", r["dmg"] > 0,
           f"招={r['ids']} 伤害={r['dmg']:.1f}")

    r = run(g, clock, p, dummy, jump=True, target_y=0.0)
    expect("空中打不到脚底下的目标", r["dmg"] == 0,
           f"招={r['ids']} 伤害={r['dmg']:.1f}")

    r = run(g, clock, p, dummy, jump=False, target_y=0.0, enemy_startup=True)
    expect("地面：敌人抬手时按键被吃（进入破绽）",
           r["ids"] == [] and r["lock"] > 0.0,
           f"招={r['ids']} 破绽={r['lock']:.2f}s")

    r = run(g, clock, p, dummy, jump=True, target_y=0.0, enemy_startup=True)
    expect("空中：敌人抬手时照样出招（不被吃键）",
           "atk_a1" in r["ids"],
           f"招={r['ids']} 破绽={r['lock']:.2f}s")

    # 连段不挂靶子：命中会带来 hitstop，把招式时间轴拖慢，时机就对不上了
    r = run(g, clock, p, dummy, jump=True, target_y=0.0, presses=2, secs=1.2)
    expect("空中连段 a1→a2", r["ids"][:2] == ["atk_a1", "atk_a2"],
           f"招={r['ids']}")

    print("=== 结果 ===", "PASS" if not ERR else f"FAIL {len(ERR)} 项：{ERR}")
    return 0 if not ERR else 1


if __name__ == "__main__":
    sys.exit(main())
