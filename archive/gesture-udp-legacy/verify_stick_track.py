"""真实鼓棒追踪验证：线段检测 + EMA 位移判定（无需摄像头）。

覆盖：
  [1] 检测——单棒/双棒身份、棒尖取下端、桌沿等水平线不误检
  [2] 位移判定——静止不触发、慢漂移不触发、快速下挥触发、
      鼓面外（inside=False）不触发、回弹重置、基线自适应后可再触发
  [3] 端到端——Tap 注入模式判决层产出 left/right/jump 动作
  [4] 集成——GestureController stick-track 主路径（合成帧，无 MediaPipe）
"""
from __future__ import annotations

import numpy as np
import cv2

import gesture_drum as gd
import stick_track as stt

PASS = FAIL = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    tag = "PASS" if ok else "FAIL"
    PASS += ok
    FAIL += (not ok)
    print(f"[{tag}] {name}" + (f"  {detail}" if detail else ""))


def draw_stick(img, x_top, y_top, x_bot, y_bot, thick=7):
    cv2.line(img, (x_top, y_top), (x_bot, y_bot), (205, 200, 195), thick)
    cv2.circle(img, (x_top, y_top), thick + 3, (205, 200, 195), -1)  # 握持端圆头


def blank() -> np.ndarray:
    img = np.zeros((480, 640, 3), np.uint8)
    img[:] = 38
    return img


cfg = stt.StickTrackConfig()
print(f"配置: 阈值={cfg.disp_threshold_px}px tau={cfg.baseline_tau_s}s "
      f"rearm={cfg.rearm_px}px 角度>={cfg.min_angle_deg}° 最短={cfg.min_len_ratio}\n")

# ---- 1. 线段检测 ----
print("[1] 线段检测")
img = blank()
draw_stick(img, 260, 180, 300, 430)                    # 一根斜棒（左半）
cv2.line(img, (0, 445), (640, 447), (120, 110, 90), 4)  # 桌沿水平线
sticks = stt.detect_sticks(img, cfg)
check("单棒检出", len(sticks) == 1, f"n={len(sticks)}")
if sticks:
    s = sticks[0]
    check("身份为 single（仅一根）", s.hand == "single", s.hand)
    check("棒尖取下端", s.tip[1] > s.base[1], f"tip={s.tip} base={s.base}")
    check("棒尖 x 在左半", s.tip[0] < 320, f"tip_x={s.tip[0]}")

img = blank()
draw_stick(img, 150, 170, 120, 420)   # 左棒
draw_stick(img, 470, 160, 520, 430)   # 右棒
sticks = stt.detect_sticks(img, cfg)
check("双棒检出", len(sticks) == 2, f"n={len(sticks)}")
if len(sticks) == 2:
    check("左棒身份 left", sticks[0].hand == "left", sticks[0].hand)
    check("右棒身份 right", sticks[1].hand == "right", sticks[1].hand)
    check("身份按画面位置（无需标记）", sticks[0].tip[0] < sticks[1].tip[0])

img = blank()
cv2.line(img, (0, 300), (640, 302), (150, 140, 120), 5)   # 仅水平长线
check("仅水平长线不误检", len(stt.detect_sticks(img, cfg)) == 0)

img = blank()
cv2.line(img, (100, 200), (130, 260), (160, 160, 160), 5)  # 短噪声线段（< 最短长度）
check("短噪声不误检", len(stt.detect_sticks(img, cfg)) == 0)

# ---- 2. 位移判定 ----
print("\n[2] EMA 位移判定")
J = stt.DisplacementJudge(cfg, "right")
T0 = 10_000
# 基线初始化
f, _ = J.update(300.0, T0)
check("首帧建立基线不触发", not f and J.st.armed)
# 静止 1 秒
fires = [J.update(300.0 + np.random.uniform(-1, 1), T0 + i * 33)[0] for i in range(30)]
check("静止抖动不触发", not any(fires))
# 慢漂移：约 12px/s 向下移动 1.5 秒（稳态 dy ≈ v·tau ≈ 18px << 45）
fires = [J.update(300.0 + i * 0.4, T0 + 1000 + i * 33)[0] for i in range(45)]
check("慢速漂移不触发", not any(fires), f"末帧 dy={J.st.last_dy:.1f}")
# 快速下挥：3 帧内下压 80px（在鼓面内）
f1, _ = J.update(330.0, T0 + 2600, inside=True)
f2, dy2 = J.update(410.0, T0 + 2633, inside=True)
check("快速下挥触发敲击", f2, f"dy={dy2:.0f}")
check("触发后立即 disarmed", not J.st.armed)
# 未回弹继续压住不重复
fires = [J.update(412.0, T0 + 2700 + i * 33, inside=True)[0] for i in range(20)]
check("压住不动不重复触发", not any(fires))
# 回弹（抬起回到基线附近）
J.update(320.0, T0 + 3500, inside=True)
check("回弹后重新武装", J.st.armed)
# 基线已自适应到新高度，再次快挥仍触发
f, dy = J.update(395.0, T0 + 3800, inside=True)
check("基线自适应后再次下挥触发", f, f"dy={dy:.0f}")
# 鼓面外快速下挥不触发（快速横移路过的场景）
J2 = stt.DisplacementJudge(cfg, "left")
J2.update(300.0, T0)
J2.update(310.0, T0 + 33)
f, _ = J2.update(400.0, T0 + 66, inside=False)
check("鼓面外（inside=False）不触发", not f, "快速横移路过的保护")

# ---- 3. 端到端：Tap → 模式判决 ----
print("\n[3] 端到端动作判决")
cfg_g = gd.GestureConfig()
rec = gd.TapRecognizer(cfg_g)
geo = gd.ellipse_geometry(np.zeros((480, 640, 3), np.uint8), 345.0, cfg_g)
rec.set_geometry(geo)
delay = cfg_g.decision_delay_ms
# 双手同时敲中心圆区 → jump（需等判决延迟后 flush）
rec.ingest_external_tap(gd.Tap(2000, "center", 0.95, 320, 420, hand="left"), 2000)
rec.ingest_external_tap(gd.Tap(2020, "center", 0.95, 330, 420, hand="right"), 2020)
acts = rec._flush_patterns(2020 + delay)
names = [a["action"] for a in acts]
check("左右同时敲中心产出 jump（同步跳）", "jump" in names, str(names))
# 单侧敲 → 方向动作
rec.ingest_external_tap(gd.Tap(4000, "left", 0.95, 210, 400, hand="left"), 4000)
acts = rec._flush_patterns(4000 + delay)
names = [a["action"] for a in acts]
check("单侧敲产出方向动作", "left" in names, str(names))
# 新映射：RL 同时敲任意区（非中心）→ jump
rec.ingest_external_tap(gd.Tap(6000, "left", 0.95, 200, 400, hand="left"), 6000)
rec.ingest_external_tap(gd.Tap(6020, "right", 0.95, 440, 400, hand="right"), 6020)
acts = rec._flush_patterns(6020 + delay)
names = [a["action"] for a in acts]
check("RL 同时敲侧区也产出 jump（不再要求中心）", "jump" in names, str(names))
# RR 双击 → turn_right、LL 双击 → turn_left
rec.ingest_external_tap(gd.Tap(8000, "right", 0.95, 440, 400, hand="right"), 8000)
rec.ingest_external_tap(gd.Tap(8060, "right", 0.95, 445, 405, hand="right"), 8060)
acts = rec._flush_patterns(8060 + delay)
names = [a["action"] for a in acts]
check("RR 双击产出 turn_right", "turn_right" in names, str(names))

# ---- 4. 集成：stick-track 主路径 ----
print("\n[4] stick-track 主路径集成")
cfg_c = gd.GestureConfig(stick_track_mode=True)
ctl = gd.GestureController(cfg=cfg_c)


def frame_with(y_l, x_l=230):
    """合成帧：左棒尖在 (x_l, y_l)（鼓面内），右棒尖固定在鼓面外。"""
    img = blank()
    draw_stick(img, x_l + 30, y_l - 220, x_l, y_l)
    draw_stick(img, 460, 200, 500, 380)
    return img


# 双棒初始帧
img = blank()
draw_stick(img, 260, 200, 230, 415)
draw_stick(img, 460, 200, 500, 380)
state, acts = ctl._process_stick_frame(img, 5000)
check("state 返回且含 sticks", isinstance(state, dict) and "sticks" in state)
check("双棒身份识别", [s["hand"] for s in state["sticks"]] == ["left", "right"],
      str([s["hand"] for s in state["sticks"]]))
# 基线收敛：左棒悬停在 y=350 共 2 秒（EMA 时间常数 tau=2s，收敛约 86%）
t = 6000
for _ in range(60):
    state, _ = ctl._process_stick_frame(frame_with(350), t)
    t += 33
# 快挥：3 帧内下压约 90px（棒尖保持在鼓面内）；模式判决有 decision_delay_ms
# 延迟窗口，触发后需继续跑帧等判决产出。
fired_n = 0
for y_l in (355, 360, 440, 445, 430) + (430,) * 15:
    state, acts = ctl._process_stick_frame(frame_with(int(y_l)), t)
    fired_n += len(acts)
    t += 33
check("左棒快挥产出动作", fired_n >= 1, f"actions={fired_n}")
check("命中记录生成", ctl.recognizer._last_hit is not None)
out = ctl.draw_overlay(frame_with(430), state)
check("鼓棒叠加渲染成功", out.shape == (480, 640, 3) and out.any())

# ---- 5. 食指尖位移判定（fingertip-track，无 MediaPipe 合成测试）----
print("\n[5] 食指尖位移判定集成（无鼓面、纯位移、zone 按画面位置）")
cfg_f = gd.GestureConfig(fingertip_track_mode=True, pose_mode=False)  # 旧戳击路径回归
ctl_f = gd.GestureController(cfg=cfg_f)


def fingertip_entry(x, y, score=0.95):
    """合成 by_hand 条目：食指尖坐标（landmark 8 的像素坐标）。"""
    return {"x": x, "y": y, "score": score, "hand": "right", "index": 0,
            "pts": [(x, y)] * 21, "contact": None}


t = 8000
for _ in range(60):  # 基线收敛：食指尖悬停 y=350 共 2 秒
    state, _ = ctl_f._feed_fingertip({"right": fingertip_entry(320, 350)},
                                     geo, t)
    t += 33
check("食指尖模式基线收敛", abs(list(ctl_f._stick_judges.values())[0].st.baseline - 350) < 8,
      f"baseline={list(ctl_f._stick_judges.values())[0].st.baseline:.1f}")
# 无鼓面约束：食指在鼓面椭圆之外（y=350 高于椭圆顶）也照常追踪
fired_n = 0
all_actions = []
for y in (355, 360, 440, 445, 430) + (430,) * 15:
    state, acts = ctl_f._feed_fingertip({"right": fingertip_entry(320, y)}, geo, t)
    fired_n += len(acts)
    all_actions.extend(a["action"] for a in acts)
    t += 33
check("食指尖快挥产出动作（无位置约束）", fired_n >= 1, f"actions={fired_n}")
check("右手单击产出 right（手身份优先于画面分区，中区也是右移）",
      "right" in all_actions, str(all_actions))
check("食指尖命中记录生成", ctl_f.recognizer._last_hit is not None)
check("state 含 fingertips 字段",
      any(d.get("hand") == "right" for d in state.get("fingertips") or []))
# 单击按手身份（2026-12-04 定案）：右手戳=右移，与手在画面哪个分区无关。
# 右手在画面最左侧（x=80）点击 → 仍产出 right（角色右移）
ctl_f.recognizer._taps.clear()
ctl_f.recognizer._flush_patterns(t)
t += 2000
ctl_f._stick_judges["right"].st.baseline = 350.0  # 重置基线便于触发
fired_n = 0
all_actions = []
for y in (355, 360, 440, 445, 430) + (430,) * 15:
    state, acts = ctl_f._feed_fingertip({"right": fingertip_entry(80, y)}, geo, t)
    fired_n += len(acts)
    all_actions.extend(a["action"] for a in acts)
    t += 33
check("右手单击产出 right（按手身份，不看画面分区）", "right" in all_actions,
      f"actions={fired_n} {all_actions}")
check("右手单击不产出 left", "left" not in all_actions, str(all_actions))

# 左手单击（画面右侧 x=560）→ left（同样按手身份）
t += 2000
ctl_f.recognizer._taps.clear()
ctl_f.recognizer._flush_patterns(t)
ctl_f._stick_judges["left"] = stt.DisplacementJudge(ctl_f._judge_cfg(), "left")
ctl_f._stick_judges["left"].st.baseline = 350.0
fired_n = 0
all_actions = []
for y in (355, 360, 440, 445, 430) + (430,) * 15:
    state, acts = ctl_f._feed_fingertip({"left": fingertip_entry(560, y)}, geo, t)
    fired_n += len(acts)
    all_actions.extend(a["action"] for a in acts)
    t += 33
check("左手单击产出 left（按手身份）", "left" in all_actions,
      f"actions={fired_n} {all_actions}")
out = ctl_f.draw_overlay(blank(), state)
check("食指尖叠加渲染成功", out.shape == (480, 640, 3) and out.any())

# ---- 6. 新动作映射：RRL=攻击 / LLR=闪避 / 握拳=大招 / 中心三连已删除 ----
print("\n[6] 扩展动作映射（RRL/LLR/握拳）")
rec2 = gd.TapRecognizer(gd.GestureConfig())
rec2.set_geometry(geo)
d2 = gd.GestureConfig().decision_delay_ms
# R-R-L 三击 → attack（等判决延迟后 flush）
for t_ms, hand in ((10000, "right"), (10150, "right"), (10300, "left")):
    rec2.ingest_external_tap(gd.Tap(t_ms, "right" if hand == "right" else "left",
                                    0.95, 320, 420, hand=hand), t_ms)
acts = rec2._flush_patterns(10300 + d2)
names = [a["action"] for a in acts]
check("RRL 三击产出 attack", "attack" in names, str(names))
# L-L-R 三击 → dodge
for t_ms, hand in ((20000, "left"), (20150, "left"), (20300, "right")):
    rec2.ingest_external_tap(gd.Tap(t_ms, hand, 0.95, 320, 420, hand=hand), t_ms)
acts = rec2._flush_patterns(20300 + d2)
names = [a["action"] for a in acts]
check("LLR 三击产出 dodge", "dodge" in names, str(names))
# 中心三连已删除：center 单击兜底 attack，不再产出 dodge/finisher
for t_ms in (30000, 30150, 30300):
    rec2.ingest_external_tap(gd.Tap(t_ms, "center", 0.95, 320, 420, hand="left"), t_ms)
acts = rec2._flush_patterns(30300 + d2)
names = [a["action"] for a in acts]
check("center 三击不再产出 dodge/finisher", "dodge" not in names and "finisher" not in names,
      str(names))

# 握拳触发大招：合成握拳骨架 + 持续 200ms → finisher；握拳手不触发位移敲击
ctl_g = gd.GestureController(cfg=gd.GestureConfig(fingertip_track_mode=True, pose_mode=False))  # 旧路径回归
# 合成握拳：腕(320,200)，四指 MCP 距腕约 60px，握拳时指尖卷回 MCP 附近（距腕≈68px，
# 比值 68/60≈1.13 < 1.25 → 弯曲）
fist_pts = [(320, 200)]
for i, dx in enumerate((-30, -10, 10, 30)):
    fist_pts.extend([(320 + dx, 260), (320 + dx, 262), (320 + dx, 264), (320 + dx, 268)])
fist_pts = fist_pts[:21]
while len(fist_pts) < 21:
    fist_pts.append((320, 240))
check("合成握拳骨架 is_fist=True", gd.is_fist(fist_pts, gd.GestureConfig()))
open_pts = [(320, 200 - i * 30) for i in range(21)]      # 手指伸直向上
check("合成张开手 is_fist=False", not gd.is_fist(open_pts, gd.GestureConfig()))
entry_fist = {"x": 320.0, "y": 220.0, "score": 0.95, "hand": "right",
              "index": 0, "pts": fist_pts, "contact": None, "fist": True}
t = 30000
all_acts = []
for _ in range(10):  # 握拳持续 330ms > fist_confirm_ms
    state, acts = ctl_g._feed_fingertip({"right": entry_fist}, geo, t)
    all_acts.extend(acts)
    t += 33
names = [a["action"] for a in all_acts]
check("握拳保持触发 finisher 大招", "finisher" in names, str(names))
check("握拳手不产生位移敲击", all(a["action"] != "attack" for a in all_acts), str(names))
# 松开（换成张开手）→ 大招触发器重置，再次握拳可再触发
entry_open = {"x": 320.0, "y": 220.0, "score": 0.95, "hand": "right",
              "index": 0, "pts": open_pts, "contact": None, "fist": False}
state, _ = ctl_g._feed_fingertip({"right": entry_open}, geo, t)
t += 33
fired2 = 0
for _ in range(10):
    state, acts = ctl_g._feed_fingertip({"right": entry_fist}, geo, t)
    fired2 += len([a for a in acts if a["action"] == "finisher"])
    t += 33
check("松开后再次握拳可再触发", fired2 >= 1, f"n={fired2}")

print(f"\n结果：{PASS} 通过 / {FAIL} 失败")
raise SystemExit(0 if FAIL == 0 else 1)
