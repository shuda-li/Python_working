"""标定预览窗：把镜像画面 + 手型状态画到一帧图上。

**所有 cv2 GUI 调用都在主线程**（`PoseService.preview_tick`，由游戏主循环每帧调）。
在后台线程里 `cv2.imshow` 在 Windows 上会阻塞 HighGUI 的消息泵——线程卡死、
取样直接停摆，这个坑踩过一次就不要再踩。

窗口里的元素都是为「看懂手型」服务的：
* 手位圆点：绿色＝张开、红色＝握拳（已确认）、蓝色＝比耶（已确认）、黄色＝单帧判成拳但还在确认窗内
* 每只手一条**松紧条**：握得太松时判不出来，条上有个刻度就是进入阈值，
  一眼就知道「要再握紧一点」——移动中握拳认不出，就是松紧度不够
* 松紧条右侧直接写出四指比值和比耶判据（伸直≥/蜷曲<），比耶认不出时能一眼看出是哪根手指没到位
* 底部状态行：当前走位 / 双拳 / 攻击 / 最近触发的动作
* 手不在画面：整窗红框 + `HAND OUT OF FRAME`
"""
from __future__ import annotations

import os

import cv2

from . import shapes

_CJK_FONT = None
_CJK_TRIED = False


def _cjk_font():
    """cv2.putText 画不了中文，被拒原因这一行用 PIL。字体只找一次，之后复用。"""
    global _CJK_FONT, _CJK_TRIED
    if _CJK_TRIED:
        return _CJK_FONT
    _CJK_TRIED = True
    try:
        from PIL import ImageFont
    except Exception:
        return None
    for name in ("msyh.ttc", "simhei.ttf", "simsun.ttc"):
        path = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", name)
        if os.path.isfile(path):
            try:
                _CJK_FONT = ImageFont.truetype(path, 15)
                break
            except Exception:
                continue
    return _CJK_FONT


def _draw_cjk(img, items: list):
    """items: [(x, y, 文本, BGR 颜色)]。PIL 不可用时原样返回，不影响其它内容。"""
    font = _cjk_font()
    if font is None or not items:
        return img
    try:
        import numpy as np
        from PIL import Image, ImageDraw

        pil = Image.fromarray(img[:, :, ::-1])
        d = ImageDraw.Draw(pil)
        for x, y, text, color in items:
            d.text((x, y), text, font=font, fill=(color[2], color[1], color[0]))
        return np.asarray(pil)[:, :, ::-1].copy()
    except Exception:
        return img


def draw(frame, sample, snap: dict, params: dict, fps: float, latency_ms: float):
    """返回可直接 imshow 的 BGR 图。"""
    scale = float(params.get("preview_scale", 0.55))
    img = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    debug = snap.get("debug", {})
    recent = snap.get("recent", [])
    hands_n = int(debug.get("hands", 0))

    th_in = float(params.get("fist_ratio_threshold", 1.15))
    pd_ny = float(params.get("palmdown_ny_threshold", -0.70))
    pd_nz = float(params.get("palmdown_nz_threshold", 0.60))
    fist_on = debug.get("fist", {})
    pending = debug.get("pending", {})
    peace_on = debug.get("peace", {})
    pe_ext = float(params.get("peace_extend_threshold", 1.6))
    pe_cur = float(params.get("peace_curl_threshold", 1.3))

    for side, hp in sample.hands.items():
        cx, cy = int(hp.x * scale), int(hp.y * scale)
        if fist_on.get(side):
            color = (60, 60, 235)          # 红：已确认握拳
        elif peace_on.get(side):
            color = (235, 170, 60)         # 蓝：已确认比耶（攻击）
        elif pending.get(side):
            color = (0, 200, 245)          # 黄：确认窗内
        else:
            color = (90, 220, 120)         # 绿：张开
        cv2.circle(img, (cx, cy), 9, color, 2)
        cv2.putText(img, "L" if side == "left" else "R", (cx + 12, cy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        # 松紧条：0=张开 1=握紧；竖线是「进入握拳」所需的松紧度
        if hp.ratios:
            tight = shapes.tightness(hp.ratios)
            need = shapes.tightness([th_in] * 4)
            bx, by = (14, 40) if side == "left" else (14, 62)
            bw, bh = 150, 10
            cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (60, 60, 70), -1)
            cv2.rectangle(img, (bx, by), (bx + int(bw * tight), by + bh), color, -1)
            nx = bx + int(bw * need)
            cv2.line(img, (nx, by - 3), (nx, by + bh + 3), (235, 235, 235), 1)
            tag = "握紧" if tight >= need else "太松"
            # 比耶提示：食指/中指要伸直、环指/小指要蜷曲，四个数直接摆出来最好懂
            if len(hp.ratios) >= 4:
                r0, r1, r2, r3 = hp.ratios[:4]
                peace_raw = shapes.is_peace(hp.ratios, pe_ext, pe_cur)
                tag2 = (f"  耶 {'✓' if peace_raw else '✗'}"
                        f" 伸{r0:.2f}/{r1:.2f}(≥{pe_ext:.1f})"
                        f" 蜷{r2:.2f}/{r3:.2f}(<{pe_cur:.1f})")
            else:
                tag2 = ""
            pd = hp.palm_down
            if pd is None:
                tag3 = "  朝下 ?(无3D)"
            else:
                down_raw = shapes.is_palm_down(pd, pd_ny, pd_nz)
                tag3 = (f"  朝下 {'✓' if down_raw else '✗'}"
                        f" ny{pd[0]:+.2f}(≤{pd_ny:.2f}) nz{pd[1]:.2f}(≤{pd_nz:.2f})")
            cv2.putText(img, f"{'L' if side == 'left' else 'R'} 松紧 {tight:.2f} {tag}"
                             f"{'  2D' if not hp.has_3d else ''}{tag2}",
                        (bx + bw + 8, by + 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
            cv2.putText(img, tag3, (bx + bw + 8, by + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (60, 200, 235) if (pd is not None and
                                           shapes.is_palm_down(pd, pd_ny, pd_nz))
                        else (150, 150, 160), 1, cv2.LINE_AA)

    if hands_n == 0:
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 255), 4)
        cv2.putText(img, "HAND OUT OF FRAME", (max(6, w // 2 - 92), h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

    acts = " ".join(dict.fromkeys(recent)) or "-"
    cv2.putText(img, f"FPS {fps:4.1f}  {latency_ms:4.0f}ms  {acts}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    # 当前后端：演示 F7 切换时，这一行是「前后端解耦」最直接的画面证据
    cv2.putText(img, f"SRC {snap.get('source', '?')}",
                (max(8, w - 150), 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (120, 220, 255), 1, cv2.LINE_AA)

    # 动态量：未启用也显示，采集时对着阈值调姿势
    lift = " ".join(
        f"{'L' if s == 'left' else 'R'} dy{float(debug.get(f'lift_dy_{s}', 0.0)):+.2f}"
        f"/v{float(debug.get(f'lift_v_{s}', 0.0)):+.2f}"
        for s in ("left", "right"))
    lift += "[ON]" if debug.get("lift_enabled") else "[OFF]"
    if debug.get("lift_ready") and debug.get("lift_side"):
        lift += ">" + str(debug["lift_side"])[0].upper()      # 刚触发的是哪只手
    cdist = debug.get("clap_dist")
    clap = ("CLAP --" if cdist is None else
            f"CLAP d{cdist:.2f} v{float(debug.get('clap_speed', 0.0)):+.2f}")
    clap += f" {'ARM' if debug.get('clap_armed') else '-'}"
    clap += "[ON]" if debug.get("clap_enabled") else "[OFF]"
    cv2.putText(img, f"LIFT {lift}  |  {clap}",
                (8, h - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (180, 180, 195), 1, cv2.LINE_AA)

    labels = debug.get("labels", {}) or {}
    used = debug.get("label_used", {}) or {}
    lab = "  ".join(
        f"{'L' if s == 'left' else 'R'}:{labels.get(s) or '--'}"
        f"{'' if used.get(s) else '*'}"
        for s in ("left", "right"))
    cv2.putText(img, f"LABEL {lab}", (8, h - 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.35, (120, 220, 255), 1, cv2.LINE_AA)

    walk_r = "走→" if debug.get("fist", {}).get("right") and not debug.get("both_fist") else "-"
    walk_l = "←走" if debug.get("fist", {}).get("left") and not debug.get("both_fist") else "-"
    both = "  满堂彩" if debug.get("both_fist") else ""
    atk = "  攻击" if debug.get("attack") else ""
    crouch = "  下蹲" if debug.get("crouch") else ""
    bottom_color = ((60, 60, 235) if debug.get("both_fist") else
                    (235, 170, 60) if debug.get("attack") else
                    (60, 200, 235) if debug.get("crouch") else (205, 205, 215))

    # 仲裁被拒原因：最有解释力的一行。中文必须用 PIL 画。
    cjk = [(8, h - 60,
            "被拒 " + "；".join(f"{a}:{r}" for a, r in
                              (debug.get("rejected", []) or [])[:2]),
            (0, 200, 255))] if debug.get("rejected") else []
    cjk.append((8, h - 14, f"右拳 {walk_r}   左拳 {walk_l}{both}{atk}{crouch}",
                bottom_color))
    return _draw_cjk(img, cjk)
