"""手型特征：21 点关键点 → 各手势判据要用的量。**纯函数，不依赖摄像头/pygame。**

为什么单独一个模块：采集器、分析器、运行时三边都要算同一套特征。
各写一份必然漂移——这一轮就撞上了：分析器用 3D（world）比值，tracker 却用 2D 比值，
同一份数据两边结论不一致，排查花掉大半小时。现在只有这一份实现。

**为什么握拳用 3D 而不是 2D**（实测，2026-12-06 采集 2049 帧）：
手转向摄像头时 2D 投影被严重压缩，张开的手也会算出「蜷曲」的比值；
3D world 坐标是米制真实形状，视角无关。同一批数据 3D 的可分性明显更好，
误判率从 13.2%（2D）降到 4.6%（3D）。
"""
from __future__ import annotations

import math

WRIST = 0
# (指根 mcp, 指尖 tip)：食指 / 中指 / 环指 / 小指
FINGERS = ((5, 8), (9, 12), (13, 16), (17, 20))
MCP = (5, 9, 13, 17)
PIP = (6, 10, 14, 18)
TIP = (8, 12, 16, 20)
PALM_IDX = (0, 5, 9, 13, 17)


def ratios_2d(lm, w: int, h: int) -> list[float]:
    """四指比值（2D）：指尖到腕距离 ÷ 指根到腕距离。伸直≈1.7~1.9，握拳≈0.8。"""
    wx, wy = lm[WRIST][0] * w, lm[WRIST][1] * h
    out = []
    for mcp, tip in FINGERS:
        d_mcp = math.dist((lm[mcp][0] * w, lm[mcp][1] * h), (wx, wy))
        d_tip = math.dist((lm[tip][0] * w, lm[tip][1] * h), (wx, wy))
        out.append(d_tip / max(1e-6, d_mcp))
    return out


def ratios_3d(world) -> list[float] | None:
    """四指比值（3D world，米制）。world 缺失时返回 None，调用方自己决定回退。"""
    if not world or len(world) < 21:
        return None
    w0 = (world[WRIST][0], world[WRIST][1], world[WRIST][2])
    out = []
    for mcp, tip in FINGERS:
        d_mcp = math.dist((world[mcp][0], world[mcp][1], world[mcp][2]), w0)
        d_tip = math.dist((world[tip][0], world[tip][1], world[tip][2]), w0)
        out.append(d_tip / max(1e-6, d_mcp))
    return out


def curl_angles_3d(world) -> list[float] | None:
    """四指弯曲角（度）：指根→近节 与 近节→指尖 两段向量的夹角。

    0° = 完全伸直，越大越蜷。握拳实测 110~135°，半握 80~100°，张开 20~45°。
    用途：比值之外的交叉验证——「移动中认不出握拳」那次就是靠它确认
    采集时手只弯到 90°（和半握一样），而不是判据出错。
    """
    if not world or len(world) < 21:
        return None
    out = []
    for m, p, t in zip(MCP, PIP, TIP):
        a = [world[p][i] - world[m][i] for i in range(3)]
        b = [world[t][i] - world[p][i] for i in range(3)]
        na = math.sqrt(sum(c * c for c in a))
        nb = math.sqrt(sum(c * c for c in b))
        cos = sum(x * y for x, y in zip(a, b)) / max(1e-9, na * nb)
        out.append(math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
    return out


def palm_normal(world) -> tuple[float, float, float] | None:
    """掌心法向量（单位化）：腕→食指根 × 腕→小指根。

    **符号不能写死**：叉积方向随手侧翻转，而「哪一侧该翻」取决于 mirror/swap_hands
    的组合。实测同一批图用错约定，可分性从 74% 塌到 3%。所以这里只给原始值，
    由调用方按手侧校正（见 `normal_y`）。
    """
    if not world or len(world) < 21:
        return None
    a = [world[5][i] - world[0][i] for i in range(3)]
    b = [world[17][i] - world[0][i] for i in range(3)]
    n = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    length = math.sqrt(sum(c * c for c in n)) or 1e-9
    return (n[0] / length, n[1] / length, n[2] / length)


def normal_y(world, side: str = "", flip_left: bool = True) -> float | None:
    """掌心法向量 y 分量，按手侧校正符号。

    `flip_left` 决定「哪一侧要翻」：这由 mirror/swap_hands 组合决定，
    手面朝下那一组采集完才能定（分析器会自动比较三种约定）。
    """
    n = palm_normal(world)
    if n is None:
        return None
    ny = n[1]
    if side == "left" and flip_left:
        ny = -ny
    elif side != "left" and not flip_left:
        ny = -ny
    return ny


def palm_down_features(world, side: str = "", flip_left: bool = True
                       ) -> tuple[float, float] | None:
    """手面朝下判据要用的两个量：`(ny, |nz|)`，ny 已按手侧校正符号。

    **为什么要 |nz|**：单看 ny 分不开「掌心朝下」和「侧立（拇指朝上）」——
    实测侧立时 ny≈-0.65~-0.74，和正样本（-0.79~-0.99）重叠；
    但侧立的 |nz|≈0.75（手掌竖着，法向量指向镜头），正样本只有 0.20~0.34。
    两个条件一起用：组内命中 97.5%、误判 0%（单看 ny 时误判 2.7%）。

    `flip_left` 由 mirror/swap_hands 组合决定，分析器会自动比较三种约定后给出。
    """
    n = palm_normal(world)
    if n is None:
        return None
    ny = n[1]
    if side == "left" and flip_left:
        ny = -ny
    elif side != "left" and not flip_left:
        ny = -ny
    return (ny, abs(n[2]))


def is_palm_down(features, ny_threshold: float, nz_threshold: float) -> bool:
    """手面朝下：ny 足够负（掌心朝下）且 |nz| 足够小（手掌是平放的，不是竖着）。

    实测（2026-12-06 palmdown 组，正样本手帧 978 / 组内负样本 1332）：
    正样本 ny p10/p50/p90 = -0.99/-0.94/-0.80，|nz| 中位 0.20~0.34；
    负样本里最难分的是 palm_side（侧立）ny -0.65~-0.74、|nz| 0.69~0.82。
    ny≤-0.70 且 |nz|≤0.60 → 命中 97.5% / 误判 0%，段级 27/27 命中、39 段负样本 0 误触发。
    """
    if features is None:
        return False
    ny, nz = features
    return ny <= ny_threshold and nz <= nz_threshold


def curled_count(ratios, threshold: float) -> int:
    """比值低于 threshold 的手指数量。"""
    return sum(1 for v in ratios if v < threshold)


def is_fist(ratios, threshold: float, min_fingers: int) -> bool:
    """握拳：至少 `min_fingers` 根手指的比值低于 `threshold`。

    实测（480p 归一无关，3D）：握拳四指 0.79~0.95，半握 1.23~1.37，张开 1.5~1.9。
    阈值取 1.15 时握拳与半握分得开；min_fingers=4 比 3 更抗「三指蜷曲的怪姿势」。
    """
    return curled_count(ratios, threshold) >= min_fingers


def is_peace(ratios, extend: float, curl: float) -> bool:
    """比耶：食指+中指伸直（≥extend），环指+小指蜷曲（<curl）。阈值待采集后定。"""
    return ratios[0] >= extend and ratios[1] >= extend and ratios[2] < curl and ratios[3] < curl


def tightness(ratios) -> float:
    """握拳松紧度 0~1，给预览窗/提示用：0=完全张开，1=握紧。

    用途：玩家「握得太松」时判不出来会很困惑，界面上给一条松紧条，
    一眼就知道要再握紧一点（移动中握拳认不出，就是松紧度不够）。
    """
    if not ratios:
        return 0.0
    mean = sum(ratios) / len(ratios)
    return max(0.0, min(1.0, (1.75 - mean) / (1.75 - 0.85)))
