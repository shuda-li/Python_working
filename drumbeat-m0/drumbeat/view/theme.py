"""表现层配色、布局常量与字体加载。

纯数据 + 两个工具函数，不依赖任何游戏逻辑。"""
from __future__ import annotations

import os
import pygame
from ..config import SCREEN_H, SCREEN_W


# 英歌脸谱配色：红 / 黑 / 白 / 金
RED = (200, 16, 46)


DARK = (18, 18, 20)


INK = (26, 26, 30)


WHITE = (242, 240, 230)


GOLD = (184, 134, 11)


GREY = (150, 150, 150)


DIM = (96, 96, 104)


ORANGE = (230, 110, 40)


BLUE = (70, 130, 180)


GREEN = (60, 160, 90)


GROUND_SCREEN_Y = SCREEN_H * 0.76


# 资源条配色：颜色随当前值分层，特效由变化事件驱动（纯表现，不改数值）
BAR_HP_HIGH = (200, 16, 46)


BAR_HP_MID = (230, 60, 40)


BAR_HP_LOW = (245, 110, 60)


BAR_HP_DARK = (108, 18, 28)


BAR_HP_EMPTY = (90, 30, 35)


BAR_EN_LOW = (133, 79, 11)


BAR_EN_MID = (184, 134, 11)


BAR_EN_HIGH = (230, 160, 30)


BAR_EN_FULL = (239, 159, 39)


BAR_EASE_S = 0.12          # 显示值追随真实值的时间常数


BAR_GHOST_S = 0.35         # 下降残影时长


BAR_FLASH_S = 0.16         # 受击白闪时长


BAR_HEAL_S = 0.25          # 回血扫光时长（预留）


BAR_SHAKE_S = 0.22         # 受击抖动时长


BAR_PARTICLE_S = 0.25      # 大增量粒子时长


BAR_FINISHER_S = 0.40      # 满堂彩消耗残影时长


BAR_FULL_SWEEP_S = 1.20    # 满槽高光扫过周期


BAR_PARTICLE_GAIN = 8.0    # 触发粒子的单次增量门槛（点数）


BAR_SHAKE_PX = 2           # 抖动幅度上限


# HUD 分区：上沿两角放常驻读数，下沿放唯一状态条，中间留给角色与敌人。
HUD_TOP_BAND_H = 112


HUD_STATUS_BAND_H = 64


HUD_STATUS_Y = SCREEN_H - HUD_STATUS_BAND_H + 6


PLAY_SAFE_RECT = (0, HUD_TOP_BAND_H, SCREEN_W, SCREEN_H - HUD_TOP_BAND_H - HUD_STATUS_BAND_H)


# 中文环境字体差异太多，先按覆盖最广的排。
_FONT_CANDIDATES = ("microsoftyaheiui", "microsoftyahei", "simhei", "simsun", "notosanscjksc", "arialunicodems")


# 兜底直接按文件名找：pygame 2.6.1 的 match_font 在部分 Windows 机器上会因为
# 注册表里存在非字符串的字体值而抛 TypeError（splitext 收到 int），整局都起不来。
_FONT_FILES = ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc", "Deng.ttf", "arialuni.ttf")


def _font_dirs() -> list[str]:
    dirs = []
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot") or r"C:\Windows"
    dirs.append(os.path.join(windir, "Fonts"))
    dirs.append(os.path.join(os.path.expanduser("~"), "AppData", "Local", "Microsoft", "Windows", "Fonts"))
    return dirs


def load_font(size: int) -> pygame.font.Font:
    for filename in _FONT_FILES:
        for folder in _font_dirs():
            path = os.path.join(folder, filename)
            if os.path.isfile(path):
                try:
                    return pygame.font.Font(path, size)
                except Exception:
                    continue
    try:
        for name in _FONT_CANDIDATES:
            path = pygame.font.match_font(name)
            if path:
                return pygame.font.Font(path, size)
    except Exception:
        pass
    # 最后兜底：内置字体（无中文，但至少能起来，不会把整局卡死）。
    return pygame.font.Font(None, size)


def _mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    k = max(0.0, min(1.0, float(t)))
    return (int(a[0] + (b[0] - a[0]) * k),
            int(a[1] + (b[1] - a[1]) * k),
            int(a[2] + (b[2] - a[2]) * k))
