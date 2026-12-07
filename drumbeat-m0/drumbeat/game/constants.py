"""主菜单文案、角色表与图标字体缓存。"""
from __future__ import annotations

import pygame
from ..config import DATA
from ..view.theme import load_font


# 只有关闭窗口才退出进程，因此菜单不再提供「退出游戏」项；Esc 统一只做返回。
MENU_ITEMS = ("开始游戏", "选择关卡", "选择角色", "行装", "记录榜", "操作说明")


_ICON_FONTS: dict[int, pygame.font.Font] = {}


def _icon_font(size: int) -> pygame.font.Font:
    """装备图标字号的字体缓存。

    图标每帧每件都要画，`load_font` 每次都走 match_font + 新建 FreeType 实例，
    十几次候选就是每帧十几次字体查找，必须缓存。
    """
    f = _ICON_FONTS.get(size)
    if f is None:
        f = load_font(size)
        _ICON_FONTS[size] = f
    return f


# 角色列表：后续新增角色只需在此追加一项。
# 字段：id(唯一) / name(名称) / title(称号) / portrait(立绘素材键，取 characters/player 下某帧)
#       desc(描述) / locked(是否未解锁)
CHARACTERS = [
    {
        "id": "yingge_shaonian",
        "name": "英歌少年",
        "title": "踏鼓 · 初阵",
        "portrait": "idle",        # 立绘：用完整待机帧（新抠图，脸部与衣服不残缺）
        "desc": "潮汕英歌舞的年轻鼓手，以鼓为节、以槌为刃。",
        "passive": {"id": "buzhi_zhi_zhi", "name": "不灭之志",
                    "regen_pct_per_s": float(DATA.combat["passive_regen_pct_per_s"])},
        "locked": False,
    },
]
