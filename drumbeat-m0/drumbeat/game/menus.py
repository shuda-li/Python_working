"""菜单输入：主菜单、关卡、记录榜、帮助、行装与角色选择的按键处理。"""
from __future__ import annotations

import pygame
from .. import records as run_records
from ..items import SLOTS as ITEMS_SLOTS
from ..config import DATA
from ..items import ITEMS
from .constants import CHARACTERS, MENU_ITEMS


class MenuInputMixin:
    # ------------------------------------------------------------------ 菜单
    def _handle_menu(self) -> None:
        """菜单态的输入处理：上下移动选择、回车确认（Esc 由全局处理，只返回不退出）。"""
        n = len(MENU_ITEMS)
        if self._key_edge(pygame.K_UP) or self._key_edge(pygame.K_w):
            self.menu_index = (self.menu_index - 1) % n
        if self._key_edge(pygame.K_DOWN) or self._key_edge(pygame.K_s):
            self.menu_index = (self.menu_index + 1) % n
        if self._key_edge(pygame.K_RETURN) or self._key_edge(pygame.K_SPACE):
            self._menu_confirm()

    def _menu_confirm(self) -> None:
        """确认菜单选择。"""
        item = MENU_ITEMS[self.menu_index]
        if item == "开始游戏":
            self._close_submenus()
            self.restart(full=True)
        elif item == "选择关卡":
            self.level_menu_index = self.level_index
            self.show_level_menu = True
        elif item == "选择角色":
            self.char_index = max(0, next((i for i, c in enumerate(CHARACTERS)
                                            if c["id"] == self.selected_char_id), 0))
            self.show_char_menu = True
        elif item == "行装":
            self.loadout_slot = 0
            self.loadout_sel = 0
            self.show_loadout_menu = True
        elif item == "记录榜":
            self.record_rows = run_records.load()
            self.records_scroll = 0
            self.show_records_menu = True
        elif item == "操作说明":
            self.show_help_menu = True

    def _close_submenus(self) -> None:
        self.show_char_menu = False
        self.show_help_menu = False
        self.show_level_menu = False
        self.show_records_menu = False
        self.show_loadout_menu = False

    def _handle_level_menu(self) -> None:
        """关卡选择：上下选关、回车直接开局、Esc 返回。"""
        n = len(DATA.levels)
        if n <= 0:
            self.show_level_menu = False
            return
        if self._key_edge(pygame.K_UP) or self._key_edge(pygame.K_w):
            self.level_menu_index = (self.level_menu_index - 1) % n
        if self._key_edge(pygame.K_DOWN) or self._key_edge(pygame.K_s):
            self.level_menu_index = (self.level_menu_index + 1) % n
        if self._key_edge(pygame.K_RETURN) or self._key_edge(pygame.K_SPACE):
            if DATA.levels[self.level_menu_index].get("unlocked", True):
                self._apply_level(self.level_menu_index)
                self._close_submenus()
                self.restart(full=True)

    def _handle_records_menu(self) -> None:
        """记录榜：上下滚动历史记录，←→ / Tab 切净装·携装，Esc 或回车返回。"""
        if self._key_edge(pygame.K_TAB) or self._key_edge(pygame.K_LEFT) \
                or self._key_edge(pygame.K_RIGHT):
            self.records_tab = "gear" if self.records_tab == "solo" else "solo"
            self.records_scroll = 0
        rows = self._records_in_tab()
        if self._key_edge(pygame.K_UP) or self._key_edge(pygame.K_w):
            self.records_scroll = max(0, self.records_scroll - 1)
        if self._key_edge(pygame.K_DOWN) or self._key_edge(pygame.K_s):
            self.records_scroll = min(max(0, len(rows) - 9), self.records_scroll + 1)
        if self._key_edge(pygame.K_RETURN):
            self.show_records_menu = False

    def _records_in_tab(self) -> list[dict]:
        """按当前 tab 过滤。携装 = 全量（净装成绩也在里面），净装 = 只收空装备栏。"""
        if self.records_tab == "solo":
            return [r for r in self.record_rows if not run_records.is_geared(r)]
        return list(self.record_rows)

    def _handle_help_menu(self) -> None:
        """操作说明子界面的输入：Esc 或 回车 返回主菜单。"""
        if self._key_edge(pygame.K_ESCAPE) or self._key_edge(pygame.K_RETURN):
            self.show_help_menu = False

    def _loadout_candidates(self) -> list:
        """候选列表：第 0 项固定是「卸下」，之后是该部位已拥有的装备。"""
        return [None] + self._owned_slots(ITEMS_SLOTS[self.loadout_slot])

    def _handle_loadout_menu(self) -> None:
        """行装：←→ 换部位、↑↓ 选装备、回车穿上 / 卸下、Esc 返回。"""
        if self._key_edge(pygame.K_LEFT) or self._key_edge(pygame.K_a):
            self.loadout_slot = (self.loadout_slot - 1) % len(ITEMS_SLOTS)
            self.loadout_sel = 0
        if self._key_edge(pygame.K_RIGHT) or self._key_edge(pygame.K_d):
            self.loadout_slot = (self.loadout_slot + 1) % len(ITEMS_SLOTS)
            self.loadout_sel = 0
        slot = ITEMS_SLOTS[self.loadout_slot]
        cands = self._loadout_candidates()
        if self._key_edge(pygame.K_UP) or self._key_edge(pygame.K_w):
            self.loadout_sel = (self.loadout_sel - 1) % max(1, len(cands))
        if self._key_edge(pygame.K_DOWN) or self._key_edge(pygame.K_s):
            self.loadout_sel = (self.loadout_sel + 1) % max(1, len(cands))
        self.loadout_sel = min(self.loadout_sel, max(0, len(cands) - 1))
        if self._key_edge(pygame.K_RETURN) or self._key_edge(pygame.K_SPACE):
            pick = cands[self.loadout_sel] if cands else None
            self._set_equipped(slot, pick.id if pick is not None else None)
            if pick is not None:
                self._say(f"已装备 {pick.name}", 1.0, ITEMS.rarity_color(pick.rarity))

    def _handle_char_menu(self) -> None:
        """角色选择子界面的输入：左右切换、回车确认、Esc 返回。"""
        n = len(CHARACTERS)
        if self._key_edge(pygame.K_LEFT) or self._key_edge(pygame.K_a):
            self.char_index = (self.char_index - 1) % n
        if self._key_edge(pygame.K_RIGHT) or self._key_edge(pygame.K_d):
            self.char_index = (self.char_index + 1) % n
        if self._key_edge(pygame.K_RETURN) or self._key_edge(pygame.K_SPACE):
            # 确认选择（未解锁角色不可选）
            if not CHARACTERS[self.char_index]["locked"]:
                self.selected_char_id = CHARACTERS[self.char_index]["id"]
                self._apply_character()
                self.show_char_menu = False
        if self._key_edge(pygame.K_ESCAPE):
            self.show_char_menu = False
