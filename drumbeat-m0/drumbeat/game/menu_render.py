"""菜单绘制：行装、关卡、记录榜、角色、帮助与拾取卡片。"""
from __future__ import annotations

import pygame
from .. import records as run_records
from ..items import SLOTS as ITEMS_SLOTS
from ..config import DATA, SCREEN_H, SCREEN_W
from ..items import ITEMS, Loadout
from ..view.theme import GOLD, GREY, ORANGE, RED, WHITE
from .constants import CHARACTERS, _icon_font


class MenuRenderMixin:
    # ------------------------------------------------------------------ 行装 / 拾取
    @staticmethod
    def _wrap_text(text: str, font, max_w: int) -> list[str]:
        """按像素宽度折行。中文没有空格，只能逐字累加——够用就不要引第三方库。"""
        lines: list[str] = []
        cur = ""
        for ch in text:
            if ch == "\n":
                lines.append(cur)
                cur = ""
                continue
            if font.size(cur + ch)[0] > max_w and cur:
                lines.append(cur)
                cur = ch
            else:
                cur += ch
        if cur:
            lines.append(cur)
        return lines

    def _draw_item_icon(self, surf, item, x: int, y: int, size: int) -> None:
        """程序化图标：部位符号 + 稀有度色底。

        素材还没产出（`items.json` 的 icon 全为 null），先给一块有辨识度的色牌，
        比一排空框好读。素材到位后在这里换成贴图即可。
        """
        col = ITEMS.rarity_color(item.rarity)
        box = pygame.Rect(x, y, size, size)
        pygame.draw.rect(surf, (26, 22, 26), box)
        pygame.draw.rect(surf, col, box, 2)
        glyph = {"weapon": "刀", "head": "面", "waist": "腰", "drumstick": "槌"}.get(item.slot, "?")
        # 必须走仓库的中文字体：Font(None, ...) 的默认字体没有汉字字形，会渲染成方块。
        # 图标素材还没人画，程序化版本先顶着；真排到美术档期再说。
        f = _icon_font(max(10, int(size * 0.62)))
        ts = f.render(glyph, True, col)
        surf.blit(ts, (x + (size - ts.get_width()) // 2, y + (size - ts.get_height()) // 2))

    def _render_pickup_cards(self, s) -> None:
        """局内拾取卡片：右下角浮出，末段淡出。"""
        r = self.renderer
        w, h = 306, 66
        for i, c in enumerate(reversed(self.pickup_cards)):
            it = c["item"]
            a = 1.0 if c["t"] > 0.35 else max(0.0, c["t"] / 0.35)
            x = SCREEN_W - w - 26
            y = SCREEN_H - 118 - i * (h + 8)
            col = ITEMS.rarity_color(it.rarity)
            panel = pygame.Surface((w, h), pygame.SRCALPHA)
            pygame.draw.rect(panel, (16, 13, 14, int(228 * a)), panel.get_rect())
            pygame.draw.rect(panel, (*col, int(240 * a)), panel.get_rect(), 2)
            # 左侧稀有度色条，一眼分出素/彩/绝
            pygame.draw.rect(panel, (*col, int(240 * a)), pygame.Rect(0, 0, 5, h))
            s.blit(panel, (x, y))
            self._draw_item_icon(s, it, x + 12, y + 12, 42)
            f1 = r.font_m.render(it.name, True, col)
            f1.set_alpha(int(255 * a))
            s.blit(f1, (x + 64, y + 12))
            tag = f"{ITEMS.rarity_name(it.rarity)} · {ITEMS.slot_name(it.slot)}"
            f2 = r.font_s.render(tag, True, (205, 200, 190))
            f2.set_alpha(int(200 * a))
            s.blit(f2, (x + 64, y + 38))

    def _render_loadout_menu(self, s) -> None:
        """行装页：左四部位 / 中候选 / 右对比面板。"""
        from ..view.theme import DIM
        s.fill((8, 8, 10))
        mask = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        mask.fill((0, 0, 0, 215))
        s.blit(mask, (0, 0))
        r = self.renderer
        cx = SCREEN_W // 2
        title = r.font_l.render("行装", True, GOLD)
        s.blit(title, (cx - title.get_width() // 2, 22))

        slot = ITEMS_SLOTS[self.loadout_slot]
        cands = self._loadout_candidates()
        self.loadout_sel = min(self.loadout_sel, max(0, len(cands) - 1))
        pick = cands[self.loadout_sel] if cands else None
        cur = self.loadout.item_of(slot)

        # ---------------- 左：四个部位
        lx, ly, lw, lh = 44, 84, 286, 540
        pygame.draw.rect(s, (12, 11, 15), pygame.Rect(lx, ly, lw, lh))
        pygame.draw.rect(s, GOLD, pygame.Rect(lx, ly, lw, lh), 2)
        for i, sl in enumerate(ITEMS_SLOTS):
            y = ly + 16 + i * 128
            sel = i == self.loadout_slot
            box = pygame.Rect(lx + 14, y, lw - 28, 112)
            pygame.draw.rect(s, (22, 18, 26), box)
            pygame.draw.rect(s, GOLD if sel else DIM, box, 3 if sel else 1)
            lab = r.font_m.render(ITEMS.slot_name(sl), True, GOLD if sel else GREY)
            s.blit(lab, (box.x + 14, box.y + 10))
            eq = self.loadout.item_of(sl)
            if eq is not None:
                self._draw_item_icon(s, eq, box.x + 14, box.y + 42, 44)
                nm = r.font_s.render(eq.name, True, ITEMS.rarity_color(eq.rarity))
                s.blit(nm, (box.x + 68, box.y + 48))
                sub = r.font_s.render(ITEMS.rarity_name(eq.rarity), True, ITEMS.rarity_color(eq.rarity))
                s.blit(sub, (box.x + 68, box.y + 72))
            else:
                empty = r.font_s.render("空", True, GREY)
                s.blit(empty, (box.x + 14, box.y + 52))

        # ---------------- 中：该部位的候选
        mx, my, mw, mh = 344, 84, 392, 540
        pygame.draw.rect(s, (12, 11, 15), pygame.Rect(mx, my, mw, mh))
        pygame.draw.rect(s, GOLD, pygame.Rect(mx, my, mw, mh), 2)
        cap = r.font_m.render(f"{ITEMS.slot_name(slot)} · 已拥有 {len(cands) - 1} 件", True, GOLD)
        s.blit(cap, (mx + 16, my + 12))
        visible = 8
        start = max(0, min(self.loadout_sel - visible // 2, max(0, len(cands) - visible)))
        for i, it in enumerate(cands[start:start + visible]):
            idx = start + i
            y = my + 48 + i * 59
            box = pygame.Rect(mx + 12, y, mw - 24, 52)
            sel = idx == self.loadout_sel
            pygame.draw.rect(s, (24, 20, 26), box)
            if sel:
                pygame.draw.rect(s, GOLD, box, 2)
            if it is None:
                lab = r.font_m.render("— 卸下 —", True, GREY if not sel else WHITE)
                s.blit(lab, (box.x + 14, box.y + 14))
            else:
                col = ITEMS.rarity_color(it.rarity)
                self._draw_item_icon(s, it, box.x + 8, box.y + 8, 36)
                nm = r.font_m.render(it.name, True, col)
                s.blit(nm, (box.x + 54, box.y + 7))
                tag = f"{ITEMS.rarity_name(it.rarity)} · {ITEMS.slot_name(it.slot)}"
                tg = r.font_s.render(tag, True, GREY)
                s.blit(tg, (box.x + 54, box.y + 30))
                if cur is not None and cur.id == it.id:
                    on = r.font_s.render("已穿", True, GOLD)
                    s.blit(on, (box.right - on.get_width() - 12, box.y + 16))

        # ---------------- 右：对比面板
        # 选中「卸下」时没有候选可比，此时面板改显当前装备详情——
        # 否则整块右栏三分之一的屏幕只有两行灰字，纯浪费。
        rx, ry, rw, rh = 748, 84, 488, 540
        pygame.draw.rect(s, (12, 11, 15), pygame.Rect(rx, ry, rw, rh))
        pygame.draw.rect(s, GOLD, pygame.Rect(rx, ry, rw, rh), 2)
        cur_only = pick is None and cur is not None
        view = pick if pick is not None else cur
        cap2 = r.font_m.render("当前装备（选中候选可对比）" if cur_only else "对比 · 当前 → 候选",
                               True, GOLD)
        s.blit(cap2, (rx + 16, ry + 12))
        if view is None:
            tip = r.font_s.render("该部位尚未装备", True, GREY)
            s.blit(tip, (rx + 16, ry + 60))
            tip2 = r.font_s.render("↓ 选一件穿上", True, GREY)
            s.blit(tip2, (rx + 16, ry + 86))
        else:
            col = ITEMS.rarity_color(view.rarity)
            self._draw_item_icon(s, view, rx + 16, ry + 48, 48)
            nm = r.font_l.render(view.name, True, col)
            s.blit(nm, (rx + 76, ry + 50))
            tag = r.font_s.render(f"{ITEMS.rarity_name(view.rarity)} · {ITEMS.slot_name(view.slot)}",
                                  True, GREY)
            s.blit(tag, (rx + 76, ry + 82))
            y = ry + 118
            for ln in self._wrap_text(view.desc, r.font_s, rw - 40):
                ds = r.font_s.render(ln, True, (170, 165, 158))
                s.blit(ds, (rx + 16, y))
                y += 22
            y += 8
            pygame.draw.line(s, (70, 60, 46), (rx + 16, y), (rx + rw - 16, y), 1)
            y += 12
            # 词条逐条对比：金 = 提升，灰 = 下降（不用红绿，避免和股市语义混淆）
            stats_union: list[str] = []
            for src in (cur, view):
                if src is None:
                    continue
                for st in src.stats:
                    if st not in stats_union:
                        stats_union.append(st)
            if not stats_union:
                none = r.font_s.render("无词条", True, GREY)
                s.blit(none, (rx + 16, y))
                y += 24
            for st in stats_union:
                if cur_only:
                    row = f"{ITEMS.stat_label(st):<6} {ITEMS.format_stat(st, view.value_of(st))}"
                    rl = r.font_s.render(row, True, (200, 200, 205))
                else:
                    cv = cur.value_of(st) if cur is not None else 0.0
                    pv = view.value_of(st)
                    delta = pv - cv
                    color = GOLD if delta > 1e-9 else (GREY if delta < -1e-9 else (200, 200, 205))
                    arrow = "▲" if delta > 1e-9 else ("▼" if delta < -1e-9 else "＝")
                    row = (f"{ITEMS.stat_label(st):<6} "
                           f"{ITEMS.format_stat(st, cv)} → {ITEMS.format_stat(st, pv)}  "
                           f"{arrow}{ITEMS.format_stat(st, abs(delta))}")
                    rl = r.font_s.render(row, True, color)
                s.blit(rl, (rx + 16, y))
                y += 26
            y += 4
            # 特效
            pname = "—"
            if view.perk is not None:
                d = ITEMS.perk_defs.get(view.perk.id, {})
                pname = f"{d.get('name', view.perk.id)}：{d.get('desc', '')}"
            elif not cur_only and cur is not None and cur.perk is not None:
                pname = "（将失去当前特效）"
            pl = r.font_s.render("特效", True, GOLD)
            s.blit(pl, (rx + 16, y))
            y += 24
            for ln in self._wrap_text(pname, r.font_s, rw - 40):
                tx = r.font_s.render(ln, True, (230, 180, 70) if view.perk else (150, 145, 140))
                s.blit(tx, (rx + 16, y))
                y += 22

            # 全身汇总（把候选替换进去后的结果，这才是玩家真正关心的数字）
            if cur_only:
                st2 = self.loadout.stats(1.0)
                head_txt = "当前全身合计（含上限截断）"
            else:
                trial = Loadout(ITEMS, dict(self.loadout.equipped))
                trial.equip(view, slot)
                st2 = trial.stats(1.0)
                head_txt = "换装后全身合计（含上限截断）"
            y = ry + rh - 116
            pygame.draw.line(s, (70, 60, 46), (rx + 16, y - 10), (rx + rw - 16, y - 10), 1)
            hd = r.font_s.render(head_txt, True, GREY)
            s.blit(hd, (rx + 16, y))
            y += 24
            pairs = [("atk_pct", st2.atk_mult - 1.0), ("dr_pct", st2.dr),
                     ("speed_pct", st2.speed_mult - 1.0),
                     ("energy_gain_pct", st2.energy_gain_mult - 1.0),
                     ("graze_gain_pct", st2.graze_gain_mult - 1.0),
                     ("regen_pct", st2.regen_pct)]
            seg = (rw - 32) // 3
            for i, (st, v) in enumerate(pairs):
                px_ = rx + 16 + (i % 3) * seg
                py_ = y + (i // 3) * 22
                caps_hit = st in st2.capped
                txt = f"{ITEMS.stat_label(st)} {ITEMS.format_stat(st, v)}"
                if caps_hit:
                    txt += " 满"
                col2 = GOLD if caps_hit else (200, 200, 205)
                s.blit(r.font_s.render(txt, True, col2), (px_, py_))

        hint = r.font_s.render(
            "←→ 换部位     ↑↓ 选装备     回车 穿上 / 卸下     Esc 返回主菜单", True, GREY)
        s.blit(hint, (cx - hint.get_width() // 2, SCREEN_H - 34))

    def _render_level_menu(self, s) -> None:
        """关卡选择：数据来自 levels.json，新增关卡自动出现在此列表。"""
        from ..view.theme import DIM
        s.fill((8, 8, 10))
        mask = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        mask.fill((0, 0, 0, 215))
        s.blit(mask, (0, 0))
        cx = SCREEN_W // 2
        r = self.renderer
        title = r.font_l.render("选择关卡", True, GOLD)
        s.blit(title, (cx - title.get_width() // 2, int(SCREEN_H * 0.05)))

        px, py, pw, ph = 190, 110, 900, 480
        pygame.draw.rect(s, (12, 11, 15), pygame.Rect(px, py, pw, ph))
        pygame.draw.rect(s, GOLD, pygame.Rect(px, py, pw, ph), 2)
        levels = DATA.levels
        if not levels:
            msg = r.font_m.render("暂无关卡数据", True, GREY)
            s.blit(msg, (cx - msg.get_width() // 2, py + 180))
        for i, spec in enumerate(levels):
            y = py + 50 + i * 88
            sel = i == self.level_menu_index
            box = pygame.Rect(px + 30, y, pw - 60, 74)
            pygame.draw.rect(s, (22, 18, 26), box)
            pygame.draw.rect(s, GOLD if sel else DIM, box, 3 if sel else 1)
            idt = r.font_s.render(spec.get("id", ""), True, GOLD if sel else GREY)
            s.blit(idt, (box.x + 18, box.y + 8))
            nm = r.font_l.render(spec.get("name", ""), True, WHITE if sel else GREY)
            s.blit(nm, (box.x + 18, box.y + 30))
            best = run_records.best_for_level(self.record_rows, str(spec.get("id", "")))
            if best:
                bt = r.font_s.render("最佳 " + run_records.fmt_duration(best["duration_s"]),
                                     True, run_records.BLUE)
            else:
                bt = r.font_s.render("暂无通关记录", True, RED)
            s.blit(bt, (box.right - bt.get_width() - 20, box.y + 26))
            if not spec.get("unlocked", True):
                lk = r.font_s.render("未解锁", True, RED)
                s.blit(lk, (box.right - lk.get_width() - 20, box.y + 8))

        hint = r.font_s.render("↑↓ 选择     回车 开始该关     Esc 返回主菜单", True, GREY)
        s.blit(hint, (cx - hint.get_width() // 2, SCREEN_H - 48))

    def _render_records_menu(self, s) -> None:
        """记录榜：左侧历史记录（通关蓝/未通关红），右侧金银铜排行榜与个人前三。

        分「净装 / 携装」两个 tab：净装是不带任何装备的成绩，才具备横向可比性；
        携装是全量（含净装）。默认停在净装——这条是 §4.6 定死的。
        """
        s.fill((8, 8, 10))
        mask = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        mask.fill((0, 0, 0, 215))
        s.blit(mask, (0, 0))
        cx = SCREEN_W // 2
        r = self.renderer
        title = r.font_l.render("记录榜 · 排行榜", True, GOLD)
        s.blit(title, (cx - title.get_width() // 2, int(SCREEN_H * 0.035)))

        # tab 按钮：净装 / 携装（左边距与下方记录面板对齐）
        tabs = (("solo", "净装"), ("gear", "携装（含净装）"))
        tx = 70
        for key, label in tabs:
            on = self.records_tab == key
            f = r.font_m.render(label, True, GOLD if on else GREY)
            box = pygame.Rect(tx - 10, 62, f.get_width() + 20, 30)
            if on:
                pygame.draw.rect(s, (34, 26, 16), box)
                pygame.draw.rect(s, GOLD, box, 2)
            s.blit(f, (tx, 68))
            tx = box.right + 14
        note = r.font_s.render("←→ 切换   「净装」= 空装备栏，「携装」= 全量", True, GREY)
        s.blit(note, (cx - note.get_width() // 2 + 120, 74))

        # 左：历史游玩记录
        lx, ly, lw, lh = 60, 104, 760, 546
        pygame.draw.rect(s, (12, 11, 15), pygame.Rect(lx, ly, lw, lh))
        pygame.draw.rect(s, GOLD, pygame.Rect(lx, ly, lw, lh), 2)
        cap = r.font_m.render("游玩记录（通关蓝色 / 未通关红色）", True, GOLD)
        s.blit(cap, (lx + 20, ly + 14))
        head = r.font_s.render("日期        开局      结束      耗时      结果", True, GREY)
        s.blit(head, (lx + 20, ly + 48))
        rows = self._records_in_tab()
        visible = 9
        self.records_scroll = min(max(0, len(rows) - visible), self.records_scroll)
        for i, row in enumerate(rows[self.records_scroll:self.records_scroll + visible]):
            y = ly + 78 + i * 48
            color = run_records.BLUE if row.get("cleared") else run_records.RED
            level = str(row.get("level_id", ""))
            rank = None
            cleared_rows = run_records.completed(rows, level)
            for j, c in enumerate(cleared_rows, 1):
                if c.get("start_iso") == row.get("start_iso") and c.get("end_iso") == row.get("end_iso"):
                    rank = j
                    break
            md = run_records.medal(rank)
            txt = (f"{row.get('date', ''):<11} {row.get('start_time', ''):<8} "
                   f"{row.get('end_time', ''):<8} {float(row.get('duration_s', 0)):>6.2f}s  "
                   f"{'通关' if row.get('cleared') else '未通关'}")
            lab = r.font_s.render(txt, True, color)
            s.blit(lab, (lx + 20, y))
            if run_records.is_geared(row):
                gtag = r.font_s.render("携装", True, ORANGE)
                s.blit(gtag, (lx + lw - 104, y))
            if md:
                # 奖牌只在行尾用彩色小签出现一次，正文里不再重复「银牌」两个字
                tag = r.font_s.render(md + "牌", True, run_records.medal_color(rank))
                s.blit(tag, (lx + lw - 56, y))
        if not rows:
            empty = r.font_m.render("暂无记录" + ("，先打一局净装吧" if self.records_tab == "solo"
                                                else "，完成一局后自动写入"), True, GREY)
            s.blit(empty, (lx + 180, ly + 220))
        if len(rows) > visible:
            pg = r.font_s.render(f"↑↓ 滚动  {self.records_scroll + 1}-{min(len(rows), self.records_scroll + visible)} / {len(rows)}",
                                 True, GREY)
            s.blit(pg, (lx + 20, ly + lh - 34))

        # 右：本关排行榜 + 个人前三快
        rx, ry, rw, rh = 845, 104, 375, 546
        pygame.draw.rect(s, (12, 11, 15), pygame.Rect(rx, ry, rw, rh))
        pygame.draw.rect(s, GOLD, pygame.Rect(rx, ry, rw, rh), 2)
        level_id = str(self.level_spec.get("id", "M0-1"))
        tab_name = "净装榜" if self.records_tab == "solo" else "携装榜"
        cap2 = r.font_m.render(f"{tab_name} · {level_id}", True, GOLD)
        s.blit(cap2, (rx + 18, ry + 14))
        top = run_records.completed(rows, level_id, self.records_tab)[:3]
        if top:
            for i, row in enumerate(top):
                y = ry + 58 + i * 46
                md = run_records.medal(i + 1)
                lab = r.font_m.render(f"{md}牌  {float(row['duration_s']):.2f}s", True,
                                      run_records.medal_color(i + 1))
                s.blit(lab, (rx + 30, y))
                sub = r.font_s.render(f"{row.get('date', '')} {row.get('start_time', '')}", True, GREY)
                s.blit(sub, (rx + 190, y + 6))
        else:
            none = r.font_s.render("暂无通关成绩", True, GREY)
            s.blit(none, (rx + 30, ry + 70))
        sep_y = ry + 238
        pygame.draw.line(s, (70, 60, 46), (rx + 18, sep_y), (rx + rw - 18, sep_y), 2)
        cap3 = r.font_m.render("个人最快 / 第二 / 第三", True, GOLD)
        s.blit(cap3, (rx + 18, sep_y + 14))
        best = run_records.personal_best(rows, level_id, tab=self.records_tab)
        if best:
            for i, row in enumerate(best):
                y = sep_y + 56 + i * 46
                lab = r.font_m.render(f"{run_records.medal(i + 1)}牌  {float(row['duration_s']):.2f}s",
                                      True, run_records.medal_color(i + 1))
                s.blit(lab, (rx + 30, y))
        else:
            none = r.font_s.render("暂无个人通关记录", True, GREY)
            s.blit(none, (rx + 30, sep_y + 60))
        # 携装榜额外提示：这里比的是「谁堆得更好」，不是纯手法
        foot = ("携装榜含装备词条收益，不能与净装榜横向对比" if self.records_tab == "gear"
                else "净装榜锁死空装备栏——这一栏才比的是手法")
        ft = r.font_s.render(foot, True, GREY)
        s.blit(ft, (rx + 18, ry + rh - 30))

        hint = r.font_s.render("↑↓ 滚动记录   ←→ 切净装/携装   回车 / Esc 返回主菜单   关闭窗口才退出游戏",
                               True, GREY)
        s.blit(hint, (cx - hint.get_width() // 2, SCREEN_H - 26))

    def _render_char_menu(self, s) -> None:
        """渲染「选择角色」子界面：横向卡片式选角。"""
        from ..view.theme import GOLD, WHITE, GREY, RED, DIM
        # 先清屏（避免与前一帧画面叠加）
        s.fill((8, 8, 10))
        # 半透明遮罩
        mask = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        mask.fill((0, 0, 0, 215))
        s.blit(mask, (0, 0))

        cx = SCREEN_W // 2
        r = self.renderer
        title = r.font_l.render("选择角色", True, GOLD)
        s.blit(title, (cx - title.get_width() // 2, int(SCREEN_H * 0.06)))

        ch = CHARACTERS[self.char_index]
        locked = ch["locked"]

        # 左右箭头（多角色时显示）
        n = len(CHARACTERS)
        if n > 1:
            la = r.font_xl.render("<", True, GOLD if self.char_index > 0 else DIM)
            s.blit(la, (cx - 380, int(SCREEN_H * 0.46)))
            ra = r.font_xl.render(">", True, GOLD if self.char_index < n - 1 else DIM)
            s.blit(ra, (cx + 340, int(SCREEN_H * 0.46)))

        # 立绘卡片（中间）
        card_w, card_h = 320, 400
        card_x, card_y = cx - card_w // 2, int(SCREEN_H * 0.18)
        pygame.draw.rect(s, (16, 14, 18), pygame.Rect(card_x, card_y, card_w, card_h))
        border = GOLD if ch["id"] == self.selected_char_id else DIM
        pygame.draw.rect(s, border, pygame.Rect(card_x, card_y, card_w, card_h), 3)

        # 立绘：用角色素材，居中放大
        portrait = self.renderer.assets.player(ch["portrait"], 0)
        if portrait is not None:
            ph = 320
            pw = int(portrait.get_width() * ph / max(1, portrait.get_height()))
            portrait = self.renderer.assets.scaled(portrait, pw, ph)
            if locked:
                portrait = self.renderer.assets.tinted(portrait, (20, 20, 20))
            s.blit(portrait, (cx - pw // 2, card_y + card_h - ph - 14))

        # 选中标记
        if ch["id"] == self.selected_char_id and not locked:
            sel = r.font_s.render("● 已选择", True, GOLD)
            s.blit(sel, (cx - sel.get_width() // 2, card_y - 30))

        # 名称 / 称号 / 描述（卡片下方，紧凑排列）
        name_col = WHITE if not locked else GREY
        info_y = card_y + card_h + 22
        nm = r.font_l.render(ch["name"], True, name_col)
        s.blit(nm, (cx - nm.get_width() // 2, info_y))
        tt = r.font_s.render(ch["title"], True, GOLD)
        s.blit(tt, (cx - tt.get_width() // 2, info_y + 40))
        desc = r.font_m.render(ch["desc"] if not locked else "（未解锁）", True, GREY)
        s.blit(desc, (cx - desc.get_width() // 2, info_y + 70))

        # 底部提示
        if n > 1:
            hint = r.font_s.render("< > 切换     回车 确认     Esc 返回", True, GREY)
        else:
            hint = r.font_s.render("回车 确认     Esc 返回（当前仅一名角色，后续将陆续登场）", True, GREY)
        s.blit(hint, (cx - hint.get_width() // 2, SCREEN_H - 44))

    def _render_help_menu(self, s) -> None:
        """渲染「操作说明」子界面：覆盖在主菜单之上，键帽示意图 + 文字说明。"""
        from ..view.theme import GOLD, WHITE, GREY
        # 先清屏
        s.fill((8, 8, 10))
        # 半透明遮罩
        mask = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        mask.fill((0, 0, 0, 215))
        s.blit(mask, (0, 0))

        cx = SCREEN_W // 2
        r = self.renderer
        title = r.font_l.render("操作说明", True, GOLD)
        s.blit(title, (cx - title.get_width() // 2, int(SCREEN_H * 0.05)))
        slogan = r.font_s.render("鼓声就是唯一的节拍器：听大鼓重拍出槌，画面不再显示判定圈或拍点", True, GOLD)
        s.blit(slogan, (cx - slogan.get_width() // 2, int(SCREEN_H * 0.05) + 40))

        # 面板背景（半透明深色卡片）
        panel = pygame.Surface((960, 500), pygame.SRCALPHA)
        panel.fill((10, 10, 14, 200))
        px, py = cx - 480, int(SCREEN_H * 0.15)
        s.blit(panel, (px, py))
        pygame.draw.rect(s, GOLD, pygame.Rect(px, py, 960, 500), 2)

        # 两列布局：左列「移动+战斗」，右列「快捷键」
        col_l = px + 30
        col_r = px + 500

        def key_line(keys: list[str], desc: str, x: int, y: int) -> None:
            r.draw_key_row(s, keys, x, y, gap=8)
            t = r.font_m.render(desc, True, WHITE)
            s.blit(t, (x + 240, y + 8))

        def section(label: str, x: int, y: int) -> None:
            t = r.font_m.render(label, True, GOLD)
            s.blit(t, (x, y))

        # 左列
        y = py + 24
        section("【移动与动作】", col_l, y)
        y += 38
        key_line(["A", "D"], "左右移动", col_l, y)
        y += 48
        key_line(["空格"], "跳跃", col_l, y)
        y += 48
        key_line(["L"], "抢步（冲刺）", col_l, y)
        y += 48
        key_line(["S", "+", "J"], "蹲姿挥槌（击飞小怪）", col_l, y)
        y += 54
        section("【战斗与合拍】", col_l, y)
        y += 38
        key_line(["J"], "攻击（合拍）", col_l, y)
        y += 48
        key_line(["F"], "满堂彩", col_l, y)

        # 右列
        y = py + 24
        section("【快捷键】", col_r, y)
        y += 38
        key_line(["P"], "暂停", col_r, y)
        y += 48
        key_line(["R"], "重开", col_r, y)
        y += 48
        key_line(["1", "2", "3", "4"], "切换板式", col_r, y)
        y += 54
        section("【调试】", col_r, y)
        y += 38
        key_line(["F1"], "运行诊断", col_r, y)
        y += 48
        key_line(["F2"], "手感参数", col_r, y)

        # 底部返回提示（面板外）
        t2 = r.font_s.render("按 Esc 或 回车 返回", True, GREY)
        s.blit(t2, (cx - t2.get_width() // 2, SCREEN_H - 40))
