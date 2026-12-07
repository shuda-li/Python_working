#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给 docx 的「生成式大语言模型使用情况」章节中的 {提示词：…} 片段加黄色底纹。

按字符边界判断是否落在花括号内：整段在括号内的 run 直接加底纹；
跨越边界的 run 就地切成「前 / 内 / 后」三个 run，只给「内」加底纹。
文字内容不改，其余文档部件原样复制。
"""
from __future__ import annotations

import re
import sys
import zipfile

AFTER_HL = {"u", "effect", "bdr", "shd", "fitText", "vertAlign", "rtl", "cs",
            "em", "lang", "eastAsianLayout", "specVanish", "oMath"}
HL = '<w:highlight w:val="yellow"/>'


def add_highlight(run: str) -> str:
    """把 w:highlight 插到 rPr 中符合 OOXML 顺序的位置。"""
    m = re.search(r"<w:rPr>(.*?)</w:rPr>", run, re.S)
    if not m:
        return re.sub(r"(<w:r\b[^>]*>)", r"\1<w:rPr>" + HL + "</w:rPr>", run, count=1)
    inner = m.group(1)
    pos = None
    for t in re.finditer(r"<w:([A-Za-z]+)[\s/>]", inner):
        if t.group(1) in AFTER_HL:
            pos = t.start()
            break
    new_inner = inner + HL if pos is None else inner[:pos] + HL + inner[pos:]
    return run[:m.start(1)] + new_inner + run[m.end(1):]


def split_run(run: str, text: str, flags: list[bool]) -> str:
    """按 flags 把 run 切成若干段（同名格式），返回拼接后的 run 序列。"""
    tm = re.search(r"<w:t(\s[^>]*)?>(.*?)</w:t>", run, re.S)
    if tm is None:
        return run
    attrs = tm.group(1) or ""
    groups, cur, cflag = [], "", flags[0]
    for ch, f in zip(text, flags):
        if f != cflag:
            groups.append((cflag, cur))
            cur, cflag = "", f
        cur += ch
    groups.append((cflag, cur))
    out = []
    for f, seg in groups:
        if not seg:
            continue
        piece = run[:tm.start(2)] + seg + run[tm.end(2):]
        out.append(add_highlight(piece) if f else piece)
    return "".join(out)


def process_paragraph(par: str) -> str:
    runs = list(re.finditer(r"<w:r\b.*?</w:r>", par, re.S))
    if not runs:
        return par
    texts = ["".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", r.group(0), re.S)) for r in runs]
    if not any("{" in t or "}" in t for t in texts):
        return par

    depth, flags_per_run = 0, []
    for t in texts:
        fl = []
        for ch in t:
            if ch == "{":
                depth += 1
                fl.append(True)
            elif ch == "}":
                fl.append(True)
                depth = max(0, depth - 1)
            else:
                fl.append(depth > 0)
        flags_per_run.append(fl)

    if not any(any(f) for f in flags_per_run):
        return par

    out, last = [], 0
    for r, text, fl in zip(runs, texts, flags_per_run):
        if not any(fl):
            continue
        out.append(par[last:r.start()])
        body = r.group(0)
        out.append(add_highlight(body) if all(fl) else split_run(body, text, fl))
        last = r.end()
    out.append(par[last:])
    return "".join(out)


def main(src: str, dst: str) -> int:
    with zipfile.ZipFile(src) as z:
        items = [(i, z.read(i.filename)) for i in z.infolist()]
    xml = dict((i.filename, d) for i, d in items)["word/document.xml"].decode("utf8")

    blocks = list(re.finditer(r"<w:p\b.*?</w:p>", xml, re.S))
    start = None
    for n, b in enumerate(blocks):
        if re.sub(r"<[^>]+>", "", b.group(0)).strip().startswith("八、生成式"):
            start = n
            break
    if start is None:
        print("ERROR: 未找到第八章标题", file=sys.stderr)
        return 2

    changed, new_xml, last = 0, [], 0
    for b in blocks[start:]:
        par = b.group(0)
        new_par = process_paragraph(par)
        changed += new_par != par
        new_xml.append(xml[last:b.start()])
        new_xml.append(new_par)
        last = b.end()
    new_xml.append(xml[last:])
    xml = "".join(new_xml)

    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as out:
        for info, data in items:
            if info.filename == "word/document.xml":
                data = xml.encode("utf8")
            zi = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            zi.compress_type = info.compress_type
            zi.external_attr = info.external_attr
            out.writestr(zi, data)

    print(f"段落改动 {changed} 个，底纹注入 {xml.count(HL)} 处 -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
