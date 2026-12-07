#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 Word COM 把 docx 导出为 PDF（离线、不联网）。

用法：python tools/docsbuild/docx2pdf.py <in.docx> <out.pdf>
"""
from __future__ import annotations

import os
import sys

WD_EXPORT_FORMAT_PDF = 17


def main() -> int:
    if len(sys.argv) < 3:
        print("用法: docx2pdf.py <in.docx> <out.pdf>", file=sys.stderr)
        return 2
    src = os.path.abspath(sys.argv[1])
    dst = os.path.abspath(sys.argv[2])
    import win32com.client as win32

    word = win32.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    doc = None
    try:
        doc = word.Documents.Open(src, ReadOnly=False, AddToRecentFiles=False)
        doc.ExportAsFixedFormat(dst, WD_EXPORT_FORMAT_PDF)
        pages = doc.ComputeStatistics(2)          # 2 = wdStatisticPages
        words = doc.ComputeStatistics(0)          # 0 = wdStatisticWords
        print(f"pages={pages} words={words} -> {dst}")
    finally:
        if doc is not None:
            doc.Close(SaveChanges=0)
        word.Quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
