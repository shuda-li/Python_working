#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 Markdown 里的 ```mermaid 代码块渲染成 PNG（报告用，避免手工截图）。

渲染走 mermaid.ink 的公开接口：把图的源码 base64 后拼进 URL，取回 PNG。
之所以不用 mermaid-cli：本机没装 mmdc，而报告只需要几张静态图。

用法（在仓库根目录）：
    .venv/Scripts/python.exe tools/docsbuild/render_uml.py docs/汇报/report_final.md docs/汇报/figs

输出文件名按出现顺序：mermaid_1.png、mermaid_2.png …
"""
from __future__ import annotations

import base64
import json
import os
import re
import sys
import urllib.parse
import urllib.request

API = "https://mermaid.ink/img/"


def blocks(md: str) -> list[str]:
    """取出所有 ```mermaid 代码块的源码。"""
    return re.findall(r"```mermaid\s*\n(.*?)```", md, re.S)


def flatten_png(data: bytes) -> bytes:
    """把带透明通道的 PNG 压到白底。

    为什么要这一步：mermaid 出的图若带 alpha，Word 转 PDF 时透明区会被
    「半透明叠字」处理成彩色条纹，打印出来是一块花斑。统一压白底可避免。
    """
    import io

    from PIL import Image

    im = Image.open(io.BytesIO(data))
    if im.mode not in ("RGBA", "LA"):
        return data
    im = im.convert("RGBA")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    bg.paste(im, mask=im.split()[-1])
    out = io.BytesIO()
    bg.save(out, format="PNG", optimize=True)
    return out.getvalue()


def render(code: str, out_path: str, scale: int = 2) -> bool:
    src = code.strip()
    # 注：试过用 init 指令给时序图放大字号，mermaid.ink 并不生效（返回图尺寸完全不变），
    # 所以不再注入。时序图参与者多、横向铺开，缩到 450pt 版心后字偏小但可读，
    # 需要更清楚时在报告里改用两张图或横排页，而不是调这里的参数。
    payload = json.dumps({"code": src, "mermaid": {"theme": "neutral"}})
    b64 = base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii")
    url = API + b64 + "?" + urllib.parse.urlencode({"bgColor": "FFFFFF", "type": "png"})
    req = urllib.request.Request(url, headers={"User-Agent": "drumbeat-report/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
    except Exception as exc:                                   # pragma: no cover
        print(f"[fail] {os.path.basename(out_path)}: {exc}")
        return False
    if not data.startswith(b"\x89PNG"):
        print(f"[fail] {os.path.basename(out_path)}: 返回的不是 PNG（{len(data)} 字节）")
        return False
    data = flatten_png(data)
    with open(out_path, "wb") as fh:
        fh.write(data)
    print(f"[ok] {out_path}  {len(data) // 1024}KB")
    return True


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    md_path, out_dir = sys.argv[1], sys.argv[2]
    srcs = blocks(open(md_path, encoding="utf-8").read())
    if not srcs:
        print("没找到 mermaid 代码块")
        return 1
    os.makedirs(out_dir, exist_ok=True)
    ok = 0
    for i, code in enumerate(srcs, 1):
        ok += render(code, os.path.join(out_dir, f"mermaid_{i}.png"))
    print(f"完成 {ok}/{len(srcs)}")
    return 0 if ok == len(srcs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
