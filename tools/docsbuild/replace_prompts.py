#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""替换第八章里 {提示词：…} 的内容，保留其黄色底纹与原有段落格式。

按旧提示词里的关键字定位，逐段替换花括号区间：区间内合并成一个新 run
（沿用第一个被覆盖 run 的 rPr，并保证带 w:highlight），区间外的文字原样保留。
"""
from __future__ import annotations

import re
import sys
import zipfile

AFTER_HL = {"u", "effect", "bdr", "shd", "fitText", "vertAlign", "rtl", "cs",
            "em", "lang", "eastAsianLayout", "specVanish", "oMath"}
HL = '<w:highlight w:val="yellow"/>'

NEW = {
    "阅读我发送的信息": (
        "提示词：这是我的课程项目（附《2026课程项目报告要求.pdf》与我的手势输入方案草案）。"
        "先不要写代码，按三步回答：(1) 从课程评分点反推，列出本项目必须实现的功能需求与可演示边界；"
        "(2) 诊断现有方案的架构问题，重点判断输入承接、判定逻辑、渲染三者是否耦合，改一处会牵连几处；"
        "(3) 现有动作表偏多，给出可裁剪清单并说明依据。凡涉及玩法取舍、动作数量、实现成本的决策不要替我决定，"
        "列成待拍板问题给我，每条附建议与理由。"
    ),
    "mapping.py": (
        "提示词：进入 Stage 1，把判定逻辑从渲染中剥离，行为不变。约束：(1) 新建 Presenter 层，规则从现有 "
        "mapping.py 迁出，按静态手型、横甩、上挥拆成三个只做一件事的识别器，冲突统一交给仲裁器裁决；"
        "(2) 这是纯搬运，允许调整模块边界，不允许顺手改阈值、判定条件或时序；(3) 验收标准：用现有三份采集日志"
        "做离线回放，迁移前后每个动作的通过条数与拒绝条数必须完全一致，出现差异先解释原因、由我决定是否接受；"
        "(4) 不新增第三方依赖，不改界面。完成后给差异清单：动了哪些文件、哪些属搬运、哪些不得不改及原因。"
    ),
    "stage2": (
        "提示词：继续 Stage 2，把手势输入从 UDP 中转收敛到进程内。约束：(1) 定义 HandSource 契约，只暴露 "
        "start / stop / poll，键盘源、几何源、预训练源都实现它，上层只依赖接口、不得反向查询具体源；"
        "(2) 旧方案整体归档保留而非删除，保证可回溯；(3) 同样以离线回放做等价性验证，通过数不得下降；"
        "(4) 全程只做本地提交，不 push、不改远端分支、不发 PR。"
    ),
    "主后端": (
        "提示词：Stage 3，更换主后端，要求把代价讲清楚。(1) 主路径改为 MediaPipe Gesture Recognizer，"
        "原有几何判据降级为对照与回退后端，两套后端要能在同一进队时刻切换对比；(2) 拍手与横甩不要交给分类器，"
        "分类器给不出「何时开始甩」这类时序信息，仍由 Presenter 层用关键点时序计算；(3) 明确降级与回退条件："
        "什么情况下自动回退、回退后哪些动作失效或退化；(4) 用同一段采集数据跑两套后端，输出逐动作命中差异表，"
        "不要只报总体准确率。"
    ),
    "突进应该": (
        "提示词：突进判据定错了：现在要双手同时动作才触发，实际应是单手突然朝一个方向大幅位移就算该侧突进，"
        "右手向右大幅移动即右突进。请改判据，并守住两条不变量：攻击与走位不互斥，出招期间仍可走位。"
        "改完用真实采集回放分别统计命中与误触发，给出改前改后对比，说明放宽判据后误报是否显著上升。"
    ),
    "握拳持续行走": (
        "提示词：现有手感有四个问题，请先逐条定位是判定问题还是数据流问题，不要一律调阈值：(1) 握拳持续行走"
        "要接近键盘按住 D 的连续感，不能一顿一顿；(2) 拍手识别率过低，若确认根因是合掌瞬间丢手而非阈值，"
        "就换一个更稳定的等效动作；(3) 上挥跳跃时同一只手的横甩要能同时触发突进，两个动作不能互相吞掉；"
        "(4) 跳跃中也要能出招，否则打不到悬浮敌人。每条改完附回放数据：命中率变化、是否引入新的误触发；"
        "禁止为了指标好看而把判据放宽到误报明显增多。"
    ),
    "阅读课程要求": (
        "提示词：按课程要求组织技术报告，正文约 1000 字。硬性要求：不贴代码，关键实现只作文字说明；"
        "系统设计必须用 UML（类图与时序图）说明模块边界、依赖方向与解耦方式；核心功能配运行截图，"
        "图注写清这张图证明了什么，不要只写「效果展示」；单独一节披露大模型使用情况，按阶段列出提示词并在原文标注。"
        "所有数字与结论必须来自项目内的真实回放或测试输出，不得估计、不得编造。"
    ),
}


def esc(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def get_rpr(run: str) -> str:
    m = re.search(r"<w:rPr>.*?</w:rPr>", run, re.S)
    return m.group(0) if m else ""


def with_hl(rpr: str) -> str:
    if HL in rpr:
        return rpr
    if not rpr:
        return "<w:rPr>" + HL + "</w:rPr>"
    inner = rpr[len("<w:rPr>"):-len("</w:rPr>")]
    pos = None
    for t in re.finditer(r"<w:([A-Za-z]+)[\s/>]", inner):
        if t.group(1) in AFTER_HL:
            pos = t.start()
            break
    new_inner = inner + HL if pos is None else inner[:pos] + HL + inner[pos:]
    return "<w:rPr>" + new_inner + "</w:rPr>"


def make_run(rpr: str, text: str) -> str:
    return "<w:r>" + rpr + '<w:t xml:space="preserve">' + esc(text) + "</w:t></w:r>"


def replace_in_paragraph(par: str, new_text: str) -> tuple[str, bool]:
    runs = list(re.finditer(r"<w:r\b.*?</w:r>", par, re.S))
    if not runs:
        return par, False
    texts = ["".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", r.group(0), re.S)) for r in runs]
    whole = "".join(texts)
    s = whole.find("{")
    e = whole.find("}", s) + 1
    if s < 0 or e <= 0:
        return par, False

    bounds, pos = [], 0
    for t in texts:
        bounds.append((pos, pos + len(t)))
        pos += len(t)

    first_rpr, last_rpr = None, None
    prefix, suffix = "", ""
    for r, (a, b), t in zip(runs, bounds, texts):
        if b <= s or a >= e:            # 完全在区间外
            continue
        if a <= s:
            prefix = t[: s - a]
            first_rpr = get_rpr(r.group(0))
        if b >= e:
            suffix = t[e - a:]
            last_rpr = get_rpr(r.group(0))
    if first_rpr is None:
        return par, False
    last_rpr = last_rpr if last_rpr is not None else first_rpr

    # 区间前：原始 XML 到第一个被覆盖 run 之前
    out = []
    first_hit = next(r for r, (a, b) in zip(runs, bounds) if not (b <= s or a >= e))
    last_hit = next(r for r, (a, b) in list(zip(runs, bounds))[::-1] if not (b <= s or a >= e))

    out.append(par[:first_hit.start()])
    if prefix:
        out.append(make_run(first_rpr, prefix))
    out.append(make_run(with_hl(first_rpr), "{" + new_text + "}"))
    if suffix:
        out.append(make_run(last_rpr, suffix))
    out.append(par[last_hit.end():])
    return "".join(out), True


def main(src: str, dst: str) -> int:
    with zipfile.ZipFile(src) as z:
        items = [(i, z.read(i.filename)) for i in z.infolist()]
    xml = dict((i.filename, d) for i, d in items)["word/document.xml"].decode("utf8")

    blocks = list(re.finditer(r"<w:p\b.*?</w:p>", xml, re.S))
    start = next(n for n, b in enumerate(blocks)
                 if re.sub(r"<[^>]+>", "", b.group(0)).strip().startswith("八、生成式"))

    done, out, last = [], [], 0
    for b in blocks[start:]:
        par = b.group(0)
        plain = re.sub(r"<[^>]+>", "", par)
        new_par, hit = par, False
        if "{" in plain:
            for key, new_text in NEW.items():
                if key in plain and key not in done:
                    new_par, hit = replace_in_paragraph(par, new_text)
                    if hit:
                        done.append(key)
                    break
        out.append(xml[last:b.start()])
        out.append(new_par)
        last = b.end()
        if hit:
            print(f"  替换：{done[-1]}")
    out.append(xml[last:])
    xml = "".join(out)

    if len(done) != len(NEW):
        print(f"WARN: 仅替换 {len(done)}/{len(NEW)} 处：{done}", file=sys.stderr)

    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for info, data in items:
            if info.filename == "word/document.xml":
                data = xml.encode("utf8")
            zi = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            zi.compress_type = info.compress_type
            zi.external_attr = info.external_attr
            z.writestr(zi, data)
    print(f"完成 {len(done)}/{len(NEW)} 处 -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
