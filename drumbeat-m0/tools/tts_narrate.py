#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用系统 SAPI 把讲解稿合成 wav（离线、不联网）。

只依赖 `pywin32`（`win32com.client`）。游戏用的 .venv 里没有这个包，
所以 `report_video.py` 会用系统 Python 来调用本脚本。

用法：
    python tools/tts_narrate.py <narration.json> <输出目录>
narration.json 形如 {"01_title": "文字…", "02_arch": "…"}；
每段生成 <输出目录>/<key>.wav，并把时长打印成 JSON 供调用方读。
"""
from __future__ import annotations

import json
import os
import sys
import wave

VOICE_INDEX = 0          # 0 = Microsoft Huihui（中文）


def synth(text: str, path: str, rate: int = 1) -> float:
    import win32com.client as win32

    voice = win32.Dispatch("SAPI.SpVoice")
    voices = voice.GetVoices()
    if voices.Count > VOICE_INDEX:
        voice.Voice = voices.Item(VOICE_INDEX)
    voice.Rate = rate
    stream = win32.Dispatch("SAPI.SpFileStream")
    stream.Open(path, 3)                      # 3 = SSFMCreateForWrite
    voice.AudioOutputStream = stream
    voice.Speak(text)
    stream.Close()
    with wave.open(path, "rb") as fh:
        return fh.getnframes() / float(fh.getframerate())


def main() -> int:
    if len(sys.argv) < 3:
        print("用法: tts_narrate.py <narration.json> <outdir>", file=sys.stderr)
        return 2
    src, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    with open(src, encoding="utf-8") as fh:
        lines = json.load(fh)
    result = {}
    for key, text in lines.items():
        path = os.path.join(outdir, key + ".wav")
        result[key] = round(synth(text, path), 2)
        print(f"{key}: {result[key]}s", file=sys.stderr)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
