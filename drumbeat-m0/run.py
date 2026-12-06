"""《踏鼓 / Project Drumbeat》M0 原型可执行入口。

开发运行：python run.py
打包运行：PyInstaller 以本文件为入口生成单文件 exe。
"""
from __future__ import annotations

import os
import sys
import traceback


def _app_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def _report(msg: str) -> None:
    try:
        with open(os.path.join(_app_dir(), "crash.log"), "w", encoding="utf-8") as f:
            f.write(msg)
    except Exception:
        pass
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(0, msg[-1800:], "踏鼓 M0 启动失败", 0x10)
    except Exception:
        pass


def main() -> int:
    try:
        import argparse
        ap = argparse.ArgumentParser(description="踏鼓 M0 原型")
        ap.add_argument("--pose", action="store_true",
                        help="启用摄像头手势控制（进程内输入层，需 mediapipe / opencv）")
        # 旧参数保留为兼容别名：手势已从「外部进程 + UDP 桥」迁到进程内输入层，
        # 端口与延迟补偿都不再适用（延迟由 service 按事件时刻反算音频时钟吸收）。
        ap.add_argument("--gesture", action="store_true",
                        help="[已废弃] 等价于 --pose")
        ap.add_argument("--gesture-port", type=int, default=None,
                        help="[已废弃] UDP 手势桥已移除，该参数被忽略")
        ap.add_argument("--gesture-latency-ms", type=float, default=None,
                        help="[已废弃] 延迟补偿改由手势层自动吸收，该参数被忽略")
        args = ap.parse_args()
        if args.gesture_port is not None or args.gesture_latency_ms is not None:
            print("[warn] --gesture-port / --gesture-latency-ms 已废弃并被忽略："
                  "手势已改为进程内输入层，不再走 UDP。")
        if args.gesture and not args.pose:
            print("[warn] --gesture 已废弃，请改用 --pose。")
        if (args.pose or args.gesture) and "--pose" not in sys.argv:
            # app.main() 通过 sys.argv 判定是否起手势层，这里补齐别名。
            sys.argv.append("--pose")
        from drumbeat.app import main as app_main
        return app_main()
    except Exception:
        _report(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())