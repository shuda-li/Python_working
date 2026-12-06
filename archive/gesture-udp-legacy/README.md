# 归档：外部进程 + UDP 手势方案

> 归档日期：2026-12-06。**本目录的代码不再参与游戏运行**，仅作为课程交付物与历史实现保留。

## 为什么归档

手势输入已统一到**进程内输入层** `drumbeat-m0/drumbeat/gesture/`
（`params` / `mapping` / `tracker` / `preview` / `service`），设计说明见
`docs/agent/GESTURE_INPUT.md`。

旧方案是「独立进程 + UDP JSON + 虚拟按键桥」：

```text
gesture_drum.py --UDP--> drumbeat/gesture_bridge.py --> inputs.apply_gesture() --> InputFrame
```

它在 `app.py` / `inputs.py` 里的挂接点已被移除，因此本目录代码与游戏**已无链路**。
保留原因：摄像头手势识别的课程作业（21 点骨架、位移判定、姿态状态机、验证脚本）
都在这里，删除会丢掉可复用的实验资产。

## 目录内容

| 文件 | 说明 |
| --- | --- |
| `gesture_drum.py` | 旧主程序：摄像头 + MediaPipe → 姿态/握拳 → UDP 事件 |
| `stick_track.py` | 位移判定 `DisplacementJudge`、线段检测、`PoseTracker` |
| `gesture_bridge.py` | 原本位于 `drumbeat/gesture_bridge.py` 的 UDP 接收桥 |
| `gesture_trainer.py` / `gesture_trainer_live.py` | 阈值训练与实时调参工具 |
| `verify_*.py` | 8 个离线验证脚本（合成样本，不开摄像头） |
| `models/hand_landmarker.task` | 手部模型，与 `drumbeat-m0/models/` 下那份完全相同 |

## 怎么跑（仅供复现实验）

脚本会把**自身所在目录**加入 `sys.path`，因此在任意位置执行即可：

```bash
python archive/gesture-udp-legacy/verify_pose_control.py     # 姿态控制 32 项
python archive/gesture-udp-legacy/verify_gesture_drum.py     # 判定链路
python archive/gesture-udp-legacy/verify_stick_track.py      # 位移判定 45 项
```

实机跑旧主程序需要手部模型与摄像头：

```bash
python archive/gesture-udp-legacy/gesture_drum.py --model archive/gesture-udp-legacy/models/hand_landmarker.task
```

依赖：`opencv-contrib-python`、`mediapipe`、`numpy`（`requirements-pose.txt` 已覆盖）。

## 已知失效项

`verify_gesture_bridge.py` **不再通过**：它断言 `InputManager.attach_gesture()` /
`apply_gesture()` 存在，而这两个方法已随旧方案一起从 `drumbeat/inputs.py` 移除。
保留该文件仅作历史记录，请勿把它当作回归基线。

## 现行方案的验证入口

```bash
cd drumbeat-m0
python tools/gesture_test.py       # 映射语义（无摄像头）   → GESTURE: PASS
python tools/pose_bridge_test.py   # 注入链路 + 判定时间戳  → POSE BRIDGE: PASS
python tools/smoke_test.py         # 全链路                → SMOKE: PASS
```
