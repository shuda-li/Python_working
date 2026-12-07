"""手势参数：代码里的默认值 + `data/gesture_params.json` 覆盖。

参数分三组：
1. 手型阈值：`fist_*` / `peace_*` 系列。比值是「指尖到腕距离 ÷ 指根到腕距离」，
   与分辨率、手离摄像头远近都无关（比值会约掉尺度），所以不需要按 480p 归一。
2. 时序（ms）：进入/退出保持时间、按住重复间隔、边沿冷却、手丢失容忍。
3. 行为开关：镜像、换手、预览窗、jsonl 记录、各手势是否启用。

⚠ `enable_jump` / `enable_dodge` 默认关闭：拍手（跳跃）与横甩（突进）还没采集数据，
判据未验证。`enable_attack`（比耶）已用采集数据定过阈值，默认开启。
`enable_crouch`（手面朝下）判据已定但**已从动作表移除**——与放松姿势存在规则冲突，
保留参数只为离线复现（`tools/gesture_verify.py --crouch`）。

2026-12-07 起动作规则在 `drumbeat.presenter`（识别器 + 仲裁器），本文件只提供参数表。
"""
from __future__ import annotations

import json
import os

DEFAULTS: dict = {
    # --- 摄像头 ---
    "camera_index": 0,
    "mirror": True,              # 水平镜像，符合「照镜子」直觉
    # tracker 在送进 MediaPipe 之前就按 mirror 翻转了帧，而 handedness 分类器是按
    # 未镜像的原始帧训练的 → 镜像开启时左右手标签整体反向，必须用 swap_hands 补偿。
    # 实测（2026-12-06）：mirror=true + swap_hands=false 时左手被判为 right。
    # 若把 mirror 关掉，则这里也要改回 false。
    "swap_hands": True,
    "frame_width": 640,
    "frame_height": 480,
    "preview": True,              # 独立标定预览窗
    "preview_scale": 0.55,
    "hand_detection_conf": 0.35,  # 手部检测置信度；调低能救「手大部分时间检不到」
    "hand_tracking_conf": 0.40,

    # --- 握拳（走位 / 满堂彩）---
    # 阈值来自 2026-12-06 的 2049 帧采集：握拳四指比值 0.79~0.95，
    # 半握 1.23~1.37，张开 1.5~1.9。1.15 落在握拳与半握之间，四指全蜷（4/4）最稳。
    "fist_use_3d": True,           # 用 3D world 关键点算比值（视角无关，误判 13.2%→4.6%）
    "fist_ratio_threshold": 1.15,  # 进入握拳：四指比值全部低于此值
    "fist_min_fingers": 4,         # 最少蜷指根数；4 比 3 更抗「三指蜷曲的怪姿势」
    "fist_exit_ratio_threshold": 1.45,  # 退出握拳（滞回）：低于此值仍算握着
    "fist_enter_ms": 150.0,        # 连续这么久才确认握拳（滤掉过渡帧）
    "fist_exit_ms": 80.0,          # 松开这么久才确认松开（防抖成开关）
    "fist_lost_ms": 200.0,         # 手离开画面这么久后强制松开（否则角色一直走）
    "suppress_walk_on_both_fist": True,  # 双拳=满堂彩，不再同时往两边走

    # --- 满堂彩 ---
    "finisher_repeat_ms": 400.0,   # 按住双拳的重复触发间隔；0 = 只触发一次
    # 鼓劲槽未满时游戏会拒绝满堂彩，那是游戏规则，不算手势识别失败。

    # --- 攻击（比耶）---
    # 阈值来自 2026-12-06 的 3042 帧采集（正样本手帧 1598 / 负样本 3238 + 握拳组 4089 作额外负样本）：
    #   正样本 食指 p10=1.69 中指 p10=1.83（伸直）；环指 p90=1.22 小指 p90=1.12（蜷曲）
    #   负样本 张开 环指/小指 1.87/1.72，三指 环指 1.77~1.90，只伸食指 中指 0.84~0.93
    # 伸直≥1.6 / 蜷曲<1.3：帧命中 97.7%，误判 0.68%（peace 组）/ 0.17%（握拳组全部手帧）；
    # 段级 33/33 正样本段全部命中，负样本段误触发 2/67，且都是段首/段尾的手型过渡残留。
    "attack_autorepeat_ms": 200.0,  # 按住连击间隔（用户要求更短）
    "attack_cooldown_ms": 150.0,    # 两只手先后进入比耶时的去重窗口，避免一次手势出两刀
    "peace_extend_threshold": 1.6,  # 进入：食指/中指伸直下限
    "peace_curl_threshold": 1.3,    # 进入：环指/小指蜷曲上限
    "peace_exit_extend_threshold": 1.4,  # 退出（滞回）：手指略微放松时仍保持攻击
    "peace_exit_curl_threshold": 1.5,
    "peace_enter_ms": 100.0,        # 连续这么久才确认比耶（攻击要跟手，比握拳的 150ms 短）
    "peace_exit_ms": 80.0,
    "peace_lost_ms": 200.0,         # 手离开画面这么久后强制停止连击

    # --- 下蹲（任意一只手手面朝下）---
    # 阈值来自 2026-12-06 palmdown 组（正样本手帧 978 / 组内负样本 1332，剔除 2 段采集问题）：
    #   正样本 ny p10/p50/p90 = -0.99/-0.94/-0.80，|nz| 中位 0.20~0.34
    #   最难分的负样本是 palm_side（侧立，拇指朝上）ny -0.65~-0.74、|nz| 0.69~0.82
    # ny≤-0.70 且 |nz|≤0.60 → 帧命中 97.5% / 组内误判 0%；段级 27/27 命中、39 段负样本 0 误触发。
    #
    # ⚠ **默认仍关闭**：判据本身在 palmdown 组内是干净的，但「自然下垂/搭在桌上」
    #   （relaxed）在物理上就是掌心朝下——握拳组那批数据里 relaxed 有 82.7% 的帧
    #   满足这个判据（ny -0.90、|nz| 0.36、手指张开）。也就是说玩家一放松就会一直蹲。
    #   这是规则层面的冲突，不是阈值能解决的：位置、掌宽、指尖朝向、手指伸展
    #   全部实测过，都分不开（详见 docs/agent/GESTURE_INPUT.md）。
    #   要打开必须先和用户确认怎么处理 relaxed。
    "palmdown_flip_left": True,      # ny 的符号约定：左手取反（分析器比较三种约定后选定）
    "palmdown_ny_threshold": -0.70,  # 进入：掌心法向量 y 足够负
    "palmdown_nz_threshold": 0.60,   # 进入：|nz| 足够小（排除侧立）
    "palmdown_exit_ny_threshold": -0.55,  # 退出（滞回）
    "palmdown_exit_nz_threshold": 0.70,
    "crouch_enter_ms": 120.0,
    "crouch_exit_ms": 100.0,
    "crouch_lost_ms": 200.0,

    # --- 上挥（跳跃，现役判据）---
    # 2026-12-07 用户实测后从「拍手」换成上举：拍手要求掌心几乎贴合，
    # 而双手一贴住 MediaPipe 常常只剩一只手甚至两只都丢，判定最关键的一帧没有数据。
    # 上举不接触、不遮挡，竖直方向与横甩（x）天然正交。
    # 判据：在窗口内上升 ≥ lift_min_dy 且速度 ≥ lift_speed_threshold。
    # `lift_any_hand` 默认单手即可——「握拳走位 + 上挥跳跃」时另一只手正握着拳保持走位，
    # 强求双手同时抬起会逼玩家先停下（用户要求：保持前进的同时也能跳跃）。
    # 握拳上挥同样算（不看手型）——双拳期间的互斥由仲裁器临时取消满堂彩解决。
    "lift_window_ms": 250.0,        # 滑动窗口跨度：短窗口量「突然」，长窗口量「幅度」
    "lift_min_dy": 0.18,            # 归一化 y 位移下限（≈画面高度的 18%）
    "lift_speed_threshold": 1.0,    # 归一化速度下限（/秒）
    "lift_any_hand": True,          # True = 任意一只手上挥即可；False = 必须双手同时
    "lift_suppress_finisher_ms": 500.0,  # 上挥成立后临时取消满堂彩的时长（让握拳上挥也能跳）
    "jump_keep_walk_ms": 350.0,     # 跳跃成立后把当时正在走的走位多保持多久（保持前进）
    "enable_clap": False,           # 拍手判据保留但默认关闭（已被上举取代）

    # --- 拍手（旧判据，默认关闭，保留实现）---
    # 拍手阈值：2026-12-07 用 3447 帧 / 8 个动作实测定（tools/dynamic_verify.py 回放 47/48）。
    # 正样本最小掌心距 p10=0.135、收缩速度 p90≈1.98；负样本最小距 p10=0.192、
    # 收缩速度 p99≤1.14。取 close=0.16 / speed=1.3 落在两者之间。
    "clap_close_threshold": 0.16,   # 归一化掌心距：低于此值算「合拢」
    "clap_open_threshold": 0.28,    # 旧版「窗口内曾分开」判据用，保留兼容
    "clap_reopen_threshold": 0.24,  # 连续拍手：张开到这么开就重新上膛（越小越好连拍）
    "clap_max_gap_ms": 200.0,       # 滑动窗口跨度：必须是「快速」合拢
    "clap_min_speed": 1.3,          # 窗口内收缩速度峰值下限（归一化距离/秒）
    "jump_cooldown_ms": 200.0,      # 跳跃边沿冷却（连续上举也不至于每帧都跳）
    "block_clap_on_finisher": True, # 双拳期间屏蔽拍手（仲裁规则；上举不受此限）
    "block_dash_on_clap": True,     # 跳跃成立时屏蔽突进（双手合拢/上举都伴随大幅位移）
    "clap_suppress_dash_ms": 250.0, # 跳跃成立后屏蔽突进的时间（含同帧）

    # --- 横甩（左右突进）---
    # 语义：**任意一只手突然朝一个方向大幅移动**，方向决定突进方向（2026-12-07 用户确认）。
    # 不看手型——握拳走位时手一甩同样算突进，冲突交给仲裁器（突进后屏蔽该手走位）。
    # 阈值由采集数据定（tools/swipe_sweep.py 扫参 + tools/dynamic_verify.py 验收）。
    "swipe_window_frames": 4,       # 滑动窗口帧数：(x_t - x_t-N) / (t_t - t_t-N)
    "swipe_min_dx": 0.16,           # 归一化位移下限（小幅晃动不算）
    "swipe_speed_threshold": 1.2,   # 归一化速度下限（/秒）：慢慢移过去不算，必须「突然」
    "swipe_max_dt_ms": 400.0,       # 窗口时间跨度上限：掉帧/卡顿时不判
    "swipe_min_directness": 0.7,    # 轨迹直线度下限：|净位移|÷路径长度，抖动/来回比划不算
    "swipe_commit_ms": 60.0,        # 过阈值后挂起多久再按「主导位移」提交（决定方向，见 swipe.py）
    "swipe_refractory_ms": 250.0,   # 提交后的不应期：同一次甩动的尾巴不再二次触发
    "swipe_side_lock": False,       # true = 退回旧约定（右手只认右甩、左手只认左甩）
    "dash_cooldown_ms": 450.0,      # 突进边沿冷却（键盘侧 dash_cd 是 250ms；800ms 会让人觉得「甩了不动」）
    "dash_suppress_walk_ms": 300.0, # 突进后屏蔽**该手**走位的时间（动态优先）

    # --- 手势开关 ---
    "enable_attack": True,          # 比耶 → 攻击（已用 3042 帧采集数据定阈值）
    "enable_jump": True,            # 双手拍手 → 跳跃（已用 3447 帧采集数据定阈值）
    "enable_dodge": False,          # 手突然大幅横移 → 左右突进（待采集）
    "enable_crouch": False,         # 任意一只手手面朝下 → 下蹲（判据已定，但与 relaxed 冲突）

    # --- 手势后端（HandSource 实现）---
    # mp_geometric：HandLandmarker + 3D 比值（采集数据定阈值，现役）
    # mp_gesture  ：Gesture Recognizer 预训练模型，直接给 Closed_Fist / Victory 标签
    # 运行时可按 F7 切换；Presenter 与 View 不受影响。
    "hand_source": "mp_geometric",
    "static_backend": "auto",       # auto=有标签用标签否则几何 / label / geometry
    "label_min_score": 0.6,         # 标签进入阈值（置信度）
    "label_exit_score": 0.4,        # 标签保持阈值（滞回）

    # --- 行为 ---
    "log_jsonl": True,
    "beat_hint": True,            # 跟拍引导（仅手势模式开启时绘制）
}


def params_path() -> str:
    from ..config import data_dir

    return os.path.join(data_dir(), "gesture_params.json")


def load_params(path: str | None = None) -> dict:
    """读参数；文件缺失/损坏都不该拦住开局，退回默认值即可。"""
    p = dict(DEFAULTS)
    try:
        with open(path or params_path(), "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            for k, v in raw.items():
                if k in DEFAULTS:
                    p[k] = v
    except FileNotFoundError:
        pass
    except Exception as exc:  # 参数写坏了不该把游戏拖死
        print(f"[warn] gesture_params.json 读取失败，使用默认值：{exc}")
    return p
