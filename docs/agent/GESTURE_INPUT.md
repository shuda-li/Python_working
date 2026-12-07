# 手势输入层（摄像头 → 动作）

> 对应需求：《开发（1）》「接下来的开发思路」P0 / P1 / P2 与文末的手势映射表。
> 代码位置：`drumbeat-m0/drumbeat/gesture/`；参数：`drumbeat-m0/drumbeat/data/gesture_params.json`。

## 一、一句话

摄像头 + MediaPipe 手部 21 点 → **手型判据**（握拳 / 比耶 / 拍手 / 横甩 / 手面朝下）→ 动作语义
→ **注入到现有 `InputFrame`**。判定层、战斗层、运动层一行没改：手势只是另一个「按键来源」。

> 2026-12-06 起方案整体换成「手型」。旧的「手掌位移 + 静息原点 + 速度」方案已废弃——
> 原点漂移、SETTLING 卡死、阈值随坐姿变化这一类问题都是那个方案带来的，判据改成手型后
> 全部消失（比值与分辨率、手距、坐姿都无关）。

## 二、分层与数据流

```text
摄像头线程 (tracker.py)               游戏线程 (service.py → app.py)
┌────────────────────────┐            ┌──────────────────────────────────────┐
│ cv2.VideoCapture       │            │ frame = inputs.poll(t)               │
│ MediaPipe HandLandmarker│  PoseSample│ fired = pose.poll_into(frame, t, kbd)│
│  → 21点 → 手型特征      │ ─────────→ │   ├ PoseMapper.feed(sample) → 事件    │
│  (30fps, 独立线程)      │  queue     │   ├ 事件 → Press(action, 音频时间)    │
└────────────────────────┘            │   └ held 与键盘并集 → frame.held      │
        │                             └──────────────────────────────────────┘
        └→ 标定预览窗（cv2，独立窗口）              ↓
                                             Game._handle_input / _step
```

| 文件 | 职责 | 依赖 |
| --- | --- | --- |
| `gesture/shapes.py` | **纯函数**：21 点 → 比值 / 弯曲角 / 掌心法向量 / 各判据 | 无 |
| `gesture/params.py` | 默认参数 + JSON 覆盖 | 无（只读 config 的 data 目录） |
| `gesture/mapping.py` | **纯逻辑**：样本 → `held` / `GestureEvent` | 无（无摄像头、无 pygame，可单测） |
| `gesture/tracker.py` | 摄像头线程 + 手部关键点 | cv2 / mediapipe |
| `gesture/preview.py` | 标定预览窗的绘制（纯画图，返回一帧 BGR） | cv2 |
| `gesture/service.py` | 队列消费、注入 `InputFrame`、jsonl 记录、主线程刷预览窗 | pygame 仅在注入时经 `inputs.Press` |

> **`shapes.py` 是唯一一份特征实现**：采集器、分析器、运行时三边都调它。
> 各写一份必然漂移——这一轮就撞上过：分析器用 3D（world）比值、tracker 用 2D 比值，
> 同一份数据两边结论不一致，排查花掉大半小时。

> **cv2 的 GUI 调用必须在主线程**：在后台线程调 `cv2.imshow` 会卡住 HighGUI 的消息泵，
> 线程直接停摆、取样归零（实测踩过）。所以 tracker 只把最新一帧交给 `service`，
> 由游戏主循环每帧调 `PoseService.preview_tick()`（节流到 25fps）去 imshow。

## 三、映射规则（手型方案）

| 手势 | 输出 | 类型 | 状态 |
| --- | --- | --- | --- |
| 右手握拳（保持） | `held["right"]` | 持续 | ✅ 已定阈值 |
| 左手握拳（保持） | `held["left"]` | 持续 | ✅ 同上 |
| 双手握拳（保持） | `Press("finisher")`，按住每 `finisher_repeat_ms` 重复 | 边沿 + 重复 | ✅ 同上 |
| 单手比耶（保持） | `Press("attack")`，按住每 `attack_autorepeat_ms` 连击 | 边沿 + 重复 | ✅ 已定阈值 |
| **单手/双手上挥** | `Press("jump")` | 边沿 | ✅ 现役判据（握拳也认；任意一只手即可；跳跃期间保持走位） |
| 双手拍手（旧判据） | `Press("jump")` | 边沿 | ⏸ 保留实现、默认关闭（`enable_clap=false`） |
| 任意一只手快速横甩 | `Press("dash_left"/"dash_right")` | 边沿 | ✅ 已定阈值（回放 57/69，见下方验收） |
| 任意一只手手面朝下 | `held["down"]` | 持续 | ⚠ 判据已定但**默认关闭**（与放松姿势冲突） |

跳跃判据在 2026-12-07 用户实测后由**拍手换成上挥**，原因写在下面「为什么换掉拍手」。
再据用户要求放宽为**任意一只手上挥即可**，并让跳跃期间保持走位（见「保持前进」）。
横甩（突进）已采集数据、定阈值并默认开启（`enable_dodge`）；**上举跳跃期间照常触发**，
只有拍手那条旧判据才会短暂压制突进（见下文「跳着也能甩」）。
验收数字与已知缺陷写在下方「突进语义」一节；拍手组的唯一失败样本是采集时没拍实 + 中途掉手，
窗口清空是正确的行为，不是判据问题。

### 为什么换掉拍手（2026-12-07 用户实测）

用户反馈「拍手很难一下子识别到」。查数据后确认不是阈值问题，而是**物理上拿不到数据**：
拍手要求两只手掌心几乎贴合（`clap_close_threshold=0.16`），而双手一旦贴住，
MediaPipe 常常只剩一只手、甚至两只都丢——判定最关键的那一帧恰好是空的
（48 段采集里 7 段在合掌瞬间丢手超过 3 帧）。再加上「拍得够响够快」有身体协调门槛。

换成**上挥**（`presenter/recognizers/lift.py`）：不接触、不互相遮挡，
竖直方向与横甩（x 方向）天然正交，误判面小；而且**不看手型**，握拳上挥同样算。
为了兼容「握拳上挥」，仲裁器加了 `lift_suppress_finisher_ms=500`：上挥成立后 500ms 内
临时取消满堂彩，否则握拳上挥会被「双拳期间屏蔽跳跃」这条规则挡掉。
判据：在 `lift_window_ms=250` 内上升 ≥ `lift_min_dy=0.18` 且速度 ≥ `lift_speed_threshold=1.0`。
默认 `lift_any_hand=true`，**任意一只手达标即可**（用户要求：握拳走位时另一只手不该被逼着一起抬）；
`false` 退回「双手各自达标」。两条口径都**不看绝对高度**、只看手势本身的位移，
所以举得高低不影响判定，只影响你抬多快。

### 保持前进：跳跃不打断走位（2026-12-07 用户要求）

「握拳走位 + 上挥跳跃」时，抬手那只手常常被画面上沿裁掉，或者手型被误判，
走位跟着断掉——手感就是「一跳就停」。仲裁器 `jump_keep_walk_ms=350`：
跳跃成立那一刻，把**当时正在走的方向**再保持 350ms（`_keep_walk_at` / `_held_after_keep`）。
上限明确，手一直不在画面里就会停，不会变成一直往前滑（有回归用例）。
保持期间若原本被「双拳=满堂彩」拒掉的走位，HUD 会改写成「跳跃保持前进（剩 xxxms）」。

**实测无新增误触**：把单手判据回放到两份旧采集上，非上挥动作一个都没误跳——
拍手组 48/48、横甩组 69/69（这两组里有横甩、慢移、抖动、握拳静止、手掌朝下等 20+ 类负样本）。
拍手实现保留在 `clap.py`，把 `enable_clap` 打开即可用；F1 面板仍显示它的掌心距/合拢速度，
标为「拍手(旧)」。

### 跳着也能甩（2026-12-07 用户要求）

「上挥跳跃的时候，突进也要能同时触发」。原来 `_clap_times` 把**所有**跳跃边沿都记下来，
突进只要落在跳跃后 250ms 内就被判「拍手优先」拒掉——这条规则原本是给拍手写的
（拍手时双手必然快速内收，那正好是横甩的形状），上举被连坐了。
现在只有 `reason` 以 `clap` 开头的跳跃才进压制表：上举是竖直动作，与横甩在坐标轴上正交，
两者可以同帧成立（斜着往上抬同时往侧边甩 → `jump` + `dash_right` 一起出）。

顺手补了一个连带问题：跳跃的「保持前进」窗口是 350ms、突进后屏蔽该手走位是 300ms。
突进发生在跳跃之后时，保持窗口先过期、屏蔽还没结束，角色会「走着走着停一下」（实测漏 6/19 帧）。
所以甩出突进时若该手正在保持窗口内，就把窗口顺延到 `t + dash_suppress_walk_ms`。
顺带把突进边沿冷却 `dash_cooldown_ms` 从 800 降到 450：键盘侧 `dash_cd` 只有 250ms，
实机日志里还真出现过「第二次甩只差 197ms 冷却」的拒绝。dodge 组回放 57/12 与 800ms 时完全一致，
说明误触是被识别器的三道防误触挡住、而不是靠冷却压出来的。
回归：`presenter_test` 新增 8 条（上举后横甩成立 / 上举+横甩同帧 / 未被「拍手优先」拒 /
拍手仍被压制 / 甩完走位不断帧 等），共 55 项全过。

### 拍手的连续触发（旧判据，保留说明）

**连续拍手 → 连续跳跃（2026-12-07 用户需求）**：拍手判据改成了两态状态机——
掌心距张开到 `clap_reopen_threshold`（0.24，比合拢阈值宽松）就**上膛**，已上膛时掌心距掉到
`clap_close_threshold`（0.16）以下且窗口内收缩速度达标就**击发并卸膛**。
旧版要求「同一个 200ms 窗口内先分开再合拢」，连拍时第二下常够不到这个窗口，于是只跳一次。
上膛/卸膛由距离驱动，第二下张开幅度小一点也能续上；`jump_cooldown_ms` 同步从 300 降到 200
（必须短于一次拍手周期）。F1 面板与预览窗都有「膛/ARM」指示，能直接看出为什么没续上。
测试：`presenter_test` 的「连续拍手 → 连续跳跃」三条（连拍三下→三次跳跃、连拍不产生突进、
第二下张开较小也能续上）。

**握拳按住 = 持续走位**：`held["left"/"right"]` 每帧由 `HandData` 的握拳状态直接给出，
游戏侧 `dir_x = held[right] - held[left]`，所以按住期间是**逐帧持续**走位，不存在「走一下停一下」。
`presenter_test` 新增「长按 2 秒 → 走位为真的帧数 = 总帧数 - 进入判定」与「末帧仍在走位」两条断言固化。
注意长按期间如果手**大幅横移**仍会触发突进并屏蔽**该手**走位 300ms（动态优先，见仲裁表），
这是设计意图：想稳稳走路就别甩手。

⚠ **下蹲为什么也默认关闭**（`enable_crouch=false`）：判据本身在 palmdown 采集组内是干净的
（`ny≤-0.70 且 |nz|≤0.60` → 帧命中 97.5%、组内误判 0%；段级 27/27 命中、40 段负样本 0 误触发；
`gesture_verify` 通过 71 / 失败 0），但**「自然下垂 / 搭在桌上」在物理上就是掌心朝下**——
握拳组那批数据里 `relaxed` 有 **82.7%** 的帧满足判据（ny -0.90、|nz| 0.36、手指张开）。
实测用真实映射器回放：握拳组 **15.5%**、比耶组 **23.2%** 的段会被误触发下蹲。

这不是阈值能解决的：位置（腕 y 0.59 vs 正样本 0.57）、掌宽（0.104 vs 0.085）、
指尖朝向、手指伸展度全部实测过，都分不开。所以这是**规则层面的冲突**，
打开前必须先决定怎么处理「放松姿势」。

**判据量**（全部在 `shapes.py`）：

- `ratios[i]` = 指尖到腕距离 ÷ 指根到腕距离（食/中/环/小），**优先用 3D world 坐标**。
  比值会约掉尺度，与分辨率、手离摄像头远近都无关；3D 是米制真实形状，视角无关。
- `curl_angles_3d` = 四指弯曲角（0°=伸直）。比值之外的交叉验证用：
  「移动中认不出握拳」那次就是靠它确认采集时手只弯到 90°（和半握一样），不是判据出错。
- `palm_down_features` = `(ny, |nz|)`：掌心法向量（腕→食指根 × 腕→小指根）的 y 分量
  与 z 分量绝对值，ny 已按手侧校正。**符号约定不能写死**：叉积方向随手侧翻转，
  而「哪一侧该翻」取决于 `mirror`/`swap_hands` 的组合；实测用错约定可分性从 74% 塌到 3%。
  分析器会比较三种约定后自动选。
  **为什么要 |nz|**：单看 ny 分不开「掌心朝下」和「侧立（拇指朝上）」——侧立 ny -0.65~-0.74，
  和正样本（-0.79~-0.99）重叠；但侧立 |nz|≈0.75（手掌竖着），正样本只有 0.20~0.34。
  两个条件一起用才把误判从 2.7% 压到 0%。

### 三个不能想当然的地方

1. **握拳用「进入严格 + 退出宽松」的滞回**。进入要求四指比值全部 < 1.15
   （实测握拳 0.79~0.95，半握 1.23~1.37，分得开）；一旦进入，只要 < 1.45 就保持。
   原因是握着拳移动时手会不自觉松一点，没有滞回的话走两步就断成「停—走—停」。
   代价是半握永远进不去，所以预览窗给了**松紧条**，握松了能看出来。
2. **满堂彩在游戏侧还要过鼓劲判定**。`combat.release_finisher` 在鼓劲未满时直接 `rejected`，
   什么都不发生。这一路会往状态条打「鼓劲未满 — 满堂彩要等鼓劲槽亮满」，不静默失败；
   **鼓劲未满被拒不算手势识别失败**。
3. **手势按下的时间戳是「玩家动作发生的那一刻」，不是「我们看到的那一帧」**。
   `poll_into` 用 `t_audio - (now_perf - event_perf)` 把 perf_counter 换算回音频时钟，
   因此摄像头 100ms 的链路延迟不会平移判定结果（只影响你看到的画面滞后）。

4. **按住状态必须跨摄像头帧保持**（2026-12-07 修的真 bug）。主循环 ~240fps、摄像头只有
   15~32fps，绝大多数 tick 这一轮没有新帧。`poll_into` 原先每 tick 从「本轮新帧」重建 `held`，
   没新帧就交回空的 `held`——角色只在有帧的那 1/240 秒里挪一下，实测走位速度只有持续按住的
   1/8，手感就是「握拳走不动/一顿一顿」。现在无新帧时沿用上一帧的按住状态，
   只有断流超过 `HOLD_STALE_S`(0.5s) 才清掉（防止后端卡死后角色一直往前跑）。
   同时 `held` 改成**按帧覆盖**而不是累加，否则「松手」永远清不掉。
   回归用例：`source_test` 的「无新帧的 tick 仍保持走位」「手离开画面后走位立即停止」。

### 双拳与比耶的互斥 / 并发

- **双拳时不再走位**：双拳的语义是满堂彩，两只手同时往两边走没有意义，确认双拳后清掉走位。
- **攻击是单手规则**：两只手都比耶也只出一条攻击流（不能出两刀）；
  另一只手握拳时互不干扰——**可以边走位边攻击**。

## 四、三条硬契约（改动前必读）

1. **判定数学不许动**。手势层只产出 `Press(action, audio_time)`，`judgement.py` 的 ±40 / ±200ms 窗口、`user_offset_ms`、锚点逻辑全部原样。禁止在 gesture 层里「预判」拍点或修正偏移。
2. **`held` 的基准必须是键鼠的纯净状态**（`InputManager._kbd`）。手势与键盘做并集后写回 `frame.held`，若把并集结果当成下一帧的基准，手势一松手就会「永远按着」。
3. **阈值只能来自采集数据**。改判据前先跑 `gesture_collect.py` 采一组 →
   `gesture_analyze.py` 定阈值 → `gesture_verify.py` 用**真实映射器**回放验证 →
   再改 `params.py` / `mapping.py`。不要凭感觉写阈值。

## 五、参数（`data/gesture_params.json`）

| 参数 | 默认 | 含义 / 怎么调 |
| --- | --- | --- |
| `mirror` / `swap_hands` | true / true | 镜像显示 + 左右手标签补偿。两者必须配套：镜像后 handedness 整体反向（实测 `mirror=true`+`swap_hands=false` 时左手被判成 right）。关掉 `mirror` 就要把 `swap_hands` 也改回 false |
| `fist_use_3d` | true | 用 3D world 关键点算比值（视角无关，误判 13.2%→4.6%） |
| `fist_ratio_threshold` | 1.15 | 进入握拳：四指比值全部低于此值 |
| `fist_min_fingers` | 4 | 最少蜷指根数；4 比 3 更抗「三指蜷曲的怪姿势」 |
| `fist_exit_ratio_threshold` | 1.45 | 退出握拳（滞回）：低于此值仍算握着 |
| `fist_enter_ms` / `fist_exit_ms` | 150 / 80 | 进入 / 退出确认窗 |
| `fist_lost_ms` | 200 | 手离开画面这么久后强制松开（否则角色一直走） |
| `suppress_walk_on_both_fist` | true | 双拳=满堂彩，不再同时往两边走 |
| `finisher_repeat_ms` | 400 | 按住双拳的重复触发间隔；0 = 只触发一次 |
| `peace_extend_threshold` | 1.6 | 进入比耶：食指/中指伸直下限 |
| `peace_curl_threshold` | 1.3 | 进入比耶：环指/小指蜷曲上限 |
| `peace_exit_extend_threshold` | 1.4 | 退出比耶（滞回）：手指略松时仍保持连击 |
| `peace_exit_curl_threshold` | 1.5 | 同上 |
| `peace_enter_ms` / `peace_exit_ms` | 100 / 80 | 攻击要跟手，进入窗比握拳短 |
| `peace_lost_ms` | 200 | 手离开画面这么久后停止连击 |
| `attack_autorepeat_ms` | 200 | 按住比耶的连击间隔；0 = 只出第一刀 |
| `attack_cooldown_ms` | 150 | 吃掉「手型抖动导致状态掉了又立刻回来」造成的连出两刀 |
| `palmdown_flip_left` | true | ny 的符号约定：左手取反（分析器比较三种约定后选定） |
| `palmdown_ny_threshold` | -0.70 | 进入手面朝下：掌心法向量 y 足够负 |
| `palmdown_nz_threshold` | 0.60 | 进入手面朝下：\|nz\| 足够小（排除侧立） |
| `palmdown_exit_ny_threshold` / `palmdown_exit_nz_threshold` | -0.55 / 0.70 | 退出（滞回） |
| `crouch_enter_ms` / `crouch_exit_ms` / `crouch_lost_ms` | 120 / 100 / 200 | 下蹲的进入 / 退出 / 手丢失容忍窗 |
| `enable_attack` / `enable_jump` / `enable_dodge` / `enable_crouch` | true / false / false / false | 各手势是否启用；未采集验证的一律 false。`enable_crouch` 判据已定但因 relaxed 冲突保持 false |
| `hand_detection_conf` / `hand_tracking_conf` | 0.35 / 0.40 | 手经常 `hands=0` 可继续调低 |
| `preview` / `preview_scale` | true / 0.55 | 标定预览窗 |
| `log_jsonl` | true | 写 `logs/gesture-*.jsonl`（含每帧原始比值，可离线回放） |
| `beat_hint` | true | 跟拍引导（仅手势模式绘制，F4 可关） |

## 六、阈值是怎么定的（可复现）

```bash
cd drumbeat-m0
# 1) 引导采集：按提示做动作，逐帧记录原始 21 点（2D 归一 + 3D world）
python tools/gesture_collect.py --set fist      # 也有 peace / clap / dodge / palmdown
python tools/gesture_collect.py --list          # 看有哪些组、每组要做什么

# 2) 分析：按手侧贴标签，扫阈值 → 命中 % / 误判 % / 段级保持时间 / 推荐值
python tools/gesture_analyze.py logs/collect-fist-*.jsonl

# 3) 验证：把采集日志喂给**真实 PoseMapper**，看状态机会不会按预期触发
python tools/gesture_verify.py logs/collect-fist-*.jsonl
```

采集器记**原始 21 点**而不是特征：判据会反复改（这轮已从「位移」整体换成「手型」），
只记特征的话每改一次判据就得重采一遍。

**已定的两组阈值（2026-12-06 实测）**

| 手势 | 判据 | 帧命中 | 帧误判 | 段级 |
| --- | --- | --- | --- | --- |
| 握拳 | 3D 四指比值全部 < 1.15 | — | 4.6% | 静态 31/32 段命中 |
| 比耶 | 食指/中指 ≥ 1.6 且 环指/小指 < 1.3 | 97.7% | 0.68%（peace 组）/ 0.17%（握拳组全部手帧） | 33/33 段命中，负样本段误触发 2/67（均为段首/段尾手型过渡） |

**已知遗留**：`fist_moving`（边移动边握拳）识别率低——不是判据问题，是采集时握得太松
（弯曲角只到 90°，与半握一样）。预览窗的松紧条就是为了让玩家看得出「要再握紧一点」。

## 七、验收

```bash
cd drumbeat-m0
python tools/gesture_test.py        # 判据语义（不需要摄像头）      → GESTURE: PASS
python tools/presenter_test.py      # 识别器 + 仲裁器（动作冲突）    → PRESENTER: PASS
python tools/pose_bridge_test.py    # 注入链路 + 判定时间戳        → POSE BRIDGE: PASS
python tools/smoke_test.py          # 原有全链路                   → SMOKE: PASS
python run.py --pose                # 实机：看预览窗 + F1 面板里的手势行
python tools/gesture_trace.py logs/gesture-*.jsonl   # 跑完一局后回看时序
```

## 七·五、代码落在哪一层（2026-12-07 分层重构）

动作规则已经从 `gesture/mapping.py` 迁到 Presenter 层，`mapping.PoseMapper` 变成兼容门面
（旧 `PoseSample` → `HandFrame` → `ActionPipeline` → 旧 `GestureEvent`）。**判据数值与时序
一个都没改**，重构前后离线验证数字完全一致（握拳 96/4/6、比耶 97/0/5、手面朝下 44/0/28）。

| 层 | 模块 | 职责 |
| --- | --- | --- |
| Model | `model/hand_source.py` | `HandFrame` / `HandData` / `HandSource` 协议；后端只吐关键点与标签 |
| Presenter | `presenter/features.py` | 关键点 → 派生量（复用 `gesture/shapes.py`，全工程唯一一份） |
| Presenter | `presenter/recognizers/static_gesture.py` | 握拳 / 比耶 / 双拳（已验证） |
| Presenter | `presenter/recognizers/clap.py` | 拍手 → 跳跃（**已用采集数据定阈值并默认开启**） |
| Presenter | `presenter/recognizers/swipe.py` | 手突然大幅横移 → 左右突进（**已用采集数据定阈值并默认开启**） |
| Presenter | `presenter/recognizers/palm_down.py` | 手面朝下 → 下蹲（**已从动作表移除**，保留代码与实测记录） |
| Presenter | `presenter/arbitrator.py` | 优先级 / 冷却 / 按住重复 / 屏蔽规则 / 被拒原因 |
| Presenter | `presenter/pipeline.py` | `HandFrame` → `ActionFrame`，汇总 debug 快照 |
| Model | `model/mp_geometric.py` | 后端实现一：HandLandmarker + 3D 比值 |
| Model | `model/mp_gesture.py` | 后端实现二：Gesture Recognizer 预训练模型（给标签） |
| Model | `model/sources.py` | 后端工厂；`PoseService.switch_source()`（F7）运行时切换 |

**突进语义（2026-12-07 用户确认）**：任意一只手突然朝一个方向大幅移动，**方向决定突进方向**，
不看手型、不看是哪只手。三道防误触：位移下限、速度下限、轨迹直线度
（`|净位移| ÷ 路径长度`，挡住关键点抖动）。游戏侧 `request_dash(direction)` 支持方向突进。

**在峰值处提交（`swipe_commit_ms`，2026-12-07 采集数据驱动）**：过阈值不再立刻开火，
只挂起候选，在 60ms 时间片内持续记录**位移绝对值最大的那一下**，时间片结束时按它的方向提交。
原因：人甩手前几乎都会有一个反向小蓄力，「刚过阈值就开火」会稳定地报出**反向突进**
（实测方向错 7 段）。改成按主导位移提交后方向错降到 1 段，代价是约 60ms 延迟。
提交后有 250ms 不应期，同一次甩动的尾巴不会二次触发。

**采集数据验收**（`logs/collect-dodge-20261207-090025.jsonl`，44 正 / 25 负，
`tools/dynamic_verify.py` 走真实流水线）：57/69 通过。
* 10 段漏检：那几次手**实际没甩开**（全程任一手净位移 ≤0.17，阈值是 0.16 但伴随速度/直线度不够），
  属采集执行问题，不是判据问题；
* 1 段误触：拍手结束后收手（距跳跃成立 526ms，超出 250ms 压制窗），物理上它确实是一次大幅横移；
* 1 段误触：`slow_move` 样本中有一小段手速达 1.8（用户录「慢移」时并不慢），
  与弱甩样本不可分，阈值处在这两类数据的重叠区。

**参数**：`swipe_window_frames=4`、`swipe_min_dx=0.16`、`swipe_speed_threshold=1.2`、
`swipe_min_directness=0.7`、`swipe_commit_ms=60`、`swipe_refractory_ms=250`。
扫参工具 `tools/swipe_sweep.py`（真实识别器 + 网格）、验收工具 `tools/dynamic_verify.py`。

**仲裁规则表**（显式，不是「高优先级一律压死低优先级」）：

| 被屏蔽 | 条件 | 原因 |
| --- | --- | --- |
| 左/右走位 | 满堂彩按住中 | 双拳=大招，两只手同时往两边走没有意义 |
| 某只手的走位 | **那只手**触发突进后 300ms 内 | 动态优先：突进期间这只手不走位 |
| 跳跃 | 满堂彩按住中 | 双拳期间屏蔽拍手 |
| 左/右突进 | 跳跃成立后 250ms 内（含同帧） | 拍手时两只手必然快速内收，不能顺带判成突进 |

优先级：跳跃(90) > 突进(85) > 满堂彩(70) > 攻击(60) > 下蹲(50) > 走位(40)。

## 八、已知限制

- **启动约 6–10 秒**：摄像头打开（DirectShow 首次格式协商）+ HandLandmarker 建图各占一半。启动期间 `start()` 已返回、键盘照常可玩，只是手势样本还没到；预览窗出现即代表就绪。实测 tracker 稳定后约 30fps、推理延迟 12ms 左右。
- **镜头格式**：不设 `MJPG` 时多数摄像头按 YUY2 出 640×480，帧率被压到 1–2fps（实测）。tracker 已固定 `CAP_PROP_FOURCC = MJPG` + 30fps，稳定在 25–30fps、推理 27ms 左右。
- **双手互相遮挡**：两手间距很小（实测约 24px）时 MediaPipe 会漏掉一只手，下一帧可能只剩单手。双手动作（双拳 / 拍手）要留出间距。
- mediapipe 1.x 只有 tasks API，模型文件固定读 `drumbeat-m0/models/hand_landmarker.task`；缺失时会尝试下载，**离线环境请随包附带**（7.8MB）。模型用 `model_asset_buffer` 读入——工程放在中文路径下时 C++ 侧打不开中文路径（errno=-1）。
- 映射按样本时间戳计算，掉帧不会改变阈值语义，但会让确认窗分辨率变粗（30fps 下 150ms 窗 ≈ 4 帧）。
- 打包 exe：`models/hand_landmarker.task` 需要加进 `踏鼓M0.spec` 的 datas，否则打包后手势模式不可用。
- 旧方案（独立进程 `gesture_drum.py` + UDP 桥）已归档到 `archive/gesture-udp-legacy/`，与游戏**无链路**。
  `run.py` 仍接受 `--gesture` / `--gesture-port` / `--gesture-latency-ms`，但前两者只是 `--pose` 的废弃别名，
  后两者已被忽略（延迟补偿改由 `service.poll_into` 按事件时刻反算音频时钟吸收）。
