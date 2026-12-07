[[big]]《踏鼓 / Project Drumbeat》
[[center]]基于 MediaPipe 手势识别与音频节拍判定的英歌舞横版闯关游戏
[[vspace:18]]
[[center]]技术报告
[[vspace:36]]
[[center]]课程：ISI3003A Python 开发实训
[[center]]小组成员：李舒达（组长）、李玉赫、陈圣源、陈东阳、李佳泰、沈豫辉
[[center]]2026 年 12 月

<!-- pagebreak -->

## 一、项目介绍

英歌舞以鼓点驱动、以槌击见长，本项目把这两件事做成玩法：玩家扮演英歌槌手，踩着鼓点挥槌破阵，动作与鼓点越合拍，伤害倍率越高，错拍则露出破绽。目标不是写一个能跑的演示，而是验证「以音频时钟为唯一时间基准的节奏战斗」能否落在一套输入与渲染都可替换的架构上。

功能需求六项：以音频输出时刻为锚点、事件回拨到音频时钟的合拍判定；跑酷与战斗交替的关卡流程，含机关、陷阱与 Boss；帧数据三段连招、对击弹反、鼓劲槽与满堂彩，跳跃中可出招对空；键盘与摄像头手势共用一套判定层；输入后端与渲染前端可整体替换；面板实时显示识别数值与仲裁拒绝原因。

## 二、系统设计

采用 MVP 架构，并在 View 之外补一层不依赖设备与渲染的对局逻辑层，共四层。

**Model 只产出观测数据。** 接口 `HandSource` 规定 `start / stop / poll`，返回的 `HandFrame` 含手侧、21 个关键点的 2D 与 world 3D 坐标、可选标签与置信度，不含动作语义。键盘源、几何源（HandLandmarker + 归一化四指比值）、标签源（Gesture Recognizer 预训练模型）共用此契约，F7 可在后两者间热切换。

**Presenter 承载全部规则。** 它把 `HandFrame` 归一成单帧特征，交给静态手型、横甩、上挥三个只做一件事的识别器；候选进入 `ActionArbitrator`，按优先级、冷却、不应期与一张显式屏蔽表裁决，输出 `ActionFrame`（边沿事件、持续态、拒绝原因）。拒绝原因不是副产品，而是设计的一部分——「这下手势为什么没生效」可以当场回答。

**View 只消费动作。** 渲染按特效、世界、角色、Boss、界面拆成五个绘制器；调试面板只读 Presenter 的快照，不反向查询识别器。

**解耦与需求适配。** 键盘与手势归一为同一个按键事件，判定层不感知来源；新增输入等于实现三个方法，替换界面等于消费同一份动作帧。课程要求的后端替换已在 F7 落地：同一进队时刻，几何后端与预训练后端可切换对比。

设计坚持三条：严格进入、宽松退出，握拳稳定 150ms 才走位，退出允许连续 4 帧丢失并放宽比值；冲突不靠优先级压死，攻击与走位可并发，突进只屏蔽产生它的那只手，跳跃后 350ms 保持走位方向；时间基准唯一，摄像头帧按实测延迟回拨音频时钟，主循环固定步长 1/120 秒。

```mermaid
classDiagram
    class HandSource {
        <<interface>>
        +start() bool
        +stop()
        +poll() HandFrame
    }
    class HandFrame {
        +t: float
        +hands: dict
    }
    class HandData {
        +side: str
        +landmarks2d: list
        +world3d: list
        +label: str
        +label_score: float
    }
    class KeyboardSource
    class MpGeometricSource
    class MpGestureSource
    HandSource <|.. KeyboardSource
    HandSource <|.. MpGeometricSource
    HandSource <|.. MpGestureSource
    HandSource --> HandFrame
    HandFrame "1" o-- "2" HandData
```
[[center]]图 1　Model 层：统一输入契约与三个可替换实现
```mermaid
classDiagram
    class HandFrame {
        +t: float
        +hands: dict
    }
    class ActionPipeline {
        +feed(frame) ActionFrame
        +debug: dict
    }
    class Recognizer {
        <<interface>>
        +update(frame) Detection[]
    }
    class StaticGestureRecognizer
    class SwipeRecognizer
    class LiftRecognizer
    class ActionArbitrator {
        +arbitrate(t, detections) ActionFrame
    }
    class ActionFrame {
        +events: ActionEvent[]
        +held: dict
        +rejected: tuple[]
    }
    class GameView
    class DebugHud
    HandFrame --> ActionPipeline
    ActionPipeline o-- Recognizer
    Recognizer <|.. StaticGestureRecognizer
    Recognizer <|.. SwipeRecognizer
    Recognizer <|.. LiftRecognizer
    ActionPipeline --> ActionArbitrator
    ActionArbitrator --> ActionFrame
    ActionFrame --> GameView
    ActionFrame --> DebugHud
```
[[center]]图 2　Presenter 层：三个识别器、一个仲裁器与一份动作帧

```mermaid
sequenceDiagram
    participant Cam as 摄像头/后端
    participant Src as HandSource
    participant Svc as PoseService
    participant P as ActionPipeline
    participant A as ActionArbitrator
    participant G as 游戏判定层
    Cam->>Src: 一帧图像
    Src->>Svc: HandFrame(关键点+标签)
    Svc->>P: feed(逐帧，不丢帧)
    P->>P: 识别器产出候选
    P->>A: arbitrate(t, detections)
    A-->>P: ActionFrame(events/held/rejected)
    P-->>Svc: debug 快照
    Svc->>G: Press(t_audio - 摄像头延迟)
    G->>G: 音频时钟合拍判定
    Svc->>DebugHud: snapshot(后端/标签/被拒原因)
```
[[center]]图 3　一帧手势到合拍判定的时序：延迟回拨与拒绝原因都在这条链上

## 三、系统开发

几何模块统一计算四指比值与掌心法向量，仲裁器集中处理优先级、冷却与拒绝原因，服务层逐帧喂入不丢帧并把边沿事件换算回音频时钟。现役动作表：握拳按住走位、比耶出槌、双拳满堂彩、双手上举跳跃、单手横甩突进。

真正花时间的不是写功能，而是三处「像手感问题、实为数据流问题」的故障：走位一顿一顿，因为服务层每个 tick 都用本轮新帧重建持续态，而主循环 120Hz、摄像头仅 15~32Hz，多数 tick 为空，速度只剩八分之一；拍手跳识别不了，因为双手贴合瞬间 MediaPipe 常丢手（48 段采集里 7 段在合掌时丢手超 3 帧），并非阈值问题，故改为双手上举；空中打不到人，因为判定盒贴脚底、且「过早按键」破绽在空中也生效把按键吞掉，改为跟随角色的加高判定盒并给破绽加地面条件。

阈值一律由数据定：横甩为 4 帧窗口、横向位移 0.16、速度 1.2、直线度 0.7、提交 60ms、不应期 250ms，真实回放命中 57/69。

未完成两项：下蹲（手面朝下与自然放松在 3D 上不可分，82.7% 的帧误满足判据，默认关闭并保留为问题记录）；上挥窗口参数尚未专采标定。验证：22 套无窗口测试、约 730 项断言全部通过，重构前后离线回放数字一致。

## 四、程序运行截图

![图 4-1　开局：英歌槌手、灯笼 Boss 与民居背景](../screenshots/01_start.png)

![图 4-2　战斗段：按拍挥槌破阵，HUD 显示槌花与合拍连段](../screenshots/02_combat.png)

![图 4-3　结算：赛段通关](../screenshots/03_cleared.png)

![图 5　F1 诊断面板（局部）：横甩突进成立那一刻，逐项给出后端、上挥与横甩的实时数值与阈值、提交窗口，末行是冷却剩余 450ms](shots/01_dash_debug_panel.png)

![图 6　仲裁拒绝可解释（局部）：突进成立后立刻再甩，第二次被判「冷却中」拒绝，剩余时间直接写在末行](shots/03_rejected_panel.png)

![图 7　后端替换·几何后端（局部）：后端显示「几何(3D 比值)」，标签列无值，走位由几何判据得出](shots/04_backend_geometry_panel.png)

![图 8　后端替换·预训练标签后端（局部）：同一段横甩，标签列给出 R Closed_Fist 0.93，结论不变，Presenter 与 View 未改一行](shots/05_backend_label_panel.png)

![图 9　手势预览窗：21 点骨架、手型松紧条与四指比值，供标定与排障](shots/06_preview_window.png)

## 五、总结与展望

项目完成了从单脚本到分层架构的重构，验证了「后端可替换、前端可替换、规则可解释」三项设计目标。收获是：判定必须建立在统一时间基准与明确的数据契约上，冲突应显式建模为可解释的仲裁规则，阈值必须由真人数据而非直觉决定。后续将补采上举样本完成标定，并为下蹲寻找替代判据。

## 六、参考文献

1. Google MediaPipe：Hand Landmarker 与 Gesture Recognizer 官方文档及预训练模型。
2. OpenCV 官方文档（图像采集与预览绘制）。
3. Pygame 官方文档（渲染、事件与音频时钟）。
4. 《ISI3003A Python 开发实训课程项目要求》，汕头大学，2026。
5. 本项目《游戏策划案》《详细设计文档》《手势击鼓开发手册》《ARCHITECTURE.md》《GESTURE_INPUT.md》。

## 七、人员分工

| 成员 | 分工 |
| --- | --- |
| 李舒达 | 组长；架构与合拍判定、手势 MVP 分层与仲裁、进度统筹 |
| 李玉赫 | 美术与素材生成、风格统一、HUD 美化 |
| 陈圣源 | 运动手感、关卡设计、视差背景接入 |
| 陈东阳 | 帧数据战斗、敌人与 Boss、动作帧对齐 |
| 李佳泰 | 锣鼓合成、板式设计、音频时钟与节拍可视化 |
| 沈豫辉 | 测试与发布、手感调参、展示物料 |

## 八、生成式大语言模型使用情况（不计入正文字数）

本项目在选题、实施与报告撰写阶段均使用腾讯混元 Hy（WorkBuddy 工作台）辅助开发与文档撰写；美术素材提示词另见《视差背景提示词指南》，其中记录的豆包提示词为素材生成所使用。

**（1）选题与架构阶段。** {提示词：阅读我发送的信息，帮我重新构思我的课程项目作业，有任何需要我拿主意的就问我；附《2026课程项目报告要求.pdf》路径与手势方案草案全文。} 模型产出架构诊断、动作表裁剪建议与四个待决策问题；用户逐项拍板后形成目标分层图。

**（2）实施阶段。** 分阶段指示模型执行改造。**Stage 1**：{提示词：建 Presenter 层与 HandSource 契约，把 mapping.py 规则迁成三个识别器 + 仲裁器，并用现有三份日志做离线回放，确保通过数完全不变。} **Stage 2**：{提示词：继续做 stage2；拆分时「纯搬运，行为不变」；不允许推送仓库。} **Stage 3**：{提示词：主后端 = MediaPipe Gesture Recognizer，几何判据降级为对照/回退后端；拍手和横甩仍必须在 Presenter 层用关键点时序算。} **规则修正**：{提示词：突进应该是一只手突然朝一个方向大幅移动就行，如右手向右大幅移动就算右突进；攻击与走位不互斥。} **手感迭代**：{提示词：握拳持续行走要达到键盘持续按住 D 的效果；拍手太难识别，换个动作；上挥跳跃时突进也要能同时触发；跳起来也要能触发攻击，这样才能对空。} 模型在这些提示下完成分层代码编写、机械拆分、后端切换、规则修正与 22 套回归测试；所有改动在本地完成，未使用模型自动提交或推送。

**（3）报告撰写阶段。** {提示词：阅读课程要求 PDF，起草课程报告，正文约 1000 字、不贴代码、含 UML 与截图、AI 使用披露。} 报告结构、UML 与时序图、措辞由模型起草，数据与截图由本地脚本从真实采集回放生成。

**（4）使用边界。** 模型只用于代码编写、测试脚本、文档起草与方案论证；手势阈值来自真人采集数据与本地分析脚本，不来自模型臆测；对外发布与仓库推送由用户自行决定。
