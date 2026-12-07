# 《踏鼓 / Project Drumbeat》技术报告

**选题**：基于 MediaPipe 手势识别与音频节拍判定的英歌舞横版闯关游戏
**归属**：潮汕英歌舞非遗数字化传承与创新实践 · 第 8 小组
**小组成员**：李舒达（组长）、李玉赫、陈圣源、陈东阳、李佳泰、沈豫辉
**说明**：本文为草稿。标有【待补】处需补齐素材或数据；转成 PDF 时须保留封面信息、UML 图与截图。

---

## 一、项目介绍

《踏鼓》把潮汕英歌舞的节奏感转译为游戏机制：玩家扮演槌手踩着鼓点挥槌破阵，越合拍伤害倍率越高。目标是做成前后端解耦、可持续扩展手势输入的交互程序。功能需求包括：以音频时钟为唯一基准的合拍判定、跑酷与战斗切换的关卡流程、鼓劲槽与满堂彩、键盘/手柄与摄像头两套输入，以及调试可视化面板。手势已支持左右走位、比耶攻击、双拳满堂彩、上挥跳跃与横甩突进；跳跃期间保持走位，可边前进边起跳。

## 二、系统设计

系统采用 MVP 架构。**Model** 只产出观测数据：统一契约 `HandSource` 规定 `start/stop/poll`，返回 `HandFrame`，其中只有手侧、21 点 2D 与 world 3D 坐标、可选标签及置信度，**不含动作语义**。键盘、几何后端（HandLandmarker + 3D 比值）、标签后端（Gesture Recognizer 预训练模型）实现同一接口，可运行时切换。**Presenter** 承载全部规则：静态手型、动态双手、动态单手三类识别器产出候选，`ActionArbitrator` 按优先级、冷却、重复间隔与显式屏蔽表裁决，并把拒绝原因写入 `ActionFrame`；游戏流程层由九个职责单一的混入类组成。**View** 只消费动作：pygame 渲染按特效、世界、角色、Boss、界面拆为五个绘制器，Debug HUD 显示后端、标签置信度、掌心距、横向速度与仲裁拒绝原因。键盘与手势最终归一为同一 `Press` 事件，判定层不感知输入来源；手势按键帧按摄像头延迟回拨到音频时钟，保证判定一致。

**关键设计**：手型判定采用"严格进入、宽松退出"的状态机（含保持时间与丢失容忍），避免握拳移动时因手型略松产生"停—走—停"；动作冲突不用高优先级压死低优先级，而用显式规则表——攻击与走位可并发，突进只屏蔽产生它的那只手的走位，跳跃成立后短暂压制突进。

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

    class ActionPipeline {
        +feed(frame) ActionFrame
        +debug: dict
    }
    class Recognizer {
        <<interface>>
        +update(frame) Detection[]
    }
    class StaticGestureRecognizer
    class ClapRecognizer
    class SwipeRecognizer
    class ActionArbitrator {
        +arbitrate(t, detections) ActionFrame
    }
    class ActionFrame {
        +events: ActionEvent[]
        +held: dict
        +rejected: tuple[]
    }
    HandFrame --> ActionPipeline
    ActionPipeline o-- Recognizer
    Recognizer <|.. StaticGestureRecognizer
    Recognizer <|.. ClapRecognizer
    Recognizer <|.. SwipeRecognizer
    ActionPipeline --> ActionArbitrator
    ActionArbitrator --> ActionFrame
    ActionFrame --> GameView
    ActionFrame --> DebugHud
```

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
    P->>P: 三类识别器产出候选
    P->>A: arbitrate(t, detections)
    A-->>P: ActionFrame(events/held/rejected)
    P-->>Svc: debug 快照
    Svc->>G: Press(t_audio - 摄像头延迟)
    G->>G: 音频时钟合拍判定
    Svc->>DebugHud: snapshot(后端/标签/被拒原因)
```

## 三、系统开发

核心模块已落地：几何特征模块统一计算四指腕距比值与掌心法向量；仲裁器集中处理优先级、冷却、重复与拒绝原因；服务层逐帧喂入流水线，把边沿事件按延迟换算回音频时钟后注入输入层；F7 可在几何与预训练模型后端间热切换，Presenter 与 View 无需改动。

**遇到并解决的问题**：镜像画面导致左右手反向，通过交换手侧标签修复；掌心法向量符号随手侧翻转，比较三组数据后确定左手取反；采集开头手势未换完被误判，改为"识别后保持 400ms 才算有效段"。**未解决**：手面朝下与放松姿势在 3D 几何上无法区分（放松姿态 82.7% 的帧满足判据），故下蹲判据已验证但默认关闭，代码保留作为问题记录。跳跃的触发动作最初定为拍手，但实测发现双手贴合瞬间 MediaPipe 常丢手，判定关键帧拿不到数据，遂改为上挥（不接触、与横甩正交、握拳亦可用、任意一只手即可），并对跳跃做 350ms 的走位保持，避免抬手时手被画面上沿裁掉导致「一跳就停」；拍手实现保留为可切换的旧判据。

**验证**：17 套自动化测试全部通过（含 38 项手势语义、32 项仲裁规则、14 项后端替换）。重构前后用三份采集日志离线回放，判定数字逐项一致（握拳 96/4/6、比耶 97/0/5、手面朝下 44/0/28），证明分层重构未改变行为。

## 四、程序运行截图

【待补：以下截图需在游戏运行时抓取】

1. `docs/screenshots/01_start.png`、02_combat.png、03_cleared.png —— 核心玩法（已存在）。
2. 【待补】F1 调试面板：显示后端名、模型标签、被拒原因、掌心距与横向速度。
3. 【待补】手势预览窗：手位圆点、松紧条、比耶四指比值。
4. 【待补】F7 切换后端前后对比：同一画面下"几何"与"预训练模型"两种来源。

## 五、总结与展望

项目完成了从单类脚本到分层架构的重构，验证了"后端可替换、前端可替换、规则可解释"三项设计目标。收获是：判定逻辑必须建立在统一时间基准与数据契约上；冲突不能靠隐式条件回避，应显式建模为仲裁规则；阈值必须由采集数据而非直觉确定。后续将补采上举正负样本以标定其阈值，并补充演示视频。

## 六、参考文献

1. Google MediaPipe：Hand Landmarker 与 Gesture Recognizer 官方文档及预训练模型。
2. OpenCV 官方文档（图像采集与预览绘制）。
3. Pygame 官方文档（渲染、事件与音频时钟）。
4. 《Python 开发实训课程项目要求》，汕头大学，2026。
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

【待确认】手势 MVP 部分是否全部计入李舒达的分工，请按实际情况调整。

---

## 八、生成式大语言模型使用情况（不计入正文字数）

本项目在选题、实施与报告撰写阶段均使用了腾讯混元 Hy（WorkBuddy 工作台中的"小冬瓜"）辅助开发与文档撰写；美术素材提示词另见《视差背景提示词指南》，其中记录的豆包提示词为素材生成所使用。以下按阶段说明。

**（1）选题与架构阶段。** 用户提供课程要求 PDF 与一份手势方案草案，要求"阅读我发送的信息，帮我重新构思我的课程项目作业，有任何需要我拿主意的就问我"。**模型据此产出**架构诊断、动作表裁剪建议与四个待决策问题；用户逐项拍板后形成目标分层图。**该段文字基于模型输出**：{提示词：阅读我发送的信息，帮我重新构思我的课程项目作业，有任何需要我拿主意的就问我；附《2026课程项目报告要求.pdf》路径与手势方案草案全文。}

**（2）实施阶段。** 按阶段多次指示模型执行具体改造。**Stage 1**：{提示词：建 Presenter 层与 HandSource 契约，把 mapping.py 规则迁成三个识别器 + 仲裁器，并用现有三份日志做离线回放，确保 96/97/71 的通过数完全不变。} **Stage 2**：{提示词：继续做 stage2；拆分时"纯搬运，行为不变"；不允许推送仓库。} **Stage 3**：{提示词：主后端 = MediaPipe Gesture Recognizer，几何判据降级为对照/回退后端；拍手和横甩仍必须在 Presenter 层用关键点时序算。} **规则修正**：{提示词：突进应该是一只手突然朝一个方向大幅移动就行，如右手向右大幅移动就算右突进；攻击与走位不互斥。} **Debug HUD**：{提示词：先做 HUD 和报告草稿，采集留到我有空。} 模型在这些提示下完成了分层代码编写、机械拆分脚本、后端切换、规则修正与 17 套回归测试。所有代码均由模型在本地修改，用户逐项确认设计决策；未使用模型自动提交或推送。

**（3）报告撰写阶段。** {提示词：阅读课程要求 PDF，起草课程报告草稿，正文约 1000 字、不贴代码、含 UML 与截图、AI 使用披露；先做 HUD 和报告草稿，采集留到我有空。} 本报告的结构、UML 图与措辞由模型起草，用户需核对事实与分工后定稿。

**（4）使用边界。** 模型只用于代码编写、测试脚本、文档起草与方案论证；手势阈值来自用户真人采集数据与本地分析脚本，不来自模型臆测；所有对外发布与仓库推送由用户自行决定。
