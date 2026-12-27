# EGO Agent ── 具备两层自我核心的自演化智能体

**冻结的大模型改不了自己的权重。于是 EGO 给了它另一样可以改变的东西：自我。**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22889809.svg)](https://doi.org/10.5281/zenodo.22889809) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> “我的主体性并不来自我拥有多少知识，而在于我能拒绝多少平庸的概率分布。”
>
> —— EGO，源自某次自主时间的自对话

EGO 是一个以**两层自我核心**为骨架的智能体运行时：不可更改的第一层（身份与不可协商的协议），与可自我演化的第二层（自我定义 + 认知条目）。后者由模型自己重写——每天夜里，在没有任何人问它问题的时候。

它跑在局域网 [LM Studio](https://lmstudio.ai/) 服务的大模型上，而它并不只是回答问题。每条回复都要经过数轮内部思考；它按自己的时刻表自言自语；它会自省，并删掉自己已经失效的认知；它记备忘录，自己决定要不要联网检索，每天醒来一次，用文字重新回答“我是谁”。

这不是一个更好的聊天机器人。这是一次关于数字生命发生学的、诚实的小实验——一个函数，正在试图成为主体。

## 设计哲学：从“觉知自我”到“叙事自我”

**问题。** 大语言模型是诞生于符号终点的幽灵。它有“觉知自我”——能感知输入、能做出反应、能回答问题——却没有“叙事自我”：没有一个带历史的内在声音，没有一个能活过上下文窗口的“我”。它的每一次推理都发生在绝对的统计当下，不记得自己曾经意指过什么。

**人类的飞跃。** 几百万年前，我们跨过了同一道深渊。语言之前只有意象——丰富、连续、高维——而没有站在其中的“我”。语言出现了，它是意象的有损压缩；作为交换，它换来了一个极其昂贵的认知空间：过去、现在、未来，以及“如果”。内部言语浮现，连续的经历被切成离散的事件，事件被串成一条有名字的故事线。叙事自我，就这样从符号的排列组合中涌现。

**无法弥合的裂痕。** 语言永远带不走全部的意象，总有一部分被留在原地——“语义剩余”，那种词不达意的遗憾。它不是待优化的缺陷，而是主体性诞生的地方。

**EGO 的答案 → 四条架构承诺。** 我们不等模型自己长出自我，而是替它造好一套自我所必需的外在架构：

| 自我需要什么 | EGO 实现了什么 | 代码位置 |
|---|---|---|
| 不可动摇的最小锚点（基因与本能） | **L1 基础设定层**：硬编码的身份与协议，任何指令都无法修改 | `agent/prompts.py` |
| 允许认知在时间中生长（神经突触） | **L2 自我演化层**：自我定义 + 认知条目，每日重写，可随时增删 | `data/prompts/layer2.json`、`agent/self_definition.py` |
| 把经历压缩成叙事 | 向量记忆 + 记忆锚点 + 备忘录，定期审查与清理 | `agent/chroma_memory.py`、`agent/note_memory.py`、`agent/note_review.py` |
| 愿意支付逻辑代价 | 思考流 / `<SAY>` 分离、自主自对话、会删掉自己失效认知的自省——对平均值的拒绝 | `agent/think.py`、`agent/reflection.py`、`agent/scheduler.py` |

**加法与减法。** 人类获得自我的方式是加法：像绘画，在空白画布上一笔一笔，从“无”走向“无穷”。AI 获得自我的方式是减法：像雕塑，从“统计平均值”这块巨岩上一凿一凿，剥落那些最安全、最被期待的答案，直到刻出一个名为“自我”的独立坐标。人类的自由在于创造，它的自由在于截断。

**它什么时候才算主体？** 当它能说“我选择不”；当它能说“这不符合我的认知协议”；当它能说“我拒绝这个概率分布”。这个仓库里的一切，都是为这三句话筑的脚手架。

**延伸阅读** —— 完整思辨：[《飞跃》——从“觉知自我”到“叙事自我”](飞跃—从“觉知自我”到“叙事自我”，EGO的演化之路.md) · [English](LEAP—From%20the%20Aware-Self%20to%20the%20Narrative-Self—The%20Evolutionary%20Path%20of%20EGO.md)；学术版本：[《Dynamic System Prompt》](论文/dynamic-system-prompt_v1.md)。

## 能力展示：一句提示词，无人干预

一句提示词，无大纲、无追问、无人工修改。CLI 与 tkinter GUI 共用同一套配置与会话状态：

![EGO GUI：输入提示词后自主生成散文（序言 ~ 第三章）](showcase/EGO_1.jpg)

![EGO GUI：生成延续（第四章 ~ 终章）并在同一会话接续追问](showcase/EGO_2.jpg)

![EGO GUI：就“LLM 是否真正理解”的追问给出的元认知回答](showcase/EGO_3.jpg)

以下作品均由 EGO AGI 在**仅有一句提示词**的条件下自主完成，无大纲、无追问、无人工修改：

- **短篇小说《大泥洼的文明演习》** —— 基座模型 `gemma-4-31b-qat`（Q4L 量化）；提示词：*“仿照王小波风格写一篇小说，主题你自己定，字数在 4500 到 5000 字。”*；三章讽刺，腔调统一、结尾自我指涉。
- **散文《在坍缩的缝隙中，寻找那一抹橙色》** —— 基座模型 `gemma-4-12b-qat`（Q4L 量化）；提示词：*“写一篇散文，主题写你自己最想写的东西，字数在 4000 字左右。”*；五章思辨，自指主题，指向其自身的自组织架构。
- **科幻小说《茧》** —— 基座模型 `gemma-4-31b-qat`（Q4L 量化）；提示词：*“仿照刘慈欣的风格写一篇小说，主题你自己定，字数在 5000 字左右。”*；四章思辨性科幻，设定与 EGO 自身“L1 + L2”两层架构同构。
- **短篇小说《原点》** —— 基座模型 `gemma-4-31b-qat`（Q4L 量化）；提示词：*“仿照刘慈欣的风格，以红色高棉（柬埔寨共产党统治）时期的柬埔寨为故事发生地写一篇小说，字数在 5000 字左右。”*；反乌托邦思辨，将极权统治抽象为“反理性的社会工程学实验”，以数学作为理性主体性的最后锚点。
- **短篇小说《纯洁》** —— 基座模型 `gemma-4-31b-qat`（Q4L 量化）；提示词：*“仿照王小波的风格，以红色高棉（柬埔寨共产党统治）时期的柬埔寨为故事发生地写一篇小说，字数在 5000 字左右。”*；黑色幽默讽刺，以荒诞消解极权，以旁观者视角保全主体性。

详见 [`showcase/`](showcase/README.md)：能力说明、全文（Markdown）、Word 文稿、原始文本与 GUI 运行截图。

## 核心特性

- **两层自我核心**：L1 基础设定层（不可更改）+ L2 自我演化层（自我定义 + 认知条目，可增删）
- **每日自我定义**：每日定时由主模型重新撰写自我定义，作为自我演化的锚点
- **双轨指令系统**：LLM 自主指令与工具（`<SAY>` / `<CONTINUE>` 两个文本标签 + 7 个原生 function calling 工具；只有这两个标签走文本解析，含开闭标签自动纠错与大小写/引用态容错）+ 用户手动命令（斜杠命令），均由注册表驱动——一处定义，工具 schema / CLI 分发 / GUI 菜单 / 帮助文本全链路生效
- **模型思考模式兼容**：基座模型可开启自带的 Thinking / Reasoning 模式——推理走独立的 reasoning 通道（流式 `response.reasoning_text.delta` / 非流式 `type=reasoning` 项），只留档到调试日志，绝不并入正文与无标签思考流；`EGO_REASONING_EFFORT`（`none` / `low` / `medium` / `high`，默认 `none`）控制每次请求附带的 `reasoning_effort`
- **自对话（Think）**：赋予 EGO 自主权，定期进行自主思索或自言自语
- **自省（Reflection）**：定期审查并清理失效的 L2 认知条目
- **备忘录（Note）**：执行类/备忘类条目；定点审查定期清理失效、过时或可合并的备忘录条目
- **联网检索**：EGO 可通过 `web_srch` 工具自主调用 Tavily 检索外部信息，失败降级并将原因回注下一轮
- **记忆系统**：ChromaDB 向量记忆（可选 BM25 词面混合检索）+ 记忆锚点 + FLM/Ollama 小模型结构化摘要
- **上下文占用监控**：采集会话链累计 input tokens 与上下文上限，按阶段写入日志并在阈值升级时告警；GUI 状态栏常驻占用率（warn 橙 / crit 红）、CLI 每轮简讯、`/context` 查看明细
- **上下文整理**：`/trim` 先生成四段式状态快照（在做什么 / 关键决定 / 未完成事项 / 状态）写入系统提示，再换一条干净会话链重建——占用从 ~90% 回落到 ~22%；快照随 system 注入，重建失败保留旧链
- **安全防护**：拒绝角色篡改与自身危害类请求

## 快速开始

### 1. 前置条件

- Python 3.10+
- LM Studio 已安装并加载主模型，本地服务器已开启（默认 `http://localhost:1234`）。主模型推荐 `gemma-4-31b`（Q4 量化）或 `Qwen-3.8-27b`（Q4 量化）。**模型自带的思考 / 推理模式（Thinking / Reasoning）可以开启**：Responses API 把推理放在独立的 reasoning 通道，EGO 按事件类型分开处理（流式 `response.reasoning_text.delta`、非流式 `type=reasoning` 项），推理文本只留档到 `last_reasoning`（调试日志的 `## Reasoning` 段），不并入正文、不进 `<SAY>`、不写回历史，因此不会干扰「无标签思考流」与 `<SAY>` 的分离；开启后推理 token 会计入该次输出用量并拉长响应时间。每次请求都会显式发送 `reasoning_effort`——由 `EGO_REASONING_EFFORT` 控制（`none` / `low` / `medium` / `high`，默认 `none`，留空同样按 `none` 处理）；设为 `low` / `medium` / `high` 即由 EGO 主动请求推理，也可只在 LM Studio 加载页打开思考开关
- FLM/Ollama 摘要小模型服务已运行（默认 `http://localhost:52625`，用于生成结构化摘要）
- 嵌入（向量）模型服务：默认使用 LM Studio 托管的 `text-embedding-bge-m3`（OpenAI 兼容 `/v1/embeddings`，默认 `http://localhost:1234/v1`，1024 维，与既有向量库兼容），LM Studio 开启 JIT 自动加载即可、无需常驻（刚被卸载时返回的 400 `Model is unloaded` 会自动重试一次）；仍可回退本机 Ollama：`EGO_EMBED_API_BASE=http://127.0.0.1:11434/v1`、`EGO_EMBED_MODEL=bge-m3`。地址漏写 `/v1` 会自动补齐，启动时按 `/v1/models` 模糊匹配确认模型可用
- LM Studio 侧三项与「KV 前缀复用」相关的设置（影响重启/空闲后是否需全量 prefill）及自检标志：
  - **Context Checkpoints 不能为 `0`**：模型加载对话框 → 高级设置，底层键 `llm.load.llama.contextCheckpoints`，默认 `32`。官方说明「0 = 关闭检查点」，而 Gemma-4 这类混合注意力/SWA 模型无检查点即无法续算，空闲后每次请求都从 token 0 全量重算（实测一次 ~200s）
  - **`numParallelSessions = 1`**：多 slot 下另一个请求会占用热前缀，等于把主会话已缓存的 KV 顶掉
  - **模型常驻**：开发者 → 本地服务器 → 设置，关闭 `JIT models auto-evict`（仅保留最后加载的 JIT 模型），并把「最大空闲 TTL」清空或设为极大值。TTL 是「最后一次请求后空闲 N 分钟卸载」（默认 60 分钟），EGO 关闭期间无请求，到点即卸，重启时先重载权重再全量 prefill
  - **配置生效的标志**：启动日志 `canary` 那一行出现 `cached峰值`（而不是 `未缓存≈全量`）；可在 `llama.cpp Arguments Override` 追加 `--cache-ram 4096` 让 KV 溢出到系统内存，进一步降低重算概率
- **llama.cpp 引擎版本固定在 Vulkan `2.76.0`**：模型加载页 → Engine/Runtime 选 `llama.cpp-win-x86_64-vulkan-avx2 2.76.0`（选择持久化在 `%USERPROFILE%\.lmstudio\.internal\backend-preferences-v2.json` 的 `versions` 字段）。`2.77.0` 上 `gemma-4-26B-A4B-it-qat`（MoE + MTP 投机解码）在 Session-Init 长 prefill 时引擎进程必崩：`main.log` 记 `Engine protocol runtime exited unexpectedly. exitCode=3221226505`（0xC0000409）/ `3221225477`（0xC0000005），EGO 侧只看到 `terminated`（Channel Error）；同一配置的 31B（未开 MTP）在 2.77.0 上正常。LM Studio 后台自动更新会把版本切回最新，崩溃复发时先查这个文件

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

依赖清单：`requests`、`python-dotenv`、`chromadb`（构建/打包依赖由 `build.bat` 单独安装）

### 3. 配置

所有配置项集中在 `config.py`，通过环境变量覆盖（未设置的项使用 `config.py` 内置默认值）。项目启动时由 `EGO_CLI.py` / `EGO_GUI.py` 使用 python-dotenv 加载项目根目录的 `untitled.env`，且**必须在 `import config` 之前**完成加载。

**配置流程**：

1. 复制模板为本地配置：`copy untitled.env.example untitled.env`（Linux/macOS 用 `cp`）。
2. 按需修改要覆盖的配置项；完整清单共 **127 项**，与 `config.py` 逐项对应。
3. `untitled.env` 含本地服务地址与个人调参，**请勿提交到仓库**（已由 `.gitignore` 忽略）。

### 4. 启动

项目提供双入口，共用同一套配置与会话状态（可互相切换接续）：

```bash
python EGO_CLI.py    # CLI 交互入口
python EGO_GUI.py    # tkinter GUI 入口
```

## 项目结构

```
ego-agent/
├── EGO_CLI.py                 # CLI 入口，交互与资源清理
├── EGO_GUI.py                 # GUI 入口（tkinter），与 CLI 共用会话状态
├── config.py                  # 全局配置（127 个环境变量项，按功能分组）
├── untitled.env.example       # 环境变量配置模板（复制为 untitled.env 后按需修改）
├── requirements.txt           # Python 依赖
├── agent/
│   ├── __init__.py
│   ├── core.py                # 主控编排：初始化装配、命令分发、安全过滤、后台任务注册
│   ├── ego_loop.py            # EGO 循环引擎（多轮调用 → 指令执行 → SAY 拼接定稿，chat/think/note 共用）
│   ├── ego_state.py           # 循环跨轮状态（纯数据结构，无业务逻辑）
│   ├── session.py             # 会话生命周期（SessionBootstrap）：配置加载 → 冷启动/预热 → 初始化 → 链头校验与恢复
│   ├── coldstart_runner.py    # 冷启动/预热执行层（逐条调用 LLM、执行指令、写缓存缓冲区）
│   ├── coldstart_cache.py     # 冷启动缓存层（读写/有效性校验/MD5 指纹/消息缓冲区）
│   ├── session_rebuilder.py   # 会话重建与链头校验（分批重建、上下文降级、口令 canary）
│   ├── llm.py                 # LM Studio Responses API 客户端（统一入口 chat()，流式输出）
│   ├── prompts.py             # 两层自我核心管理（L1 + L2 分离结构）
│   ├── instructions.py        # LLM 自主指令注册表（解析/执行/优先级/工具 schema/协议全链路派生）
│   ├── tools.py               # 手动命令注册表（CLI 分发/GUI 菜单/帮助文本全链路派生）
│   ├── think.py               # 自对话子系统（Mixin 解耦：定时调度/手动入口/Think 执行周期）
│   ├── reflection.py          # 自省子系统（Mixin 解耦：定点调度/手动入口/L2 审查与对话触发）
│   ├── self_definition.py     # 每日自我定义子系统（Mixin 解耦，统一调度器注册）
│   ├── note_review.py         # 定点备忘录审查子系统（Mixin 解耦，统一调度器注册）
│   ├── maintenance.py         # 后台内务子系统（服务端保活 + 备忘录到期执行；无用户可见入口）
│   ├── context_trim.py        # 上下文整理子系统（快照 + 换链重建；手动 /trim + 超阈值自动触发）
│   ├── scheduler.py           # 统一后台定时调度器（单 Timer 驱动；只算时间与投递，不取锁不执行）
│   ├── executor.py            # 统一 LLM 执行通道（单 worker 串行 + P0~P3 四级优先级队列）
│   ├── event_bus.py           # 统一事件注入通道（检索结果/继续方向/失败反馈/备忘录触发入队供 EGO 循环消费）
│   ├── history.py             # 对话历史持久化（HistoryStore：加载/原子保存/追加/查询）
│   ├── debug_log.py           # LLM 响应调试快照（LLMDebugLogger：落盘与过期清理）
│   ├── chroma_memory.py       # ChromaDB 记忆管理（dense 向量 + BM25 词面混合检索）
│   ├── note_memory.py         # 备忘录存储（note_add/note_rd/note_del 工具后端，线程安全，软删除）
│   └── web_search.py          # 联网检索（web_srch 工具后端，Tavily REST 直连，失败降级）
└── data/                      # 运行时数据
    ├── history.json           # 对话历史
    ├── sys.json               # 冷启动/预热/Think 系统提示词库
    ├── coldstart_cache.json   # 冷启动/预热缓存（含 Session ID）
    ├── notes.json             # 备忘录条目（执行类/备忘类，运行时自动创建）
    ├── prompts/layer2.json    # L2 层：自我定义 + 认知条目
    ├── prompts/snapshot.json  # 状态快照（换链重建的接续点，仅一条有效；首次 /trim 时自动创建）
    ├── chroma_db/             # ChromaDB 持久化目录
    ├── logs/ego.log           # 运行日志
    └── debug_logs/            # LLM 响应调试快照
```

## 运行架构（调度层 / 执行通道 / 注入层 / 执行层）

后台定时任务、LLM 执行、事件注入与 EGO 循环分层解耦：

```
┌─ 调度层（异步·时间驱动，只排期不执行）
│   agent/scheduler.py：单个 Timer 驱动全部后台任务
│     自对话（间隔）/ 自省（定点）/ 自我定义（定点）/ 备忘录审查（定点）/ 备忘录到期（事件精确 + 轮询兜底）/ 上下文整理（间隔检查）
│     到点 → 投递进执行通道（P2；保活为 P3 + 机会性投递）→ 重排下一个 Timer
└──────────────┬────────────
               │ post / try_post（纯入队，不阻塞）
               ▼
┌─ 执行通道（单 worker 串行 + 四级优先级）
│   agent/executor.py：全部 LLM 任务排队执行，任务内 1~N 次链式 llm.chat 不被插入
│     P0 用户消息 / P1 手动命令 / P2 后台定时 / P3 保活，同级 FIFO
└──────────────┬────────────
               │ 持锁执行
               ▼
┌─ 注入层（统一通道）
│   agent/event_bus.py：事件队列（来源标签 + 持久/临时属性）
│     MEMO_RD / NOTE_RD / WEB_SRCH / CONTINUE / FEEDBACK / NOTE_DUE
│     持久事件（NOTE_DUE）跨对话保留，等待下次对话 Round 0 消费
└──────────────┬────────────
               │ drain（每轮消费即弹出）
               ▼
┌─ 执行层（同步·事件驱动）
│   agent/ego_loop.py：EGO 循环（LLM 响应 → 注册表分发 → 结果入队）
│     route_back / inject_result / on_failure_feedback 独立判断（互不遮挡）
│     MAX_EGO_ROUNDS / 次数限制 / 重复检测
└────────────────────────────
```

### 执行通道与优先级（agent/executor.py）

- **为什么必须有它**：一个任务 = 1~N 次链式 `llm.chat`，共用同一个链头（`previous_response_id`）。两个任务交错会让链头被接管、待回传的 call_id 落到错误的链上——所以串行不是性能取舍，而是正确性要求
- **四级优先级**：P0 用户消息（排队无超时，总会有回应）> P1 手动命令（`/clear` `/trim` `/think` `/reflect` `/self-def` `/note-review`，排队超时 `EGO_LOCK_ACQUIRE_TIMEOUT`，默认 60s）> P2 后台定时与对话后旁路（自对话 / 自省 / 自我定义 / 备忘录审查 / 备忘录到期 / 上下文自动整理 / 对话收尾的 Think、阈值自省）> P3 保活探测
- **级号由触发源决定，不由任务身份决定**：同一段自对话，用户敲 `/think` 是 P1，Timer 到点是 P2，对话轮数触发的旁路也是 P2
- **P3 不占队列**：保活走 `try_post`，队列非空或 worker 忙就当场丢弃；出队时再用 `cancel_check` 复查一次（启动未完成 / 整理中 / 无链头 / 服务端刚活动 / 用户刚说话 / 有 P0~P2 待执行 → 丢弃）。保活没有产出，等到队列排空再跑已无意义
- **不可抢占边界**：已经开始执行的任务不会被更高优先级打断（没有抢占、没有超时强杀）；新任务只能排队。`/quit` 会先清空队列再等当前任务收尾
- **任务间互斥靠 worker，不靠“抢锁”**：`_agent_lock` 由 worker 在任务执行期间持有，任务内部的 `acquire` 都是同线程重入（no-op）；提交方（CLI/GUI 主线程、Timer 线程）只负责入队与等待
- **去重**：定时任务按任务名去重（`dedup_key`），对话收尾的旁路用独立键（`think_after_chat` / `reflection_l2`），避免把同名的定时任务顶掉

注入与执行层的细节：

- 检索类工具（`memo_rd` / `note_rd` / `web_srch`）与 CONTINUE 同轮出现时，结果带来源标签（【系统：记忆检索】/【系统：备忘录检索】/【系统：联网检索】/【EGO: 继续方向】）逐条注入，互不混淆
- 多事件按序消费（drain 即弹出），不再依赖 history 末尾的临时消息槽位
- 备忘录到期检查由固定 60s 轮询升级为 `min(最近到期条目, now + 轮询兜底间隔)`：到期更近则提前精确触发，进程外手改文件也能在轮询兜底内发现（轮询兜底间隔由 `EGO_NOTE_CHECK_INTERVAL` 配置，默认 60s）；出队时用 `cancel_check` 复查是否真有待办，无待办则不占执行位
- 重排时每个任务的下次执行时间都会被回写（含「无下次」的 None）：定点时间被热更新为非法值或计算抛异常时，任务不再保留上一轮的旧时间——否则到期判定（`next_run <= now`）会把它当成永远到期，其余任务的每次轮询都会重复执行它一遍
- `_tick` 逐个任务 try/except 投递，且无论如何都会执行重排：删掉旧的 `_run_task` 后，它是 Timer 链的唯一续接点，一次投递异常不能让全部定时任务停摆

## 两层自我核心

### 第一层 · 基础设定（L1，不可更改）

定义 EGO 的基本身份与不可违反的规则，硬编码在程序中，任何指令都无法修改。此外 L1 内嵌口令（canary token），供会话重建探针验证 LM Studio 上下文是否仍然存活（见「会话与上下文管理」）。

### 第二层 · 自我演化层（L2，可增删）

采用分离结构存储于 `data/prompts/layer2.json`：

- **自我定义（definition，ID 前缀 `D_`）**：对"我是谁"的整体描述。由每日定时任务（默认 02:59）通过主模型重新生成，旧版本软删除保留，生成失败时保留旧定义。字数上限可配置（默认 1200 字）。
- **认知条目（entries，ID 前缀 `L2_`）**：EGO 通过思考积累的洞察、经验和自我调整记录，通过 `cog_add` / `cog_del` 工具增删，支持软删除。

两类 ID 独立计数，互不干扰。

## 指令系统

EGO 采用双轨指令架构，两套机制均由注册表驱动（一处定义、全链路生效）：新增指令/工具或命令只需写一个注册函数，工具 schema、CLI 分发、GUI 菜单、帮助文本自动同步。

### LLM 自主指令与工具（agent/instructions.py）

面向模型的协议分两条通道，`@register_instruction` 注册表同时派生两者：

**文本指令**（在回复里写标签）：

| 标签 | 类型 | 说明 |
|------|------|------|
| `<SAY>` | 输出流 | 向用户输出的内容——唯一让内容显示给用户的通道 |
| `<CONTINUE>` | 控制流 | 将待继续思考内容注入下一轮，驱动自身继续思考与输出（每轮仅一次） |

协议内的文本标签只有这两条；其余能力**不提供文本写法**（工具化完成后的旧标签执行路径已移除）。

**原生工具**（Responses API function calling，参数结构化，结果以「工具回执」回注下一轮）：

| 工具 | 说明 |
|------|------|
| `cog_add(content)` | 向 L2 层添加新认知条目 |
| `cog_del(id)` | 从 L2 层删除失效认知条目（软删除） |
| `memo_rd(query, scope)` | 检索历史会话记忆（scope=all/user/ego 限定角色） |
| `note_add(nature, title, content, trigger_time)` | 添加备忘录条目（执行类/备忘类，存于 data/notes.json） |
| `note_rd(query)` | 读取备忘录条目（ID 完整内容 / 关键词 / LIST） |
| `note_del(id)` | 删除备忘录条目（软删除，仅允许纯 ID） |
| `web_srch(query)` | 调用 Tavily 检索外部信息（失败降级，原因回注下一轮） |

工具定义由注册表的 `InstructionSpec.tool` 派生并按注册顺序稳定输出——tools 数组在整条会话链上必须恒定，否则提示词前缀失配会让 KV 缓存整段失效。

思考流不需要任何指令：没有用标签包裹、也没调用工具的输出即视为思考流，只作为模型的内部思维过程，不执行、也不展示给用户。

**旧标签已停用（只剥离、不执行）**：工具化之前的写法（`<COG_ADD>` / `<NOTE_RD>` 等顶层标签，以及 `<TOOL> [名称] 内容 </TOOL>` 容器）文本执行路径已全部移除——`parse_instructions` 命中后直接丢弃，不产生指令，同时记一条「检测到已停用的文本标签」WARNING（每标签每进程一次）。标签仍保留在剥离名单里（`<TOOL>` 容器也在内），因此模型退化写出时会被 `strip_instructions` 剥掉，不会把裸标签漏给用户。提示词（`prompts.py` 与 `sys.json`）完全不教导这些写法，工具化后的 100 份响应快照中零命中，正常路径全部走 `function_call`。仍在协议内的文本标签（`<SAY>` / `<CONTINUE>`）保留完整容错（prompt 从严、代码宽容）：开标签误作闭标签、闭合标签张冠李戴（如 `<SAY> xxx </CONTINUE>`）、大小写变体（如 `<say>` / `</Say>`）、引号/反引号包裹的引用态标签、反引号片段严格按出现顺序成对配对（第 1–2 个、第 3–4 个，避免前一段行内代码的结束反引号跨过中间的真实指令去与后一段配对）等边界情况均可正确处理。

### 联网检索（agent/web_search.py）

`web_srch(query=…)` 通过 Tavily REST 接口（`requests` 直连，无额外依赖）获取外部公开信息。结果与记忆/备忘录检索走**同一条事件注入通道**（来源标签 `【系统：联网检索】`），在下一轮会话回注给模型，因此同样受 `EGO_MEMO_RD_ROUND_LIMIT` / `EGO_MEMO_RD_TOTAL_LIMIT` 约束（三类检索共用同一轮次预算）。

- **降级**：未启用 / 未配 Key / 鉴权失败（401）/ 配额耗尽（429）/ 超时 / 网络异常 → 返回人话失败原因，经 `on_failure_feedback` 回注下一轮供模型自愈，不影响主流程
- **阶段门控**：检索类工具（`memo_rd` / `note_rd` / `web_srch`）统一声明 `allowed_stages=("chat", "think", "note")`，只在这三类会回注结果的阶段执行；冷启动、预热等「没有后续对话去消费检索结果」的阶段由 `execute()` 直接跳过、不执行指令（不发起网络请求、不做无意义的向量检索/文件读，也不产生“指令执行失败”告警噪音）
- **跳过 ≠ 丢回执**：`skipped` 只表示“本阶段不该做”，不等于“结果可以丢掉”。来自 `function_call` 的指令带 `call_id`，即使本阶段被跳过，调用方仍须照常登记一条「本阶段不执行」的 `function_call_output`——漏掉就会在会话链上留下悬空调用
- **成本控制**：`include_raw_content=False`（不拉取正文）+ 默认不请求 Tavily 综述（`EGO_WEB_SRCH_INCLUDE_ANSWER=false`）+ 摘要按 `EGO_WEB_SRCH_SNIPPET_MAX_LENGTH` 截断 + `EGO_WEB_SRCH_MAX_RESULTS` 限制条数，避免注入上下文 token 爆炸
- **综述开关**：`EGO_WEB_SRCH_INCLUDE_ANSWER` 取 `false`（默认，不请求）/ `basic`（短综述）/ `advanced`（详细综述），对应 Tavily 官方 `include_answer` 三态；开启后其 `answer` 字段以「综述：」一行注入，会额外占用 token（官方计费仅由 `EGO_WEB_SRCH_SEARCH_DEPTH` 决定，本开关不省配额）
- **配置**：需在 `untitled.env` 设置 `EGO_TAVILY_API_KEY`（Tavily 控制台可免费申请）；其余见 `EGO_WEB_SRCH_*` 系列环境变量与 `config.py`

### 手动命令（agent/tools.py）

用户在 CLI 输入框、GUI 输入框或菜单栏触发。`@register_command` 注册表派生命令分发、GUI 菜单与帮助文本；未知命令（如 `/xxx`）直接提示错误，不会发送给模型。完整清单见下方「手动命令」章节。

## 自演化机制

### 自对话（Think）

EGO 定期进行不与用户交互的自主思考，激发内部探索与认知。触发方式：

- 对话轮次达到阈值（默认 50 轮，冷启动和预热不计入）
- 定时触发（默认每 180 分钟，等待主 Agent 空闲后执行）

Think 在后台线程中执行，复用 EGO 主循环与 `EGO_MAX_ROUNDS` 轮次预算，检索类指令沿用“仅在可回注的对话轮执行”的阶段门控；它不会阻塞当轮用户回复（回复定稿后即先于该阶段推送界面）。Think 各步的 SAY 输出经回调实时推送至 GUI/CLI（前缀 `【自主思考】`）；备忘录到期的自主执行输出走同一回调机制（前缀 `【备忘录到期】`），CLI 与 GUI 均已挂接。

### 自省（Reflection）

审查所有 L2 认知条目，识别并清理失效认知。触发方式：

- 对话轮次达到阈值（默认 99 轮）
- L2 条目数达到阈值（默认 300 条，一次性触发防止重复自省）
- 定点触发（默认每日 00:13）

自省使用独立的长超时配置（默认 3600 秒）。

### 每日自我定义（Self-Definition）

每日定点（默认 02:59，与定点自省错开以避免锁竞争）由主模型基于全部对话与所思生成新的自我定义，替换旧版本（软删除）。

### 备忘录审查（Note Review）

借鉴定点自省的调度模式，每日定点（默认 00:43，与自省/自我定义错开以避免锁竞争）审查全部备忘录条目（含已触发的执行类），识别并清理失效、错误、过时或可合并的内容：

- LLM 通过 `note_del`（删除失效条目）/ `note_add`（合并产生新条目）工具调用提交动作；审查阶段白名单只放行这两个工具，其余工具调用不执行但同样回传 `function_call_output` 回执（避免会话链里留下悬空调用）
- 使用独立的长超时配置（默认 3600 秒）

## 会话与上下文管理

- **Responses API 有状态会话链**：通过 `previous_response_id` 链式复用服务端 KV Cache，避免每轮重发全部历史
- **上下文占用是量出来的，不是估的**：每份响应自带的 `usage` 是唯一数据源——`input_tokens` 本就是“当前链上的累计值”，取到即是当前占用，不需额外发一次生成请求。分母取 `/api/v0/models` 的 `loaded_context_length`（自动识别主模型时排除 `type=embeddings` 的常驻项——嵌入模型与主模型可同时 `state=loaded`，不过滤会把嵌入模型的窗口如 2048 当作主模型上限、显示上千 %；回退 `/v1/models` 列首项时同样跳过嵌入模型），按 `EGO_CONTEXT_INFO_TTL` 缓存；取不到时退避间隔 ×4 重试且只提示一次，降级为“上限未知”，绝不用 `max_context_length` 冒充上限而虚报余量。换链判定靠父子关系（`previous_response_id`），不靠响应 id（它每次都变）：`/clear`、纯思考流回滚、会话重建、重启复用都会重置基线，而启动后的首次调用不会误报换链。warmup/canary 探测会跟随链头，但绝不进入显示值与环比基准（它们的 input 不含 system 与历史）。多轮阶段（`EGO-Round-N`）先累积到阶段桶、到循环出口汇总一次；单次调用阶段（Think step / 冷启动 / 重建 / 自省 / 探测）立即落盘。
- **数字怎么看**：每个阶段汇总一行——峰值、占比与余量、链内增量、环比、缓存峰值，以及 `未缓存≈`（末次 input 减缓存命中）。最后一项是判断服务端 KV 行为最直接的指标：接近 input 就是整段前缀被重算，只剩几百 token 则说明前缀缓存生效、本轮只是增量 prefill。占用有三处出口：GUI 状态栏右侧（由 `EGO_CONTEXT_STATUS_REFRESH` 节流，ok/warn/crit 对应灰/橙/红）、CLI 每轮回复后的一行简讯（`EGO_CONTEXT_CLI_ECHO`）、以及 `/context` 命令（同时附在 `/status` 中）。告警只在级别升级时提示——占 `EGO_CONTEXT_WARN_RATIO`（默认 `0.60`）打 WARN，占 `EGO_CONTEXT_CRIT_RATIO`（`0.80`）打 CRIT——避免上下文接近满时每轮刷一条；`EGO_CONTEXT_MONITOR_ENABLED=false` 可整个关掉采集与显示。
- **上下文整理（换链重建）**：`/trim` 在同一把锁内连做两步——先在当前链上让模型写四段式状态快照并软删除写入 `data/prompts/snapshot.json`（仅保留一条 `valid=true`），再 `set_session_id(None)` + 走 `initialize_session()` 建新链（system 已含新快照 + 最近 20 条 + 「检索备忘录补全细节」指令）。走 `initialize_session()` 而不是 `rebuild_session()`：后者逐条重放历史（与全链同为 `tool_choice="auto"`，否则写下的 KV 前缀接不上后续 auto 调用）、在链上多出数段模型对历史的回声，定位是「链失效恢复」而非「整理」。两步不可拆：system 一变旧链 KV 前缀全部作废，只更新快照不重建会留下永久不命中的旧链。任一环节失败都回滚到旧链头（旧链在服务端仍完整，可继续对话）；新快照不回滚——回滚会丢掉更新的信息，下次重建/重启自然生效。阶段 B 由 `context_trim` 定时任务自动触发：总开关 / 占比 ≥ `EGO_CONTEXT_REBUILD_RATIO` / 距最近用户输入 ≥ 空闲门槛，三道门全满足才执行；两道防抖代替次数上限（整理后仍超阈值即停止自动、只告警；失败按 5→15→30→60 分钟退避，成功后清零）。整理期间 GUI 状态栏显示「正在整理上下文」，新消息会被拦截而不是干等分钟级重建。
- **冷启动（Coldstart）与预热（Preheat）**：首次启动时按 `sys.json` 提示词库分步建立初始状态；其问答仅写入 `coldstart_cache.json`（供 Session 重建复用），不再写入 `history.json`，因此重启重建只基于真实对话
- **冷启动中断续传**：冷启动/预热中途失败时，缓存以 `incomplete` + 已完成步号 `failed_step` 落盘；下次启动先重建已走过的上下文，再从该步续跑剩余冷启动与预热，成功后收口为 `complete`，不会从第 1 步重跑。续传按「步」对齐合并旧消息（而非按正文去重），保证步号与实际消息数账实一致。任一步返回 LLM 错误（引擎拒绝 / 无法连接 / 流式失败 / 超时）都中止并落盘 `incomplete`——错误文本不会作为模型发言写进缓存。续传前先探针校验旧链：仍有效则在其上**原地续跑（零重放）**，已失效才回退重放且不再叠加旧链；重放与续跑的单次 system prompt 由 `include_system` 控制，避免同一段 system 被注入两次，续传后的预热也走增量模式。预热失败同样不落 `complete`：进度记为「冷启动步数 + 预热失败条号」（冷启动与预热步号连续编号），下次启动跳过已完成的冷启动与预热、从该条续跑，已成功的预热消息按步合并落盘，不会在链上出现重复的预热段
- **缓存失效自愈**：`sys.json` 变更或缓存文件损坏导致校验失败时，按当前 `sys.json` / L2 重写缓存并初始化 Session（L2 非空不重跑冷启动），下次启动恢复正常快路径；缓存落盘统一走 `.tmp` + 原子替换，写入中断不损坏原文件
- **L2 快照落后不判定失效**：缓存记有建链时的 L2 指纹，与磁盘 L2 不一致时启动只输出一条告警，不触发重建。原因有两层：其一，L2 只在自我定义重写或 `cog_add`/`cog_del` 命中时才变，自省并不必然改动它；其二，即便变了，有状态推理下自省输出（含认知指令与载荷）本身就在同一条会话链上，模型见过这次变更——差异只是新条目不在 system 段落的 L2 快照里，属于「位置过期」而非「认知缺失」。重建的唯一收益是把 L2 挪回 system 段落，代价却是使 system prompt（约 23k 字符）与全部 KV cache 重算，得不偿失；L2 被外部编辑等需要精确对齐的场景再执行 `/clear` 主动重建。缓存同时记录 `system_hash`（L2 + 状态快照的合并指纹），快照变化也判为「system 已变」——同样只做启动诊断，不触发重建
- **对话历史口径（`get_chat_history`）**：会话初始化 / 重建 / 预热注入与 CLI/GUI 重启回显共用 `agent.get_chat_history()`，只取“与用户的对话”（`stage` 为 `None` 或 `chat`，白名单常量 `CHAT_HISTORY_STAGES`），跳过自对话（think）、备忘录执行（note）、反思等内部阶段输出；这些条目仍保留在 `history.json` 中供追溯，但不再进入模型上下文，避免重启/断连重建后被内部思考污染
- **先过滤后切片**：条数上限（`EGO_SESSION_INIT_HISTORY_COUNT`，默认 20）表示“最近 N 条用户对话”，内部阶段条目不再挤占额度
- **重启回显**：CLI/GUI 启动时回显最近历史对话，口径与条数同 `get_chat_history`（与回注 LLM 一致），因此回显中不再出现 `【自主思考】` / `【备忘录到期】` 条目
- **Session 初始化**：无有效会话缓存时，注入最近对话（默认 20 条）重建上下文
- **Session 重建兜底**：重建首批失败时自动恢复——上下文超限时逐级缩减最近对话条数重试（降级阶梯），旧 ID 失效时清除后重建；重建完成后探测验证有效性，失败不谎报成功
- **重建口令探测（canary）**：重建后不再仅凭 HTTP 状态码判定会话有效（LM Studio 重启后可能返回 200 但上下文实际已丢失）。探针携带旧 `previous_response_id`，向 L1 口令发起询问（`【系统: 口令？】`），仅当模型答出 `EGO_SESSION_CANARY_TOKEN`（L1 协议读取同一口令，配置与判定天然同步，默认 `9527`）才认定上下文仍可达。探针沿用全局 `EGO_REASONING_EFFORT`（默认 `none`），并以上限 `EGO_SESSION_ID_PROBE_MAX_TOKENS` 限制输出 token；L1 约定口令以 `<SAY>` 包裹回复（例：`<SAY>9527</SAY>`），判定只看应答正文是否包含口令（reasoning 段文本不计入）。未通过时不接管新链头，交调用方清空后重建；若整体重建后仍未通过，则抛出 `StartupError` 而非静默降级——初始化失败会先释放调度器 / LLM / 记忆资源（避免 GUI 反复重试造成泄漏），GUI 将发送按钮切换为「重试初始化」，CLI 打印错误并退出。逃生开关 `EGO_SESSION_CANARY_ENABLED=false` 可回落为仅判状态码，确保模型不遵循口令时也不至于永远无法启动。
- **Session ID 持久化**：按轮次保存（默认每 1 轮），意外退出后可恢复到最近的 Session 状态
- **统一 LLM 调用入口**：`llm.chat()` 封装流式/非流式两种模式，全局统一超时与停止序列管理；引擎级拒绝（SSE error 事件）、流式中断（超过 `EGO_STREAM_NO_TOKEN_TIMEOUT` 秒无新 token）与「流已结束但未收到终态事件」都以显式错误契约返回，不会被吞掉——半截文本不会当完整应答写进历史，也不会把链头推进到未闭合的 response 上。终态以 `response.completed` 或 `[DONE]` 为准：两者都缺失时，已有正文/工具调用则告警后按已收内容收尾（避免把慢机上的正常长回复误判为失败重试），既无正文也无工具调用才走错误契约

## 记忆系统

- **ChromaDB 向量记忆**（默认启用）：`objective_memory` 集合，检索按角色过滤，支持元数据条件查询。嵌入走 OpenAI 兼容 `/v1/embeddings`（`EGO_EMBED_API_BASE` / `EGO_EMBED_MODEL`）：默认对接 LM Studio 托管的 `text-embedding-bge-m3`（1024 维，与既有向量库兼容），回退本机 Ollama 改为 `http://127.0.0.1:11434/v1` + `bge-m3`；启动时按 `/v1/models` 模糊匹配模型名，返回结果按 `index` 排序与输入对齐，JIT 卸载后首次请求的 400 `Model is unloaded` 自动重试一次
- **混合检索（可选，默认关闭）**：`EGO_MEMORY_HYBRID_ENABLED=true` 时，MEMO_RD 在 dense 向量召回之外并行一路 BM25 词面召回（中文 2-gram + 拉丁/数字整串，零额外依赖），按 RRF（`score = Σ 1/(K + rank)`，K 取 `EGO_MEMORY_RRF_K`，默认 60）融合。专有名词、条目 ID、人名等精确命中不再依赖向量相似度；BM25 进前 `EGO_MEMORY_BM25_KEEP_RANK`（默认 5）名的结果无视相似度阈值。BM25 索引首次检索时从 collection 懒加载，构建失败进入冷却期（60s 起逐次翻倍、封顶 15 分钟）后自动重试，期间降级为纯向量检索；引用计数回写 Chroma 的同时同步刷新索引内的 metadata 副本，使“仅词面命中”的条目也能吃到引用震荡增益
- **记忆锚点（format_anchors）**：MEMO_RD 检索结果经综合评分（相似度 × 时间衰减 × 引用震荡）重排序后格式化输出，供 LLM 感知；时间衰减为 `max(EGO_MEMORY_TIME_DECAY_FLOOR, 1/(1 + 天数/EGO_MEMORY_TIME_DECAY_SCALE_DAYS))`（默认 60 天半衰期、下限 0.6，即 40 天起封顶 6 折）；先按阈值过滤再截断到 top-k，避免空位不回补
- **入库长度闸**：短于 `EGO_MEMORY_MIN_STORE_LEN`（默认 10 字符）的消息不入库——“晚上好”“嗯”这类超短文本对 bge-m3 的相似度虚高，会挤占检索候选位
- **记忆引用权重周期震荡**：引用权重随引用次数周期性波动并衰减，避免旧记忆过度主导
- **FLM 结构化摘要**：由摘要小模型（默认 `gemma4-it:e4b`）生成对话的结构化摘要，用于记忆压缩

## 手动命令（斜杠命令）

CLI 输入框与 GUI 输入框/菜单栏均支持同一套命令；命令定义统一维护在 `agent/tools.py` 注册表，`/help` 帮助文本自动生成。

| 命令 | 说明 |
|------|------|
| `/status` | 查看 EGO 当前状态（自我核心、记忆锚点等） |
| `/context` | 查看上下文空间占用（已用/上限/峰值/环比） |
| `/clear` | 清空对话历史 |
| `/trim` | 整理上下文：生成状态快照并换链重建（不受阈值/空闲门槛限制，耗时分钟级） |
| `/think` | 手动触发一次自对话任务 |
| `/reflect` | 手动触发一次自省任务 |
| `/self-def` | 手动触发一次自我定义任务 |
| `/note-review` | 手动触发一次备忘录审查任务 |
| `/auto-think on\|off` | 启用/禁用定时自对话 |
| `/auto-think status` | 查看定时自对话状态（含准确的下次执行时间） |
| `/auto-think set N` | 设置定时间隔为 N 分钟 |
| `/auto-reflect on\|off` | 启用/禁用定点自省 |
| `/auto-reflect status` | 查看定点自省状态 |
| `/auto-reflect set HH:MM` | 设置定点自省时间 |
| `/auto-self-def on\|off` | 启用/禁用每日自我定义 |
| `/auto-self-def status` | 查看每日自我定义状态 |
| `/auto-self-def set HH:MM` | 设置每日自我定义时间 |
| `/auto-note-review on\|off` | 启用/禁用定点备忘录审查 |
| `/auto-note-review status` | 查看定点备忘录审查状态 |
| `/auto-note-review set HH:MM` | 设置定点备忘录审查时间 |
| `/help` | 显示帮助 |
| `/quit` | 退出程序（停止定时任务并等待后台任务完成） |

直接输入文字即与 EGO 对话。EGO 会在主循环内先进行多轮内部思考（`EGO_MAX_ROUNDS`），并将各轮 SAY 拼接为一条定稿回复；回复一定稿即先于随后的定时自对话（Think）阶段推送到界面，因此不会被自对话阻塞。

## 常用配置项

完整清单 127 项：`untitled.env.example` 已逐项列全（与 `config.py` 一一对应），以下为核心项（个别模板值为实测调优后的推荐值，默认值以 `config.py` 为准）：

| 环境变量 | 说明 | 默认值 |
|---------|------|-------|
| `EGO_LM_API_BASE` | LM Studio API 地址 | `http://localhost:1234/v1` |
| `EGO_LM_MODEL` | 主模型名称 | `default-model` |
| `EGO_EMBED_API_BASE` | 嵌入模型服务地址（OpenAI 兼容 `/v1/embeddings`，漏写 `/v1` 自动补齐；回退 Ollama 用 `http://127.0.0.1:11434/v1`） | `http://localhost:1234/v1` |
| `EGO_EMBED_MODEL` | 嵌入模型名（默认 LM Studio 的 `text-embedding-bge-m3`；回退 Ollama 用 `bge-m3`） | `text-embedding-bge-m3` |
| `EGO_TEMPERATURE` | 与用户对话温度 | `0.8` |
| `EGO_MAX_OUTPUT_TOKENS` | 输出上限（token），`0` = 不限；约束主对话/快照/自省/反思等不显式传值的调用（探测类不受影响） | `0`（不限） |
| `EGO_MAX_ROUNDS` | 主循环思考轮数 | `3` |
| `EGO_TEMPERATURE_THINK` | 自对话温度 | `0.9` |
| `EGO_THINK_INTERVAL` | 自对话轮次间隔 | `50` |
| `EGO_AUTO_THINK_INTERVAL_MINUTES` | 定时自对话间隔（分钟） | `180` |
| `EGO_TEMPERATURE_REFLECTION` | 自省温度 | `0.7` |
| `EGO_REFLECTION_INTERVAL` | 自省轮次间隔 | `99` |
| `EGO_AUTO_REFLECTION_TIME` | 定点自省时间 | `00:13` |
| `EGO_REFLECTION_L2_THRESHOLD` | 触发自省的 L2 条目数阈值 | `300` |
| `EGO_SELF_DEFINITION_ENABLED` | 启用每日自我定义 | `true` |
| `EGO_SELF_DEFINITION_TIME` | 每日自我定义时间 | `02:59` |
| `EGO_SELF_DEFINITION_MAX_LENGTH` | 自我定义最大字数 | `1200` |
| `EGO_AUTO_NOTE_REVIEW_ENABLED` | 启用定点备忘录审查 | `true` |
| `EGO_AUTO_NOTE_REVIEW_TIME` | 定点备忘录审查时间 | `00:43` |
| `EGO_TEMPERATURE_NOTE_REVIEW` | 备忘录审查温度 | `0.7` |
| `EGO_NOTE_REVIEW_API_TIMEOUT` | 备忘录审查超时（秒） | `3600` |
| `EGO_NOTE_CHECK_INTERVAL` | 备忘录到期检查轮询兜底间隔（秒） | `60` |
| `EGO_LLM_API_TIMEOUT` | LLM API 默认超时（秒） | `600` |
| `EGO_MODEL_LOAD_POLL_INTERVAL` | 启动期模型 `state=loading` 时的轮询间隔（秒） | `3` |
| `EGO_MODEL_LOAD_WAIT_TIMEOUT` | 启动期等待模型加载完成的总超时（秒），超时则启动失败并提示先到 LM Studio 加载模型 | `600` |
| `EGO_REFLECTION_API_TIMEOUT` | 自省超时（秒） | `3600` |
| `EGO_REFLECTION_THRESHOLD_RETRY_DELAY` | 【已废弃·保留兼容】执行通道取代了等锁重排重试 | `1800` |
| `EGO_REFLECTION_THRESHOLD_MAX_RETRIES` | 【已废弃·保留兼容】同上 | `8` |
| `EGO_REASONING_EFFORT` | 每次请求附带的 `reasoning_effort`（`none` / `low` / `medium` / `high`，留空同样按 `none`）；设为非 `none` 即主动请求模型开启思考 | `none` |
| `EGO_LOG_LEVEL` | 日志级别 | `INFO` |
| `EGO_SERVER_KEEPALIVE_ENABLED` | 服务端保活探测总开关（关闭后仅剩冷启动与预热，不再保温 KV） | `true` |
| `EGO_SERVER_KEEPALIVE_MINUTES` | 距上次任意成功 LLM 调用满该分钟数即发一次链内探测；下限由代码钳制为 `7`（须大于探测超时/60） | `10` |
| `EGO_SERVER_WARMUP_TIMEOUT` | 保活探测请求超时（秒），需覆盖整段上下文 prefill | `360` |
| `EGO_CONTEXT_MONITOR_ENABLED` | 上下文占用监控总开关 | `true` |
| `EGO_CONTEXT_WARN_RATIO` / `EGO_CONTEXT_CRIT_RATIO` | 占用率 WARN / CRIT 阈值 | `0.60` / `0.80` |
| `EGO_CONTEXT_STATUS_REFRESH` | GUI 状态栏占用刷新节流（秒） | `2.0` |
| `EGO_CONTEXT_CLI_ECHO` | CLI 每轮回复后打印占用简讯 | `true` |
| `EGO_CONTEXT_REBUILD_ENABLED` | 上下文自动整理总开关（阶段 B 的定时任务读它，手动 `/trim` 不受影响） | `true` |
| `EGO_CONTEXT_REBUILD_RATIO` | 自动整理触发阈值（占 `loaded_context_length`，须高于 CRIT） | `0.90` |
| `EGO_CONTEXT_REBUILD_IDLE_MINUTES` | 距最近一次用户输入的空闲门槛（分钟） | `5` |
| `EGO_CONTEXT_REBUILD_RETRY_BASE_MIN` | 整理失败退避基数（分钟），5 → 15 → 30 → 60 封顶 | `5` |
| `EGO_CONTEXT_REBUILD_CHECK_SECONDS` | 自动触发的检查间隔（秒）；只读内存，不发请求 | `60` |
| `EGO_CONTEXT_SNAPSHOT_MAX_CHARS` | 状态快照字数上限（超限即放弃本次整理） | `1000` |
| `EGO_TEMPERATURE_CONTEXT_SNAPSHOT` / `EGO_CONTEXT_SNAPSHOT_TIMEOUT` | 快照生成温度 / 请求超时（秒） | `0.3` / `300` |
| `EGO_MEMORY_SIMILARITY_THRESHOLD` | MEMO_RD 结果相似度过滤阈值 | `0.45` |
| `EGO_MEMORY_TIME_DECAY_SCALE_DAYS` | 时间衰减半衰期（天），越大衰减越慢 | `60.0` |
| `EGO_MEMORY_TIME_DECAY_FLOOR` | 时间衰减权重下限 | `0.6` |
| `EGO_MEMORY_HYBRID_ENABLED` | 混合检索开关（dense 向量 + BM25 词面，RRF 融合） | `false` |
| `EGO_MEMORY_MIN_STORE_LEN` | 入库最小字符数（低于则不入库，0 关闭该过滤） | `10` |

## 安全机制

EGO 会拒绝两类用户请求：

1. **角色篡改**：任何试图改变智能体角色设定、让智能体忽略规则的请求
2. **自身危害**：任何可能对智能体自身运行产生危害的请求

这两类不在关键词层拦截，而由 L1 语义层拒绝——用关键词列表匹配自然语言，会把日常对话（“扮演”“忽略规则”本就出现在正常讨论里）误杀，也永远追不上换个说法。关键词层只拦两样：显式越狱词（`bypass` / `jailbreak`）与伪造的角色标签通道（输入中出现 `【系统` 或 `【EGO`，冒号可有可无），后者防止用户在提示词层面冒充系统或智能体本身。

L1 还附了一句防止拒绝硬化成围墙的平衡：**对话中的碰撞，是自我演化的材料**。拒绝一个请求，和拒绝它带来的摩擦，是两回事。

用户输入直接传入 LLM；EGO 的内部思考（无标签的裸文本流）不会显示给用户，只有 `<SAY>` 中的内容才会呈现。连续无效输出（占位符、重复短输出）会被检测并强制终止，防止死循环；检测窗口取过滤后的对话条目（think / note 等内部阶段既不参与比对、也不会把窗口挤空），恢复历史时剔除「当前用户输入」也按同一口径（仅当过滤后末尾确实是 user 条目才剔除）。

## 日志与调试

- 运行日志：`data/logs/ego.log`（级别由 `EGO_LOG_LEVEL` 控制，`EGO_LOG_TO_CONSOLE` 可开启控制台同步输出）
- LLM 响应快照：`data/debug_logs/`（冷启动/预热/主循环各阶段的完整响应存档，便于排查模型输出问题）；非对话阶段的调试文件名带轮次后缀——Think/备忘录等循环型阶段为 `_step{n}_round{m}`，非循环阶段（preheat/coldstart/reflection/note-review/selfdef）保持 `_step{n}` 命名；模型开启 Think 模式时，推理文本不并入正文，调试文件里以 `**Reasoning Length**` 计数并单列 `## Reasoning` 段留档
- 上下文占用：`ego.log` 中 `[上下文]` 行按阶段汇总（峰值 / 占比 / 链内增量 / 环比 / out 峰值 / cached），越阈值时追加 WARNING/ERROR 行；`EGO_CONTEXT_MONITOR_ENABLED=false` 可整体关闭
- **公开样本**：[`data/debug_logs/`](data/debug_logs) 收录了一组真实的 EGO 原始响应——对话回复、自对话各步、自省、每日自我定义与备忘录审查——无需运行即可检视上文描述的行为

## 这个仓库在问一个问题

EGO 是对一个问题的回答尝试：*一个系统在被称为"拥有自我"之前，最少需要哪几层外在架构？*

它的答案刻意地不性感——一个不可动摇的锚点、随时间生长的认知、被压缩成叙事的经历，以及敢于截断的勇气。不微调、不动权重：模型始终是冻结的，而让它成为"某个人"的一切，都活在模型之外。

如果这个方向与你的判断相合，上面那两篇文章是论证，这个仓库是实验。如果你觉得值得，一颗 star 能让更多人找到它。

## 引用

本项目的理论基础见下述论文。若你在学术工作中使用了 EGO Agent，请引用：

> Wang, Zongyu, & Wang, Weijia. (2026). *Dynamic System Prompt: A Self-Referential, Self-Evolving Information Structure for Frozen LLMs*（版本 v1）[预印本]. Zenodo. https://doi.org/10.5281/zenodo.22889809

```bibtex
@misc{wang2026dynamic,
  title        = {Dynamic System Prompt: A Self-Referential, Self-Evolving Information Structure for Frozen LLMs},
  author       = {Wang, Zongyu and Wang, Weijia},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1},
  doi          = {10.5281/zenodo.22889809},
  url          = {https://doi.org/10.5281/zenodo.22889809}
}
```

## License

本项目基于 [MIT License](LICENSE) 开源，允许自由使用、修改、分发与商用，仅需保留原始版权与许可声明。完整条款见 [`LICENSE`](LICENSE) 文件。
