"""
EGO Agent 全局配置
"""

import os
import sys

# ── 基础目录检测（Nuitka 打包兼容）──────────────
# Nuitka 用全局变量 __compiled__ 标记编译环境（并不设置 sys.frozen）；
# 打包后需用 sys.argv[0] 定位 .exe 所在目录；源码运行用 __file__ 定位项目根
if "__compiled__" in globals() or getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(os.path.abspath(sys.argv[0]))
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── 文件路径配置 ──────────────────────────────
HISTORY_FILE     = os.path.join(BASE_DIR, "data", "history.json")
PROMPTS_DIR      = os.path.join(BASE_DIR, "data", "prompts")
LAYER2_FILE      = os.path.join(BASE_DIR, "data", "prompts", "layer2.json")
# 状态快照（换链重建的接续点；结构与 layer2.json 的 definition 同构，仅一条 valid=true）
SNAPSHOT_FILE    = os.path.join(BASE_DIR, "data", "prompts", "snapshot.json")

# ── 日志配置 ──────────────────────────────
# 【新增】日志文件目录
LOG_DIR = os.path.join(BASE_DIR, "data", "logs")

# 日志级别：DEBUG < INFO < WARNING < ERROR < CRITICAL
# 可通过环境变量 EGO_LOG_LEVEL 自定义
LOG_LEVEL = os.getenv("EGO_LOG_LEVEL", "INFO")

# 是否同时输出到控制台（默认 False，只写入文件）
LOG_TO_CONSOLE = os.getenv("EGO_LOG_TO_CONSOLE", "false").lower() == "true"

# 日志文件格式
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# ── 主对话模型配置 ──────────────────────────────
LM_API_BASE      = os.getenv("EGO_LM_API_BASE", "http://localhost:1234/v1")
LM_MODEL         = os.getenv("EGO_LM_MODEL", "default-model")

# ── 摘要模型配置 ──────────────────────────────
SUMMARY_API_BASE = os.getenv("EGO_SUMMARY_API_BASE", "http://localhost:52625/v1")  #默认使用FLM
SUMMARY_MODEL    = os.getenv("EGO_SUMMARY_MODEL", "gemma4-it:e4b")
SUMMARY_TEMPERATURE     = float(os.getenv("EGO_SUMMARY_TEMPERATURE", "0.5"))
SUMMARY_MAX_TOKENS      = int(os.getenv("EGO_SUMMARY_MAX_TOKENS", "1024"))
SUMMARY_TIMEOUT         = int(os.getenv("EGO_SUMMARY_TIMEOUT", "120"))  # 秒
# 会话记录超过该字符数时先用 FLM 摘要再入库
SUMMARY_TRIGGER_LENGTH  = int(os.getenv("EGO_SUMMARY_TRIGGER_LENGTH", "1000"))
# FLM 摘要目标字符数
SUMMARY_TARGET_LENGTH   = int(os.getenv("EGO_SUMMARY_TARGET_LENGTH", "600"))

# ── 嵌入（向量）模型配置 ──────────────────────────────
# OpenAI 兼容 /v1/embeddings 接口；默认使用 LM Studio 托管的 bge-m3（1024 维，与既有向量库兼容）
# 回退本机 Ollama：EGO_EMBED_API_BASE=http://127.0.0.1:11434/v1、EGO_EMBED_MODEL=bge-m3
EMBED_API_BASE = os.getenv("EGO_EMBED_API_BASE", "http://localhost:1234/v1")
EMBED_MODEL    = os.getenv("EGO_EMBED_MODEL", "text-embedding-bge-m3")
# 模型检测 / 嵌入生成 HTTP 超时（秒）
EMBED_DETECT_TIMEOUT = int(os.getenv("EGO_EMBED_DETECT_TIMEOUT", "10"))
EMBED_TIMEOUT        = int(os.getenv("EGO_EMBED_TIMEOUT", "60"))

# ── 联网检索配置（WEB_SRCH 指令，Tavily REST 直连）─────────────
# 未启用 / 未配置 Key / 服务不可达 → 指令返回失败消息并回注 LLM，不影响主流程
WEB_SRCH_ENABLED  = os.getenv("EGO_WEB_SRCH_ENABLED", "true").lower() == "true"
# Tavily API Key（为空则指令明确报错，提示用户配置）
TAVILY_API_KEY    = os.getenv("EGO_TAVILY_API_KEY", "")
WEB_SRCH_API_BASE = os.getenv("EGO_WEB_SRCH_API_BASE", "https://api.tavily.com/search")
# 单次返回条数上限（越大注入 token 越多，建议 3~5）
WEB_SRCH_MAX_RESULTS = int(os.getenv("EGO_WEB_SRCH_MAX_RESULTS", "5"))
# 检索深度：basic | advanced（advanced 更准但更慢/更耗配额）
WEB_SRCH_SEARCH_DEPTH = os.getenv("EGO_WEB_SRCH_SEARCH_DEPTH", "basic")
# 是否请求 Tavily 额外生成"综述"（官方 oneOf: false | basic | advanced）
# false/0/no/off=不生成（默认，省 token 与延迟）；basic=短综述；advanced=详细综述
# true/1/yes/on 按 basic 处理（避免"写了 true 反而被关闭"的反直觉）；其余非法值回落 false
WEB_SRCH_INCLUDE_ANSWER = os.getenv("EGO_WEB_SRCH_INCLUDE_ANSWER", "false").strip().lower()
if WEB_SRCH_INCLUDE_ANSWER in ("true", "1", "yes", "on"):
    WEB_SRCH_INCLUDE_ANSWER = "basic"
elif WEB_SRCH_INCLUDE_ANSWER not in ("basic", "advanced"):
    WEB_SRCH_INCLUDE_ANSWER = False
WEB_SRCH_TIMEOUT = int(os.getenv("EGO_WEB_SRCH_TIMEOUT", "30"))  # 秒
# 单条摘要截断长度（控制注入上下文的 token 量）
WEB_SRCH_SNIPPET_MAX_LENGTH = int(os.getenv("EGO_WEB_SRCH_SNIPPET_MAX_LENGTH", "500"))

# ── API 超时配置（统一管理）─────────────────────────────
# 模型检测超时时间（秒）- 这个可以短一些
MODEL_DETECT_TIMEOUT = int(os.getenv("EGO_MODEL_DETECT_TIMEOUT", "30"))  # 默认 30 秒

# 启动期模型就绪检查（/api/v0/models 的 state）：目标模型必须为 loaded
# state == loading 时按该间隔轮询等待（秒）；加载 31B 级权重通常几十秒到数分钟
MODEL_LOAD_POLL_INTERVAL = int(os.getenv("EGO_MODEL_LOAD_POLL_INTERVAL", "3"))
# 等待模型加载完成的总超时（秒）：超时仍非 loaded 则启动失败，提示用户手动加载
MODEL_LOAD_WAIT_TIMEOUT = int(os.getenv("EGO_MODEL_LOAD_WAIT_TIMEOUT", "600"))

# LLM API 请求默认超时时间（秒）- 建议设置为较长的时间以应对复杂推理
LLM_API_TIMEOUT  = int(os.getenv("EGO_LLM_API_TIMEOUT", "600"))  # 默认 10 分钟
# 流式输出无Token默认超时时间（秒）
STREAM_NO_TOKEN_TIMEOUT = int(os.getenv("EGO_STREAM_NO_TOKEN_TIMEOUT", "600"))  # 默认 10 分钟

# ── Reasoning/Think 模式配置 ──────────────────────────────
# 每次请求携带的 reasoning_effort（基座模型支持 Think 模式时生效）
# 可选值："none"（不请求推理）, "low"（低）, "medium"（中）, "high"（高）
# 留空与未设置同样按 "none" 发送（llm.chat 兜底）；推理文本只留档，不进正文
REASONING_EFFORT = os.getenv("EGO_REASONING_EFFORT", "none")

# ── Responses API 优化配置 ──────────────────────────────

# 是否启用 Session 预热（默认禁用，可选关闭）
RESPONSES_API_WARMUP = os.getenv("EGO_RESPONSES_WARMUP", "false").lower() == "true"

# 首次请求时保留的最大历史轮数（用于延迟加载优化）
RESPONSES_API_MAX_INITIAL_ROUNDS = int(os.getenv("EGO_MAX_INITIAL_ROUNDS", "5"))

# 系统初始化温度（Session 建立时使用，较低以保证稳定性）
TEMPERATURE_INIT = float(os.getenv("EGO_TEMPERATURE_INIT", "0.3"))

# ── EGO 核心配置 ──────────────────────────────

# ── 冷启动/预热配置 ──────────────────────────────
# 冷启动温度（中等偏高，平衡创造性和稳定性）
TEMPERATURE_COLDSTART = float(os.getenv("EGO_TEMPERATURE_COLDSTART", "0.7"))
# 预热温度（较高，平衡创造性和准确性）
TEMPERATURE_PREHEAT = float(os.getenv("EGO_TEMPERATURE_PREHEAT", "0.7"))

# ── 与用户对话配置 ──────────────────────────────
MAX_EGO_ROUNDS   = int(os.getenv("EGO_MAX_ROUNDS", "3"))  # 思考深度（即轮次）
LM_TEMPERATURE   = float(os.getenv("EGO_TEMPERATURE", "0.8"))    # 与用户对话的温度，默认 0.8
# 输出上限（token）：0 / 留空 = 不注入（服务端默认，不限长，避免长文被截断）。
# /v1/responses 只认 max_output_tokens（max_tokens 被静默忽略），映射在 chat() 内完成；
# 该值只影响**不显式传值**的调用（主对话 / 快照 / 自省 / 反思 / 自我定义 / 备忘录审查），
# 预热探测与会话口令探测各自显式传小值，不受影响。
MAX_OUTPUT_TOKENS = int(os.getenv("EGO_MAX_OUTPUT_TOKENS") or 0) or None

# ── 定时自对话( THINK )配置 ──────────────────────────────
# 是否启用定时自动 Think（默认开启）
AUTO_THINK_ENABLED = os.getenv("EGO_AUTO_THINK_ENABLED", "true").lower() == "true"
# 自对话 温度（中等，模型隐状态自清理）
TEMPERATURE_THINK = float(os.getenv("EGO_TEMPERATURE_THINK", "0.9"))
# 定时 Think 间隔（对话轮次），默认 50 轮（冷启动和预热不计入）
THINK_INTERVAL   = max(1, int(os.getenv("EGO_THINK_INTERVAL", "50")))  # 默认 50 轮（钳制 ≥1 防除零）
# 定时 Think 间隔（分钟），默认 180 分钟
AUTO_THINK_INTERVAL_MINUTES = max(1, int(os.getenv("EGO_AUTO_THINK_INTERVAL_MINUTES", "180")))

# ── 定时自省( REFLECTION )配置 ──────────────────────────────
# 是否启用定时自动 REFLECTION（默认开启）
AUTO_REFLECTION_ENABLED = os.getenv("EGO_AUTO_REFLECTION_ENABLED", "true").lower() == "true"
# 自省 温度（较低，确保准确识别失效认知）
TEMPERATURE_REFLECTION = float(os.getenv("EGO_TEMPERATURE_REFLECTION", "0.7"))
# 定时 REFLECTION 间隔（对话轮次），默认 99 轮（审查所有 L2 认知条款）
REFLECTION_INTERVAL = max(1, int(os.getenv("EGO_REFLECTION_INTERVAL", "99")))  # 默认 99 轮（钳制 ≥1 防除零）
# 定点 REFLECTION 间隔（分钟），默认夜间零点
AUTO_REFLECTION_TIME = os.getenv("EGO_AUTO_REFLECTION_TIME", "00:13")

# L2 认知条目数量阈值，超过此数量时自动触发自省（防止条目过多导致模型卡死）
# 可通过环境变量 EGO_REFLECTION_L2_THRESHOLD 自定义
REFLECTION_L2_THRESHOLD = max(1, int(os.getenv("EGO_REFLECTION_L2_THRESHOLD", "300")))  # 默认 300 条（钳制 ≥1 防阈值恒真）

# 【已由执行通道取代】阈值触发反思的“等锁超时重排重试”：任务现在直接进 P2 队列，
# 队列本身就是排队，不再需要延迟重试链。两个键保留兼容（无使用者），不删是为了 env 不变。
REFLECTION_THRESHOLD_RETRY_DELAY = int(os.getenv("EGO_REFLECTION_THRESHOLD_RETRY_DELAY", "1800"))  # 默认 30 分钟
# 最大连续重试次数（同上，已无使用者，保留兼容）
REFLECTION_THRESHOLD_MAX_RETRIES = int(os.getenv("EGO_REFLECTION_THRESHOLD_MAX_RETRIES", "8"))

# 自省阶段超时时间/无Token输出超时时间（秒）- 反思需要审查所有 L2 条目，可能需要更长时间
REFLECTION_API_TIMEOUT = int(os.getenv("EGO_REFLECTION_API_TIMEOUT", "3600"))  # 默认 60 分钟

# ── 定点审查备忘录（NOTE_REVIEW）配置 ──────────────────────────────
# 是否启用定点备忘录审查（默认开启）
AUTO_NOTE_REVIEW_ENABLED = os.getenv("EGO_AUTO_NOTE_REVIEW_ENABLED", "true").lower() == "true"
# 定点审查时间（HH:MM），建议与 AUTO_REFLECTION_TIME / SELF_DEFINITION_TIME 错开，避免锁竞争
AUTO_NOTE_REVIEW_TIME = os.getenv("EGO_AUTO_NOTE_REVIEW_TIME", "00:43")
# 审查温度（较低，确保准确识别失效条目）
TEMPERATURE_NOTE_REVIEW = float(os.getenv("EGO_TEMPERATURE_NOTE_REVIEW", "0.7"))
# 审查阶段超时时间/无Token输出超时时间（秒）- 审查需要遍历全部备忘录条目，可能需要较长时间
NOTE_REVIEW_API_TIMEOUT = int(os.getenv("EGO_NOTE_REVIEW_API_TIMEOUT", "3600"))  # 默认 60 分钟

# ── 每日自我定义（SELF_DEFINITION）配置 ──────────────────────────────
# 是否启用每日定时自我定义（默认开启）
SELF_DEFINITION_ENABLED = os.getenv("EGO_SELF_DEFINITION_ENABLED", "true").lower() == "true"
# 每日定点更新时间（HH:MM），建议与 AUTO_REFLECTION_TIME 错开，避免锁竞争
SELF_DEFINITION_TIME = os.getenv("EGO_SELF_DEFINITION_TIME", "02:59")
# 自我定义最大字数
SELF_DEFINITION_MAX_LENGTH = int(os.getenv("EGO_SELF_DEFINITION_MAX_LENGTH", "1200"))
# 自我定义生成温度
TEMPERATURE_SELF_DEFINITION = float(os.getenv("EGO_TEMPERATURE_SELF_DEFINITION", "0.7"))
# 自我定义生成超时时间（秒）
SELF_DEFINITION_API_TIMEOUT = int(os.getenv("EGO_SELF_DEFINITION_API_TIMEOUT", "1800"))
# 自我定义字数弹性容忍系数（接受 MAX_LENGTH × 系数以内，避免轻微波动浪费调用）
SELF_DEFINITION_LENGTH_TOLERANCE = float(os.getenv("EGO_SELF_DEFINITION_LENGTH_TOLERANCE", "1.2"))

# ── 记忆引用权重周期震荡参数
# 周期长度（引用次数），默认30次完成一个完整周期
MEMORY_CITATION_CYCLE_LENGTH = max(1, int(os.getenv("EGO_MEMORY_CITATION_CYCLE_LENGTH", "30")))

# 振幅大小，默认0.8（增益范围 0.2~1.8，即最终倍数 0.6~2.0）
MEMORY_CITATION_AMPLITUDE = float(os.getenv("EGO_MEMORY_CITATION_AMPLITUDE", "0.8"))

# 衰减速率（引用次数），默认50（数值越大衰减越慢，波动持续时间越长）
MEMORY_CITATION_DECAY_RATE = max(1, int(os.getenv("EGO_MEMORY_CITATION_DECAY_RATE", "50")))

# 最小增益倍数，默认0.6
MEMORY_CITATION_MIN_BOOST = float(os.getenv("EGO_MEMORY_CITATION_MIN_BOOST", "0.6"))

# 最大增益倍数，默认2.0
MEMORY_CITATION_MAX_BOOST = float(os.getenv("EGO_MEMORY_CITATION_MAX_BOOST", "2.0"))

# ── ChromaDB 记忆配置 ──────────────────────────────
CHROMA_PERSIST_DIR = os.getenv("EGO_CHROMA_PERSIST_DIR", os.path.join(BASE_DIR, "data", "chroma_db"))
CHROMA_OBJECTIVE_COLLECTION  = os.getenv("EGO_CHROMA_OBJECTIVE_COLLECTION", "objective_memory")
CHROMA_RECALL_TOP_K = int(os.getenv("EGO_CHROMA_RECALL_TOP_K", "5"))

# 【已停用】LLM 生成停止序列
# 注意：不包含 "..." 等省略号，避免截断正常输出（如"请稍等..."）导致占位符循环
# 实测：LM Studio /v1/responses 静默忽略 stop 参数（带与不带输出逐字相同），
# 因此 agent/llm.py 不再将它写进请求体。保留本常量仅供切换到支持 stop 的后端时复用；
# 若需要真正在特定标记处停止，必须由客户端解析内容后主动中断。
LLM_STOP_SEQUENCES = ["\n\n\n"]

# ── 运行参数与输出清洗（原散落在逻辑中的魔法数字，统一集中配置）────────────
# 用户命令（/clear /think /reflect 等）在 P1 队列里的**排队超时**（秒）：
# 排超过这么久仍未轮到执行 → 直接提示“后台任务正在运行，请稍后再试”，不无限挂起
LOCK_ACQUIRE_TIMEOUT = int(os.getenv("EGO_LOCK_ACQUIRE_TIMEOUT", "60"))

# 对话历史最大保留条数，超出后只保留最近 N 条
HISTORY_MAX_ENTRIES = int(os.getenv("EGO_HISTORY_MAX_ENTRIES", "10000"))

# 后台会话入库（ChromaDB）待执行任务上限：单 worker 队列在服务变慢时若无限积压
# 会占内存，超出后丢弃最新任务并用日志警告（记忆为辅助功能，失败不影响主流程）
MEMORY_MAX_PENDING_STORES = int(os.getenv("EGO_MEMORY_MAX_PENDING_STORES", "50"))

# 输出清洗：移除占位符模式后剩余内容低于原文该比例则判为占位符输出
OUTPUT_CLEAN_RATIO_THRESHOLD = float(os.getenv("EGO_OUTPUT_CLEAN_RATIO_THRESHOLD", "0.3"))
# SAY 指令拼接输出的最大总长度（超过则截断后续 SAY，避免无限累积）
SAY_MAX_OUTPUT_LENGTH = int(os.getenv("EGO_SAY_MAX_OUTPUT_LENGTH", "2000"))
# 执行类备忘录到期检查轮询间隔（秒）
NOTE_CHECK_INTERVAL = int(os.getenv("EGO_NOTE_CHECK_INTERVAL", "60"))
# GUI 窗口最小尺寸（像素），防止用户缩得过小导致界面崩坏
GUI_MIN_WIDTH = int(os.getenv("EGO_GUI_MIN_WIDTH", "720"))
GUI_MIN_HEIGHT = int(os.getenv("EGO_GUI_MIN_HEIGHT", "520"))

# ── 轮次温度策略曲线（_compute_round_temperature）────────────
# 第 1/2/3 次 CONTINUE 的基础温度倍率
TEMP_ROUND_FACTOR_R1 = float(os.getenv("EGO_TEMP_ROUND_FACTOR_R1", "1.2"))
TEMP_ROUND_FACTOR_R2 = float(os.getenv("EGO_TEMP_ROUND_FACTOR_R2", "1.0"))
TEMP_ROUND_FACTOR_R3 = float(os.getenv("EGO_TEMP_ROUND_FACTOR_R3", "0.8"))
# 第 4 次起衰减：factor = max(floor, base - (n-4) * step)
TEMP_ROUND_DECAY_BASE  = float(os.getenv("EGO_TEMP_ROUND_DECAY_BASE", "0.9"))
TEMP_ROUND_DECAY_STEP  = float(os.getenv("EGO_TEMP_ROUND_DECAY_STEP", "0.15"))
TEMP_ROUND_DECAY_FLOOR = float(os.getenv("EGO_TEMP_ROUND_DECAY_FLOOR", "0.3"))
# 最终钳制范围
TEMP_ROUND_MIN = float(os.getenv("EGO_TEMP_ROUND_MIN", "0.1"))
TEMP_ROUND_MAX = float(os.getenv("EGO_TEMP_ROUND_MAX", "2.0"))

# ── Session 恢复配置（初始化/重建/持久化）────────────
# 【新增】Session 初始化时注入的历史对话数量（默认 20 条）
# 用于在无有效缓存时恢复上下文，避免 token 过多
SESSION_INIT_HISTORY_COUNT = max(1, int(os.getenv("EGO_SESSION_INIT_HISTORY_COUNT", "20")))
# 【新增】Session ID 定期保存间隔（对话轮次），默认每 1 轮对话保存一次
# 用于确保意外退出后能恢复到最近的 Session 状态
SESSION_ID_SAVE_INTERVAL = int(os.getenv("EGO_SESSION_ID_SAVE_INTERVAL", "1"))
# Session 重建每批消息数
SESSION_REBUILD_BATCH_SIZE = int(os.getenv("EGO_SESSION_REBUILD_BATCH_SIZE", "4"))
# previous_response_id 探测最大重试次数
SESSION_ID_PROBE_MAX_RETRIES = int(os.getenv("EGO_SESSION_ID_PROBE_MAX_RETRIES", "2"))
# previous_response_id 探测请求超时（秒）
SESSION_ID_PROBE_TIMEOUT = int(os.getenv("EGO_SESSION_ID_PROBE_TIMEOUT", "300"))
# 口令探测输出 token 上限：必须足够输出完整口令（旧实现沿用 1 会截断；模型可能有前导输出）
SESSION_ID_PROBE_MAX_TOKENS = max(8, int(os.getenv("EGO_SESSION_ID_PROBE_MAX_TOKENS", "256")))
# 口令探测期望应答口令（L1 提示词从此处读取并写入系统提示词；改此值即同时改变 L1 口令与探测判据）
SESSION_CANARY_TOKEN = os.getenv("EGO_SESSION_CANARY_TOKEN", "9527")
# 【可选逃生开关】关闭后回落为原“仅判状态码”，避免模型系统性不遵从导致永久无法启动
SESSION_CANARY_ENABLED = os.getenv("EGO_SESSION_CANARY_ENABLED", "true").lower() == "true"
# Session 重建完成后等待间隔（秒），给 LMStudio 时间整理 KV cache
SESSION_REBUILD_POST_DELAY = int(os.getenv("EGO_SESSION_REBUILD_POST_DELAY", "60"))
# ── 循环兜底参数 ──────────────────────────────
# 单轮/全程检索次数上限（MEMO_RD / NOTE_RD / WEB_SRCH 共用同一预算，超过则停止检索）
MEMO_RD_ROUND_LIMIT = int(os.getenv("EGO_MEMO_RD_ROUND_LIMIT", "3"))
MEMO_RD_TOTAL_LIMIT = int(os.getenv("EGO_MEMO_RD_TOTAL_LIMIT", "6"))
# 连续相似响应达到该次数视为重复循环，强制停止
MAX_CONSECUTIVE_SIMILAR = int(os.getenv("EGO_MAX_CONSECUTIVE_SIMILAR", "2"))
# debug 日志最多保留文件数（超出删除最旧）
DEBUG_LOG_MAX_FILES = int(os.getenv("EGO_DEBUG_LOG_MAX_FILES", "100"))
# 冷启动缓存超过该天数时输出刷新建议警告
CACHE_STALE_WARNING_DAYS = int(os.getenv("EGO_CACHE_STALE_WARNING_DAYS", "15"))
# 连续相似/占位符检测所需的最小历史条数（= 轮数 × 2，每轮 2 条消息）
CONSECUTIVE_SIMILAR_MIN_HISTORY = int(os.getenv("EGO_CONSECUTIVE_SIMILAR_MIN_HISTORY", "6"))
# 连续相似检测辅助条件：单条消息长度不超过该阈值才视为"短重复"
CONSECUTIVE_SIMILAR_SHORT_LENGTH = int(os.getenv("EGO_CONSECUTIVE_SIMILAR_SHORT_LENGTH", "20"))

# ── 服务端保活探测（滑动窗口，防空闲卸载）────────────
# 语义：距上次任意成功的 LLM 调用满 N 分钟，就发一次链内探测（max_tokens=1）把 KV 增热；
# 探测成功后回滚链头，不在服务端上下文留下痕迹。期间有任何真实调用则窗口后移、不触发。
# 背景：服务端 KV 驻留窗口不稳定（实测空闲 22 分钟即需全量 prefill，2 小时 13 分反而命中），
# 无法靠加大单次超时兜住，只能持续保温。
# 关闭后系统不再有任何唤醒/保温机制（仅剩冷启动与预热）。
SERVER_KEEPALIVE_ENABLED = os.getenv("EGO_SERVER_KEEPALIVE_ENABLED", "true").lower() == "true"
# 保活间隔（分钟）：须明显小于 KV 驻留窗口（本机实测最短 22 分钟），默认 10 留 2 倍余量；
# 下限受探测耗时约束——N*60 必须大于 SERVER_WARMUP_TIMEOUT(360)，否则探测刚结束就又到点、
# 会持续占锁，因此**下限由代码钳制为 7**（不靠注释约束：N=1 时节奏约每 68s 一次、≈1260 次/天）
SERVER_KEEPALIVE_MINUTES = max(7.0, float(os.getenv("EGO_SERVER_KEEPALIVE_MINUTES", "10")))
# 保活探测请求超时（秒）：服务端完全卡死时最多等待该时长即放弃。
# 不可设得太小：探测是链内请求，需先把整段上下文 prefill 完才能出首个 token
# （大上下文实测 200s+，与口令 canary 的 300s 同量级），超时即被客户端主动断开、
# 服务端白算一遍后又从 0% 重算
SERVER_WARMUP_TIMEOUT = int(os.getenv("EGO_SERVER_WARMUP_TIMEOUT", "360"))

# 以下为实现细节常量（不进 env）：改的是行为而非部署参数
KEEPALIVE_USER_GUARD = 60          # 用户保护窗（秒）：用户说过话后 60s 内不插队
KEEPALIVE_RECHECK_SECONDS = 60     # 滑动窗口已过期时的复查间隔（秒）
KEEPALIVE_FAIL_BACKOFF = 300       # 探测失败后的冷却时长（秒）

# ── 记忆检索评分参数（ChromaDB）────────────
# MEMO_RD 结果相似度过滤阈值（低于该值丢弃）
MEMORY_SIMILARITY_THRESHOLD = float(os.getenv("EGO_MEMORY_SIMILARITY_THRESHOLD", "0.45"))
# 时间衰减半衰期（天）：weight = 1/(1 + days/N)，越大衰减越慢
# 60 天：7 天前 0.90、30 天前 0.67、60 天前 0.50（旧值 7 天时上述分别为 0.50/0.19/0.10）
MEMORY_TIME_DECAY_SCALE_DAYS = max(1.0, float(os.getenv("EGO_MEMORY_TIME_DECAY_SCALE_DAYS", "60.0")))
# 时间衰减权重下限：0.6 表示最差也只打 6 折（约 40 天起触底），
# 避免“时间久”盖过“内容相关”（旧值 0.3 = 7 折以下，30 天以上一律打 3 折）
MEMORY_TIME_DECAY_FLOOR = float(os.getenv("EGO_MEMORY_TIME_DECAY_FLOOR", "0.6"))

# ── 混合检索（dense 向量 + BM25 词面，RRF 融合）────────────
# 默认关闭：先保证与现状完全一致，验证时在 env 里置 true 即开启
MEMORY_HYBRID_ENABLED = os.getenv("EGO_MEMORY_HYBRID_ENABLED", "false").lower() == "true"
# RRF 平滑常数：score = 1/(K + rank)，K 越大两路权重越接近
MEMORY_RRF_K = max(1, int(os.getenv("EGO_MEMORY_RRF_K", "60")))
# BM25 排名进入该名次以内的结果无视 dense 相似度阈值（否则词面精确命中会被误杀）
MEMORY_BM25_KEEP_RANK = max(1, int(os.getenv("EGO_MEMORY_BM25_KEEP_RANK", "5")))
# 入库最小长度：低于该字符数的消息不入库（“晚上好”“嗯”“？”这类超短文本
# 对 bge-m3 的相似度虚高，会挤占检索候选位）；置 0 关闭该过滤
MEMORY_MIN_STORE_LEN = max(0, int(os.getenv("EGO_MEMORY_MIN_STORE_LEN", "10")))

# ── LLM 客户端参数 ──────────────────────────────
# requests 连接池参数（Session 初始化与重建两处共用）
HTTP_POOL_CONNECTIONS = int(os.getenv("EGO_HTTP_POOL_CONNECTIONS", "10"))
HTTP_POOL_MAXSIZE     = int(os.getenv("EGO_HTTP_POOL_MAXSIZE", "20"))
# 系统侧低温度调用（Session 预热/重建）：低温快速、稳定
TEMPERATURE_WARMUP = float(os.getenv("EGO_TEMPERATURE_WARMUP", "0.1"))

# ── 上下文占用监控（采集 + 显示 + 告警；只读，不重建/不裁剪）───────
# 总开关：关闭后不采集 usage、不取上下文容量，GUI/CLI 不显示占用
CONTEXT_MONITOR_ENABLED = os.getenv("EGO_CONTEXT_MONITOR_ENABLED", "true").lower() == "true"
# 告警阈值（占 loaded_context_length 的比例）：WARN 提示接近上限，CRIT 建议重建会话链
CONTEXT_WARN_RATIO     = float(os.getenv("EGO_CONTEXT_WARN_RATIO", "0.60"))
CONTEXT_CRIT_RATIO     = float(os.getenv("EGO_CONTEXT_CRIT_RATIO", "0.80"))
# 上下文容量（/api/v0/models 的 loaded_context_length）缓存 TTL（秒）：
# 成功/失败都写时间戳，避免服务未启动时反复重试拖慢首轮对话
CONTEXT_INFO_CACHE_TTL = int(os.getenv("EGO_CONTEXT_INFO_TTL", "60"))
# 容量探测请求超时（秒）：本地服务，短超时即可，失败静默降级为「上限未知」
CONTEXT_INFO_TIMEOUT   = int(os.getenv("EGO_CONTEXT_INFO_TIMEOUT", "3"))
# GUI 状态栏刷新节流（秒）：避免每次轮询都读一次（数据本身是内存字段，开销极小）
CONTEXT_STATUS_REFRESH = float(os.getenv("EGO_CONTEXT_STATUS_REFRESH", "2.0"))
# CLI 每轮回复后是否打印一行上下文简讯（关闭后仍可用 /context 查看）
CONTEXT_CLI_ECHO = os.getenv("EGO_CONTEXT_CLI_ECHO", "true").lower() == "true"

# ── 上下文整理（状态快照 + 换链重建；"整理"=重建会话链，不裁剪消息）──────
# 总开关：阶段 A 只影响 /trim 是否可用之外的自动触发（阶段 B 的定时任务读它）
CONTEXT_REBUILD_ENABLED = os.getenv("EGO_CONTEXT_REBUILD_ENABLED", "true").lower() == "true"
# 自动触发阈值（占 loaded_context_length 的比例）：须高于 CONTEXT_CRIT_RATIO，
# 落在 0.85~0.90 之间才有意义；0.90 时余量约 8k token，够一次 Think 轮次
CONTEXT_REBUILD_RATIO = float(os.getenv("EGO_CONTEXT_REBUILD_RATIO", "0.90"))
# 空闲门槛（分钟）：距最近一次「用户输入」超过该时长才自动整理（阶段 B）
CONTEXT_REBUILD_IDLE_MINUTES = float(os.getenv("EGO_CONTEXT_REBUILD_IDLE_MINUTES", "5"))
# 失败退避基数（分钟）：5 → 15 → 30 → 60 封顶，成功后清零（阶段 B）
CONTEXT_REBUILD_RETRY_BASE_MIN = float(os.getenv("EGO_CONTEXT_REBUILD_RETRY_BASE_MIN", "5"))
# 自动触发的检查间隔（秒）：ratio 只随真实 LLM 调用变化，轮询不发任何请求，
# 固定间隔换「行为可预期」：窗口满足后最多晚一个间隔接手
CONTEXT_REBUILD_CHECK_SECONDS = int(os.getenv("EGO_CONTEXT_REBUILD_CHECK_SECONDS", "60"))
# 状态快照字数上限：超限即放弃本次整理（不截断，避免接续点信息残缺）
CONTEXT_SNAPSHOT_MAX_CHARS = int(os.getenv("EGO_CONTEXT_SNAPSHOT_MAX_CHARS", "1000"))
# 快照生成温度：叙述性正文，略高于系统低温调用，但保持收敛
TEMPERATURE_CONTEXT_SNAPSHOT = float(os.getenv("EGO_TEMPERATURE_CONTEXT_SNAPSHOT", "0.3"))
# 快照请求超时（秒）：本地推理，单段 1000 字正文
CONTEXT_SNAPSHOT_TIMEOUT = int(os.getenv("EGO_CONTEXT_SNAPSHOT_TIMEOUT", "300"))



