"""
LM Studio API 客户端

支持模式：新版 Responses API (/v1/responses) - 有状态，支持 KV cache 复用（推荐）
"""

from __future__ import annotations

import requests
import logging
import re
from datetime import datetime
from typing import Optional
from config import (
    LM_API_BASE,
    LM_MODEL,
    LM_TEMPERATURE,
    MAX_OUTPUT_TOKENS,       # 不显式传值时的输出上限（0/未设 → None = 不注入）
    RESPONSES_API_MAX_INITIAL_ROUNDS,
    MODEL_DETECT_TIMEOUT,     # 系统启动模型检测超时
    MODEL_LOAD_POLL_INTERVAL,  # 启动期等待模型加载的轮询间隔
    MODEL_LOAD_WAIT_TIMEOUT,   # 启动期等待模型加载完成的总超时
    LLM_API_TIMEOUT,          # 统一的 LLM API 连接超时
    STREAM_NO_TOKEN_TIMEOUT,  # 流式调用无token超时
    REASONING_EFFORT,       # Reasoning 模式配置
    HTTP_POOL_CONNECTIONS,  # 连接池大小
    HTTP_POOL_MAXSIZE,      # 最大连接数
    TEMPERATURE_WARMUP,     # Session 预热低温度
    CONTEXT_MONITOR_ENABLED,  # 上下文占用监控开关
    CONTEXT_WARN_RATIO,       # 上下文告警阈值（接近上限）
    CONTEXT_CRIT_RATIO,       # 上下文告警阈值（建议重建）
    CONTEXT_INFO_CACHE_TTL,   # 上下文容量缓存 TTL
    CONTEXT_INFO_TIMEOUT,     # 上下文容量探测超时
)

# 获取 logger 实例
logger = logging.getLogger("LMStudioClient")

# ── LLM 错误契约（统一常量，避免魔法字符串散落各模块）──────────────
# LLM 调用失败时返回的错误消息前缀；调用方请用 is_llm_error() 判断，
# 勿再直接硬编码该字符串
ERROR_PREFIX = "[EGO 错误]"


def is_llm_error(response) -> bool:
    """判断 LLM 返回值是否为错误消息（错误契约的统一判断入口）"""
    return isinstance(response, str) and response.startswith(ERROR_PREFIX)


# ── 引擎级故障（模型未加载 / 引擎进程崩溃）──────────────────────────
# 与「业务性拒绝」（上下文超限、参数非法等）区分：这类故障发生在 LM Studio 侧，
# 与 EGO 本轮输入无关。调用方（core 的对话分流 / session 的启动确认）据此
# 直接给用户明确提示，且**不做任何持久化**（不写历史、不写记忆、不占轮次）。
ENGINE_DOWN_TAG = "引擎不可用"
# 实测 LM Studio 的原生报错文案（SSE event:error 的 message 字段）：
#   {"message":"Model is unloaded.","type":"internal_error"}   ← 模型未加载 / 已被卸载
#   {"message":"terminated","type":"internal_error"}            ← 引擎进程崩溃（界面显示 Channel Error）
_ENGINE_DOWN_KEYWORDS = (
    "model is unloaded",
    "engine protocol runtime exited",
    "channel error",
    "terminated",
)

# 连接层故障（引擎进程不在了 / 服务端卡死）与 SSE 崩溃同属「本轮注定拿不到回复」：
# 必须走同一条分流，否则「无法连接到 LM Studio」「请求超时」会被当成助手回复
# 写进历史与 ChromaDB 记忆，还占一次轮次
_ENGINE_DOWN_CONNECT_HINTS = (
    "无法连接到 lm studio",
    "请求超时",
)


def _looks_like_engine_down(message: str) -> bool:
    """报错文案是否属于引擎级故障（小写关键词匹配，供 SSE 错误事件分类）"""
    text = str(message or "").lower()
    return any(k in text for k in _ENGINE_DOWN_KEYWORDS)


def is_engine_unavailable(response) -> bool:
    """错误返回值是否属于引擎级故障（模型未加载 / 引擎崩溃 / 服务不可达）

    三层判定：统一标签 → 连接层文案 → SSE 原生关键词。
    仅对错误契约生效；成功响应与普通错误一律返 False。
    """
    if not is_llm_error(response):
        return False
    if ENGINE_DOWN_TAG in response:
        return True
    text = str(response).lower()
    if any(k in text for k in _ENGINE_DOWN_CONNECT_HINTS):
        return True
    return _looks_like_engine_down(response)


# 已确认表示「模型不在内存里」的 state 取值（/api/v0/models）
_NOT_LOADED_STATES = (
    "not-loaded",
    "not_loaded",
    "unloaded",
)


def is_definitely_not_loaded(state) -> bool:
    """state 是否【明确】表示模型不在内存里（白名单式判定）

    只有列在 _NOT_LOADED_STATES 里的取值才返回 True。LM Studio 日后新增或
    改名的取值（idle / error / 大小写连字符变动…）一律视作「判定不了」：
    宁可让后续真实请求自己暴露失败（那时走引擎级故障分流），也不能凭一个
    没见过的字符串把启动或每一轮对话挡死。
    """
    return str(state or "").strip().lower() in _NOT_LOADED_STATES


class ModelNotLoadedError(RuntimeError):
    """目标模型未处于 loaded 状态（启动期 /api/v0/models 就绪确认失败）

    继承 RuntimeError：GUI/CLI 的既有异常分支（「请确认 LM Studio 已启动并加载了模型」）
    可直接复用。
    """
    pass


def _auto_log(message: str, level: int = logging.INFO):
    """
    记录日志（级别由调用方显式指定，默认 INFO；不再靠关键词猜测）
    
    Args:
        message: 要记录的消息
        level: 日志级别（logging.INFO / WARNING / ERROR）
    """
    logger.log(level, message)


# ── 消息时间戳统一注入（增量消息专用）────────────────────────────
# 用户消息格式："（YYYY年MM月DD日HH:MM）内容"，由 add_timestamps 统一生成；
# 正则用于去重检测（已有时间戳则跳过，防重复调用双前缀）
TS_PREFIX_RE = re.compile(r"^\s*（\d{4}年\d{1,2}月\d{1,2}日\d{1,2}:\d{1,2}）")


def add_timestamps(messages: list) -> list:
    """为 user 消息统一附加当前时间戳前缀（已有则跳过；多模态只改 input_text 部分）

    覆盖增量消息的全部 user 内容：用户输入（round 0）、事件注入、继续思考占位、
    Think / 自省 / 自我定义提示——统一提供时间基准；
    勿用于会话重建完整模式——历史消息重发会被误标为当前时间。
    """
    prefix = f"（{datetime.now().strftime('%Y年%m月%d日%H:%M')}）"
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            if TS_PREFIX_RE.match(content):
                continue
            msg["content"] = prefix + content
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "input_text":
                    text = part.get("text", "")
                    if not TS_PREFIX_RE.match(text):
                        part["text"] = prefix + text
    return messages


# ── 消息角色前缀（[用户]/[自己]）────────────────────────────
# 自述角色包裹（见 prompts.py 角色契约）：
#   【EGO: ...】= 与自我的对话；【系统: ...】= 系统提示 / 指令执行反馈
# 这类内容已自带角色标签，序列化时不再叠加 "[用户]" 前缀，避免出现
# "[用户]\n（时间）【系统: ...】" 的双重角色标注，使模型误判为普通用户输入
SELF_DECLARED_ROLE_RE = re.compile(r"^\s*【\s*(?:EGO|系统)\s*[:：]")


def _has_self_declared_role(content) -> bool:
    """user 消息内容是否自带 【EGO:】/【系统:】 角色标签（自动剥离前置时间戳）"""
    if not isinstance(content, str):
        return False
    return bool(SELF_DECLARED_ROLE_RE.match(TS_PREFIX_RE.sub("", content, count=1)))


def _apply_role_prefix(role: str, text: str) -> str:
    """按角色为纯文本消息附加 [用户]/[自己] 前缀

    例外：user 消息内容已自带 【EGO:】/【系统:】 角色标签时保持原样——
    覆盖 L2 自省、备忘录审查、自我定义、Think、冷启动等系统触发的任务提示。
    """
    if role == "assistant":
        return f"[自己]\n{text}"
    if role == "user":
        return text if _has_self_declared_role(text) else f"[用户]\n{text}"
    return text


class LMStudioClient:
    """LM Studio API 客户端，支持 Responses 模式"""

    def __init__(self):
        self.api_base = LM_API_BASE.rstrip("/")
        self.model = LM_MODEL
        self.temperature = LM_TEMPERATURE
        
        # 使用 Session 对象实现连接池，避免连接泄露
        self.session = requests.Session()
        # 配置连接池参数
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=HTTP_POOL_CONNECTIONS,  # 连接池大小
            pool_maxsize=HTTP_POOL_MAXSIZE,          # 最大连接数
            max_retries=0           # 不自动重试，由业务层处理
        )
        self.session.mount('http://', adapter)
        self.session.mount('https://', adapter)
        
        # Responses API 相关
        self.responses_url = f"{self.api_base}/responses"
        self._previous_response_id = None
        # 【新增】最近一次调用返回的 response_id（无论是否被接管为会话链头）。
        # 探测类调用传 apply_session=False 时用它读取新链头，而不改动主链
        self.last_response_id: Optional[str] = None

        # ── 原生工具调用（Responses API function calling）────────────────
        # 【关键】tools 必须全链恒定：只在 set_tools() 设置一次，之后每个请求原样注入
        # （含冷启动/预热/探针）。tools 是渲染后前缀的一部分，定义或顺序一变，该位置
        # 之后整段失配（OpenAI 侧对应未命中原因 tools_changed）。
        # 【tool_choice 同样属于前缀】服务端按它决定**是否把工具段渲染进提示**：none 时
        # 整段不出现，实测带同一组 tools 的 input_tokens 与完全不带 tools 逐 token 相同；
        # auto 时渲染，EGO 的 7 个工具约 +813 token（2026-11-25 实测）。故在 auto 链上
        # 插一次 none（或反之）会让前缀从工具段起分叉，后面整段重算——保活探测 unc
        # 22940 / 99.2s 就是此因。常规调用一律用 auto；需要“停手”时靠调用侧语义与空
        # 输出判定兜住，别指望用 none 省事。
        self._tools: list = []
        # 最近一次调用产出的原生工具调用（chat() 只返回文本通道，工具通道经此暴露）：
        # [{"call_id": str, "name": str, "arguments": str(JSON)}]
        self.last_tool_calls: list = []
        # 流式累积缓冲（带内部匹配键 _item_id / _index，出口才转成 last_tool_calls）
        self._tool_calls_buf: list = []
        # 最近一次调用产出的推理文本（reasoning 通道）：**只留档，不进返回值**。
        # reasoning 与正文是两条独立事件链（response.reasoning_text.delta vs
        # response.output_text.delta）。混进正文会让“裸文本”消费方（自我定义 / 快照 /
        # 审查）把思考过程当答案：既污染内容，又虚增字数（2026-11-25 SELFDEF 因
        # 2346 字英文推理把 1238 字的正文顶到 3584，超限后被整条丢弃）。
        self.last_reasoning: str = ""
        self._reasoning_buf: list = []

        # ── 上下文占用采集（只读统计，不参与请求构造）──────────────────
        # 数据来源：流式 response.completed 里的 usage（input_tokens 是「同一条链上的
        # 累计值」，直接用即可得到当前上下文占用，不需额外请求）
        self.last_usage: Optional[dict] = None
        # 最近一次落盘的汇总（GUI 状态栏 / CLI / /context 只读这里，不在显示线程发请求）
        self.last_context_info: dict = {}
        # 尚未落盘时的实时快照：多轮阶段（EGO-Round-N）要到循环出口才汇总，
        # 期间若只读 last_context_info，状态栏会一直停在一轮之前的旧值
        self._live_info: dict = {}
        self._usage_seq = 0
        # 聚合桶：一次「阶段」内可能有多轮调用（EGO-Round-1/2/3…），出口一次性汇总
        self._usage_bucket = self._new_bucket()
        # 链锚点：本次请求发起前的 previous_response_id / 上次调用后推进出的 id
        # （响应 id 每次都变，不能拿它当「链」标识；只能靠 parent 关系识别换链）
        self._usage_parent_id: Optional[str] = None
        self._usage_last_id: Optional[str] = None
        self._usage_baseline: Optional[int] = None   # 链内累计起点
        self._usage_prev_input: Optional[int] = None  # 上一阶段末次 input（环比基准）
        self._usage_alert_level = "ok"               # 已告警级别（只在升级时提示）
        # 分母缓存：成功/失败都写时间戳，避免失败时反复重试拖慢首轮对话
        self._ctx_limit: Optional[int] = None
        self._ctx_limit_ts = 0.0
        self._ctx_limit_warned = False
        # 未知 state 提示去重（启动就绪检查与每轮前置探测共用，避免刷屏）
        self._unknown_state_warned = False
        
        # 活动回调：任意一次「成功」调用后通知一次（由 core 注入，用于保活滑动窗口）。
        # 收口在 chat() 出口，因此 note_review / self_definition / context_trim 等
        # 不经过 session 的调用路径也能被覆盖
        self._on_llm_activity = None

        # 如果模型是 default-model，尝试从 LM Studio 获取实际模型
        _auto_log("[信息] 开始加载模型.........")
        if self.model == "default-model":
            self._detect_actual_model()
        else:
            _auto_log(f"[配置] 使用默认模型: {self.model}")
    # ── Session ID 公共访问 API（外部模块勿直接读写 _previous_response_id）──
    
    def get_session_id(self) -> Optional[str]:
        """获取当前 Responses API 会话链的 previous_response_id（无则返回 None）"""
        return self._previous_response_id
    
    def set_session_id(self, response_id: Optional[str]):
        """设置/清除 previous_response_id（传 None 表示清除）"""
        self._previous_response_id = response_id

    def rollback_session(self, response_id: Optional[str]):
        """把会话链头回滚到指定节点，并同步上下文采集锚点

        用于探测污染：保活探测产生了未执行/未回执的工具调用时，主链不复用探测响应，
        下一次请求从探测前的节点分叉，该未匹配调用就不会挂在主链上。
        【必须同步 _usage_last_id】_record_usage 的探测分支已按「探测会接管链头」把
        锚点推到探测响应；不跟着回滚的话，下一次真实请求的 parent 对不上锚点，
        会被误判成「会话链已切换」并把上下文基线重置。
        """
        self._previous_response_id = response_id
        self._usage_last_id = response_id

    def set_activity_hook(self, fn):
        """注册「一次成功 LLM 调用」的回调（传 None 取消）

        由 core 在初始化时注入，把服务端增热时间同步给保活滑动窗口。
        回调在 chat() 出口统一触发，故所有调用阶段（含 note_review /
        self_definition / context_trim）都会被覆盖；失败与超时不触发。
        """
        self._on_llm_activity = fn

    def set_tools(self, tools: list):
        """设置注入请求体的原生工具定义（建议进程内只设置一次，保证全链恒定）"""
        self._tools = list(tools or [])

    def _apply_tools_payload(self, payload: dict, tool_choice: Optional[str] = None):
        """注入 tools / tool_choice（tools 为空时不写任何字段，行为与改造前完全一致）

        tool_choice：None → "auto"（模型自行决定）；"none" → 禁用工具调用。

        【注意】payload 里 tools 总是原样发送，但服务端会按 tool_choice 决定是否把它
        渲染进提示：none 下工具段整体不出现，与 auto 是**两套 token 前缀**（详见
        __init__ 里 tools 的说明）。因此接在主链上的常规调用一律用 auto，否则每次
        切换都要整段重算。
        """
        if not self._tools:
            return
        payload["tools"] = self._tools
        payload["tool_choice"] = tool_choice or "auto"
    
    def _detect_actual_model(self):
        """
        尝试从 LM Studio 获取实际加载的模型名称
        """
        try:
            models_url = f"{self.api_base}/models"
            # 使用 session 对象，复用连接
            response = self.session.get(models_url, timeout=MODEL_DETECT_TIMEOUT)
            try:
                response.raise_for_status()
                data = response.json()
                
                if "data" in data and isinstance(data["data"], list) and len(data["data"]) > 0:
                    # 【修复】/v1/models 列出的是“已下载”模型（可达十余个），首个未必是已加载的那个：
                    # 优先采用 /api/v0/models 中 state == loaded 的项，与启动期就绪确认同口径；
                    # 拿不到（老版本/多模型同时加载）再回到取首个的旧行为
                    loaded_id = self._loaded_model_id()
                    actual_model = loaded_id
                    source = "（/api/v0/models state=loaded）" if loaded_id else "（列首项）"
                    if not actual_model:
                        # 【修复】多模型同时常驻（主模型 + LM Studio embedding）时，
                        # /v1/models 列首项可能是 embedding 模型，直接取它会把主模型误指为
                        # 嵌入模型（随后上下文上限按 embedding 的 2048 算，显示上千%）
                        try:
                            v0 = self._fetch_v0_models(min(MODEL_DETECT_TIMEOUT, CONTEXT_INFO_TIMEOUT))
                        except Exception:
                            v0 = []
                        type_by_id = {str(m.get("id")): str(m.get("type") or "").lower()
                                      for m in v0 if m.get("id")}
                        ids = [str(m.get("id") or "") for m in data["data"]
                               if isinstance(m, dict) and m.get("id")]
                        if type_by_id:
                            cands = [i for i in ids if type_by_id.get(i) != "embeddings"]
                            if cands:
                                actual_model = cands[0]
                                source = "（排除嵌入模型后的首项）"
                        if not actual_model:
                            actual_model = data["data"][0].get("id", self.model)
                    _auto_log(f"[配置] 发现并使用 LM Studio 加载的模型: {actual_model}{source}")
                    self.model = actual_model
                else:
                    _auto_log(f"[警告] 无法从 LM Studio 获取模型列表，使用默认模型: {self.model}", level=logging.WARNING)
            finally:
                # 【修复】模型检测响应统一关闭，异常路径也归还连接池
                try:
                    response.close()
                except Exception:
                    pass
        except Exception as e:
            _auto_log(f"[警告] 检测模型失败: {e}，使用默认模型: {self.model}", level=logging.WARNING)
        
    def _call_responses_api(self, input_content, temperature: float, timeout: int = None,
                            _retry: bool = True, max_tokens: int = None,
                            apply_session: bool = True, tool_choice: str = None) -> str:
        """
        新版 Responses API 调用（有状态，支持 KV cache 复用）
        
        Args:
            input_content: 用户输入内容（纯文本 str，或含 function_call_output 的 item 列表）
            temperature: 生成温度
            timeout: 超时时间（秒），默认使用 LLM_API_TIMEOUT
            
        Returns:
            LLM 生成的文本
        """
        # 【工具】每次调用清空工具累积（重连重试会再次进入本方法）
        self._tool_calls_buf = []
        self.last_tool_calls = []
        # 【推理】同上：遗留的半截思考不可带进新一轮
        self._reasoning_buf = []

        payload = {
            "model": self.model,
            "input": input_content,
            "temperature": temperature,
        }
        # 【修复】不再注入 stop：LM Studio /v1/responses 静默忽略该参数（实测 stop=["\n\n\n"]
        # 带与不带输出逐字相同，完全不截断）；config.LLM_STOP_SEQUENCES 保留供将来支持
        # 该参数的后端使用，不再写进请求体，避免造成“已截断”的错觉。
        # 【修复】限长键名改为 max_output_tokens：max_tokens 在 /v1/responses 上被静默忽略
        # （实测传 1 实际 output_tokens=108），max_output_tokens 精确生效（1→1、20→20、100→100）。
        # 对外参数名保留 max_tokens，调用方无需改动。
        if max_tokens is not None:
            payload["max_output_tokens"] = max_tokens
        
        # 始终显式发送 reasoning_effort：默认 none（不请求推理），
        # 设为 low/medium/high 即开启模型 Think 模式；留空/未设置按 none 兜底
        payload["reasoning_effort"] = REASONING_EFFORT if REASONING_EFFORT else "none"
        # 【工具】注入 tools / tool_choice（未配置工具时零影响）
        self._apply_tools_payload(payload, tool_choice)
        
        # 如果不是第一轮对话，添加上一轮的 response_id
        if self._previous_response_id:
            payload["previous_response_id"] = self._previous_response_id
        
        # 使用自定义超时或默认超时
        api_timeout = timeout if timeout is not None else LLM_API_TIMEOUT
        
        try:
            # 使用 session 对象，复用连接
            response = self.session.post(
                self.responses_url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=api_timeout
            )
            
            try:
                response.raise_for_status()
                data = response.json()

                # 【上下文采集】非流式：usage 在响应顶层（流式则在 response.completed 的 response 子对象里）
                if isinstance(data.get("usage"), dict):
                    self.last_usage = data["usage"]

                # 【工具】output 里的 function_call 项走独立通道（与正文平级，不是正文的字段）
                self.last_tool_calls = self._extract_tool_calls(data.get("output"))
                # 【推理】reasoning 项同样与正文平级：只留档，绝不进返回值
                self._reasoning_buf = [self._extract_reasoning(data.get("output"))]
                
                # 每次会话后，LMStudio都会更新会话ID用于下一轮对话
                new_id = data.get("id")
                if new_id:
                    self.last_response_id = new_id
                    if apply_session:
                        self._previous_response_id = new_id
                else:
                    _auto_log("[警告] ⚠ 响应缺少 id 字段，Session 链可能断开", level=logging.WARNING)
                
                # 提取输出内容
                # Responses API 的 output 元素有两种形态：
                #   ① 简化格式：{"text": "..."}
                #   ② 标准格式：{"type":"message","content":[{"type":"output_text","text":"..."}]}
                # 【修复】原实现只取 output[0]，且对 list 直接 str(item)，会把 Python dict 字面量
                # （{'type': 'output_text', 'text': '...', 'annotations': []}）当正文返回给调用方：
                # 正则仍能抠出 <SAY>，但 dict 碎片会污染正文且不报错。改为遍历 output 逐段取 text。
                if "output" in data and isinstance(data["output"], list) and len(data["output"]) > 0:
                    text = None
                    for output_item in data["output"]:
                        if not isinstance(output_item, dict):
                            continue
                        # 跳过 reasoning 等非正文项（type 缺省视为正文，兼容简化格式）
                        if output_item.get("type") not in (None, "message"):
                            continue

                        # 简化格式：text 直接挂在元素上
                        if isinstance(output_item.get("text"), str):
                            text = output_item["text"]
                            break

                        parts = output_item.get("content")
                        if isinstance(parts, str):
                            text = parts
                            break
                        if isinstance(parts, list):
                            # 同一 message 的各段直接拼接：插入换行会污染 SAY 标签荷载
                            buf = []
                            for part in parts:
                                if isinstance(part, str):
                                    buf.append(part)
                                elif isinstance(part, dict):
                                    piece = part.get("text")
                                    if not isinstance(piece, str):
                                        piece = part.get("content")
                                    if isinstance(piece, str):
                                        buf.append(piece)
                            if buf:
                                text = "".join(buf)
                                break

                    if isinstance(text, str):
                        return text
                    # 只有工具调用、没有正文：属正常的“动作轮”（模型先干活、下一轮再说话），
                    # 返回空文本而非错误（调用方由 last_tool_calls 判定）
                    if self.last_tool_calls:
                        return ""
                    return f"{ERROR_PREFIX} Responses API 返回格式异常"
                else:
                    return f"{ERROR_PREFIX} Responses API 返回格式异常"
            finally:
                # 【修复】非流式响应统一关闭：raise_for_status 抛错（连接未归还）等路径也归还连接池
                try:
                    response.close()
                except Exception:
                    pass
                
        except requests.exceptions.ConnectionError:
            _auto_log(f"[调试] ConnectionError: 无法连接到 {self.responses_url}，准备重建连接重试")
            if _retry:
                # 【修复】重连仅重建连接、保留 _previous_response_id 会话链：
                # ConnectionError 发生在连接层，本次请求未成功，_previous_response_id
                # 仍是上一轮的会话链 ID，重试应继续携带以延续上下文；绝不可清空。
                self._rebuild_session_keep_state()
                return self._call_responses_api(
                    input_content, temperature, timeout=timeout, _retry=False,
                    max_tokens=max_tokens, apply_session=apply_session,
                    tool_choice=tool_choice)
            # 【引擎级故障】非流式路径与流式保持同一契约：连不上服务端 / 服务端无响应
            # 都打统一标签，供 core 的对话分流回滚链头且不写历史/记忆/轮次
            return (f"{ERROR_PREFIX} {ENGINE_DOWN_TAG}（无法连接到 LM Studio）："
                    f"请确认 LM Studio 已启动并加载模型")
        except requests.exceptions.Timeout:
            _auto_log(f"[调试] Timeout: Responses API 请求超过 {api_timeout} 秒仍未响应")
            return (f"{ERROR_PREFIX} {ENGINE_DOWN_TAG}（请求超时 >{api_timeout}秒）："
                    f"LM Studio 无响应，请检查服务是否卡死或模型是否已加载")
        except Exception as e:
            _auto_log(f"[调试] 异常类型: {type(e).__name__}, 消息: {str(e)}")
            return f"{ERROR_PREFIX} API 调用失败: {str(e)}"
    
    def _call_responses_api_streaming(self, input_content, temperature: float, stage: str = "",
                                      timeout: int = None, _retry: bool = True,
                                      max_tokens: int = None, apply_session: bool = True,
                                      tool_choice: str = None) -> str:
        """
        智能流式调用 Responses API，带进度显示和超时检测
        
        Args:
            input_content: 用户输入内容
            temperature: 生成温度
            stage: 阶段标识（用于日志显示）
            timeout: 超时时间（秒），默认使用 LLM_API_TIMEOUT
            
        Returns:
            LLM 生成的文本
        """
        import time
        import json
        
        # 【工具】每次调用清空工具累积（重连重试会再次进入本方法）
        self._tool_calls_buf = []
        self.last_tool_calls = []
        # 【推理】同上：重连重试时丢弃上一次的半截思考
        self._reasoning_buf = []

        payload = {
            "model": self.model,
            "input": input_content,
            "temperature": temperature,
            "stream": True,  # 启用流式
        }
        # 【修复】同非流式：不发 stop（/v1/responses 静默忽略），限长用 max_output_tokens
        if max_tokens is not None:
            payload["max_output_tokens"] = max_tokens
        
        # 始终显式发送 reasoning_effort：默认 none，设为 low/medium/high 开启 Think 模式
        payload["reasoning_effort"] = REASONING_EFFORT if REASONING_EFFORT else "none"
        # 【工具】注入 tools / tool_choice（未配置工具时零影响）
        self._apply_tools_payload(payload, tool_choice)
        
        # 如果不是第一轮对话，添加上一轮的 response_id
        if self._previous_response_id:
            payload["previous_response_id"] = self._previous_response_id
        
        # 反思阶段使用传入超时，其它阶段使用默认超时
        api_timeout = timeout if timeout is not None else LLM_API_TIMEOUT
        no_token_timeout = timeout if timeout is not None else STREAM_NO_TOKEN_TIMEOUT

        try:
            start_time = time.time()
            last_token_time = start_time
            
            response = self.session.post(
                self.responses_url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=api_timeout,
                stream=True  # 关键：启用流式接收
            )
            try:
                response.raise_for_status()
                
                # 【调试】记录响应头信息
                if stage:
                    _auto_log(f"[调试] 响应状态码: {response.status_code}")
                    _auto_log(f"[调试] 响应头 Content-Type: {response.headers.get('Content-Type', 'N/A')}")
                
                full_text = ""
                token_count = 0
                # 【修复】no-token 超时中断标记：中断时本响应未闭合，不能当成功返回（见收尾）
                timed_out = False
                
                if stage:
                    _auto_log(f"[信息] 🔄 {stage} 开始生成...")
                
                new_id = None
                # 【修复】终态标记：只有收到 response.completed 或 [DONE] 才算本次生成正常闭合。
                # 流在半途断开（连接被关闭 / 服务端中途放弃）时两者都不会出现，
                # 此时 new_id 指向的 response 不可信（见收尾处的处理）
                completed = False
                saw_done = False
                
                for line in response.iter_lines():
                    if line:
                        line_str = line.decode('utf-8')
                        
                        # 【修复】无 token 超时检查提前到"每收到一条 SSE 行"时执行（含 keepalive 注释行）：
                        # 原位置在 data: 分支内部，服务器只发 keepalive 不发 token 时永不执行，
                        # 导致 STREAM_NO_TOKEN_TIMEOUT 失效；完全静默仍由 requests 读超时（api_timeout）兜底
                        if time.time() - last_token_time > no_token_timeout:
                            _auto_log(f"[警告] ⚠ {stage} 超过 {no_token_timeout} 秒无新 token，可能已卡住", level=logging.WARNING)
                            timed_out = True
                            break
                        
                        # 【调试】记录原始SSE数据
                        if stage and token_count == 0 and len(full_text) == 0:
                            _auto_log(f"[调试] 收到SSE行: {line_str[:200]}")
                        
                        # SSE 格式：data: {...}
                        if line_str.startswith('data: '):
                            data_str = line_str[6:]  # 去掉 "data: "
                            
                            if data_str == '[DONE]':
                                _auto_log("[调试] 收到[DONE]标记")
                                saw_done = True
                                break
                            
                            try:
                                data = json.loads(data_str)

                                # 【修复】显式 SSE 错误事件（引擎级拒绝，如上下文超限）：
                                # 立即以错误契约返回，避免被当作"无文本"空结果吞掉
                                if data.get("type") in ("error", "response.failed"):
                                    err_obj = data.get("error")
                                    if not err_obj and isinstance(data.get("response"), dict):
                                        err_obj = data["response"].get("error")
                                    if isinstance(err_obj, dict):
                                        err_msg = err_obj.get("message", str(err_obj))
                                    else:
                                        err_msg = str(err_obj)
                                    # 【分流】引擎级故障（模型未加载 / 引擎崩溃）打上统一标签：
                                    # 与“上下文超限”这类业务性拒绝不同，它们与 EGO 本轮输入无关，
                                    # 调用方（core）据此给明确提示且不写历史/记忆、不占轮次
                                    if _looks_like_engine_down(err_msg):
                                        _auto_log(f"[警告] ⚠ {stage} LM Studio 引擎不可用: {err_msg}",
                                                  level=logging.WARNING)
                                        return (f"{ERROR_PREFIX} {ENGINE_DOWN_TAG}（{err_msg}）："
                                                f"模型未加载或引擎已崩溃，请先在 LM Studio 加载模型")
                                    _auto_log(f"[警告] ⚠ {stage} 引擎拒绝请求: {err_msg}", level=logging.WARNING)
                                    return f"{ERROR_PREFIX} 引擎拒绝请求: {err_msg}"

                                # 【上下文采集】流式终态事件：usage 嵌在 response 子对象下
                                # （事件顶层为 null）。input_tokens 是「同一条链上的累计值」，
                                # 取到即是当前上下文占用，无需额外请求。
                                if data.get("type") == "response.completed":
                                    completed = True
                                    resp_obj = data.get("response")
                                    if isinstance(resp_obj, dict) and isinstance(resp_obj.get("usage"), dict):
                                        self.last_usage = resp_obj["usage"]
                                    # 【工具终态】completed 的 output 是权威值（参数完整且已解析），
                                    # 优先于逐段累积；无工具项时保留累积结果
                                    if isinstance(resp_obj, dict):
                                        _final_calls = self._extract_tool_calls(resp_obj.get("output"))
                                        if _final_calls:
                                            self._tool_calls_buf = _final_calls
                                elif self.last_usage is None and isinstance(data.get("usage"), dict):
                                    # 兼容其他后端把 usage 放在顶层的流式实现
                                    self.last_usage = data["usage"]

                                if new_id is None:
                                    # 1. 尝试从 response 对象中获取 (最常见)
                                    if 'response' in data and isinstance(data['response'], dict):
                                        if 'id' in data['response']:
                                            new_id = data['response']['id']
                                            _auto_log(f"[调试] 从 response 对象获取新 ID: {new_id[:15]}...")
                                    
                                    # 2. 尝试从顶层获取
                                    elif 'id' in data:
                                        new_id = data['id']
                                        _auto_log(f"[调试] 从顶层获取新 ID: {new_id[:15]}...")
                                
                                # 【调试】记录数据结构
                                if stage and token_count < 3:
                                    _auto_log(f"[调试] JSON数据结构: {list(data.keys())}")
                                    if 'delta' in data:
                                        _auto_log(f"[调试] 检测到delta字段: '{data['delta']}'")
                                    if 'text' in data:
                                        _auto_log(f"[调试] 检测到text字段: '{str(data['text'])[:50]}'")
                                    if 'output' in data:
                                        _auto_log(f"[调试] output类型: {type(data['output'])}, 长度: {len(data['output']) if isinstance(data['output'], list) else 'N/A'}")
                                        if isinstance(data['output'], list) and len(data['output']) > 0:
                                            _auto_log(f"[调试] output[0]的键: {list(data['output'][0].keys()) if isinstance(data['output'][0], dict) else type(data['output'][0])}")
                                
                                # 【关键·type 分流】正文与工具调用是两条独立的事件链：
                                #   response.output_text.delta             → 正文增量
                                #   response.function_call_arguments.delta → 工具参数增量（JSON 片段）
                                # 两者都带 "delta" 字段。原实现凡带 delta 即拼进正文，
                                # 工具参数会被当成用户可见文字（如 {"nature":"备忘",...} 混入正文），
                                # 这里必须先按事件类型分流，工具事件一律不进正文。
                                evt_type = data.get("type") or ""
                                token = ""
                                if self._route_tool_event(evt_type, data):
                                    # 该事件只属于工具通道，不参与正文累积
                                    pass

                                # 【推理】思考通道：单独累积供 debug 留档，绝不并入正文。
                                # 只认 reasoning_text 增量；reasoning_summary_* 是压缩摘要
                                # （实测为空），收进来会与正文内容重复。
                                elif evt_type.startswith("response.reasoning_text."):
                                    if isinstance(data.get("delta"), str) and data["delta"]:
                                        self._reasoning_buf.append(data["delta"])

                                # 1. 优先提取 delta (增量数据，最可靠)
                                elif 'delta' in data:
                                    delta_val = data['delta']
                                    if isinstance(delta_val, str) and delta_val:
                                        token = delta_val
                                
                                # 2. 兜底逻辑：仅在流式结束且之前没收到任何内容时，尝试提取全量
                                elif not full_text:
                                    if 'text' in data and data['text']:
                                        token = data['text']
                                    elif 'output' in data and isinstance(data['output'], list) and len(data['output']) > 0:
                                        output_item = data['output'][0]
                                        if isinstance(output_item, dict):
                                            if 'text' in output_item and output_item['text']:
                                                token = output_item['text']
                                            elif 'content' in output_item and output_item['content']:
                                                token = output_item['content']
                                        elif isinstance(output_item, str) and output_item:
                                            token = output_item
                                
                                if token:
                                    full_text += token
                                    token_count += 1
                                    last_token_time = time.time()
                                    
                                    # 每 50 个 token 显示一次进度
                                    if token_count % 50 == 0:
                                        elapsed = time.time() - start_time
                                        speed = token_count / elapsed if elapsed > 0 else 0
                                        if stage:
                                            _auto_log(f"[进度] {stage}: {token_count} tokens, {speed:.1f} t/s")
                                
                            except json.JSONDecodeError as e:
                                _auto_log(f"[调试] JSON解析失败: {e}, 原始数据: {data_str[:100]}")
                                continue
                
                # 【修复】流式响应处理完毕（no_token 超时 break / [DONE] break / 自然耗尽）后统计与收尾，
                # 连接释放统一由 finally 兜底：正常返回 / 引擎拒绝提前 return / 异常，均立即归还连接池
                elapsed = time.time() - start_time
                if stage:
                    _auto_log(f"[信息] ✓ {stage} 完成: {token_count} tokens, 耗时 {elapsed:.1f}s")

                # 【修复】无 token 超时中断 → 本次响应未闭合（可能已输出半截），不能当成功返回：
                # 否则调用方会把截断内容写进历史并上屏，下面还会把链头推进到这个未完成的
                # response 上，下一轮请求挂在半截响应后面。改走错误契约，由调用方按既有
                # 错误路径回滚/恢复（见 ego_loop 的 is_llm_error 分支）
                if timed_out:
                    return (f"{ERROR_PREFIX} 流式生成中断（{no_token_timeout} 秒无新 token，"
                            f"已收到 {token_count} tokens / {len(full_text)} 字）")

                # 【修复】终态事件缺失 ＝ 流在半途断开（LM Studio 正常收尾必发 response.completed，
                # 部分后端则发 [DONE]）。原实现不判终态，一律把链头推进到 new_id：
                # 半截响应当成正常答复上屏入历史，下一轮又挂在未闭合的响应上。
                # 有内容时保守收尾（避免把慢机上的正常长回复误判为失败重试），无内容则走错误契约
                # ——与 no-token 超时一致，由调用方按错误路径回滚/恢复
                if not (completed or saw_done):
                    if full_text or self.last_tool_calls:
                        _auto_log(f"[警告] ⚠ {stage} 未收到终态事件（response.completed / [DONE]），"
                                  f"按已收内容收尾（{token_count} tokens），链头仍推进",
                                  level=logging.WARNING)
                    else:
                        _auto_log(f"[警告] ⚠ {stage} 流式响应未正常结束（既无终态事件也无内容）",
                                  level=logging.WARNING)
                        return (f"{ERROR_PREFIX} 流式响应未正常结束（未收到 response.completed / [DONE]，"
                                f"且无正文与工具调用）")
                
                if new_id:
                    self.last_response_id = new_id
                    if apply_session:
                        self._previous_response_id = new_id
                else:
                    _auto_log(f"[警告] ⚠ {stage} 未能获取新 response_id，Session 链接可能断开", level=logging.WARNING)
                
                # 【工具】累积结果落到对外字段（剔掉内部匹配键，只留 call_id/name/arguments）
                self.last_tool_calls = [
                    {"call_id": c.get("call_id", ""),
                     "name": c.get("name", ""),
                     "arguments": c.get("arguments", "")}
                    for c in self._tool_calls_buf if c.get("name")
                ]

                # 【修复】如果最终没有获取到文本，返回空字符串而不是错误
                # 【工具】仅有工具调用、无正文是正常的“动作轮”（模型先干活，下一轮回执后再说话），
                # 不能计作“未生成任何内容”的异常
                if not full_text:
                    if self.last_tool_calls:
                        _auto_log(f"[调试] {stage} 本轮仅有工具调用"
                                  f"（{len(self.last_tool_calls)} 个），无正文")
                    else:
                        _auto_log(f"[警告] ⚠ {stage} 未生成任何文本内容", level=logging.WARNING)
                    return ""
                
                return full_text
            finally:
                # 【修复】统一关闭流式响应：正常返回 / 引擎拒绝提前 return / 异常三条路径均归还连接池，
                # 避免长会话中未关闭的流式连接累积占用连接池导致后续请求排队超时
                try:
                    response.close()
                except Exception:
                    pass
            
        except requests.exceptions.ConnectionError:
            _auto_log(f"[调试] ConnectionError: 无法连接到 {self.responses_url}，准备重建连接重试")
            if _retry:
                # 【修复】重连仅重建连接、保留 _previous_response_id 会话链（同上）
                self._rebuild_session_keep_state()
                return self._call_responses_api_streaming(
                    input_content, temperature, stage=stage, timeout=timeout, _retry=False,
                    max_tokens=max_tokens, apply_session=apply_session,
                    tool_choice=tool_choice)
            # 【引擎级故障】连不上服务端与本轮输入无关：打上统一标签，让 core 的
            # 分流分支回滚链头且不写历史/记忆/轮次
            _auto_log(f"[警告] ⚠ {stage} 连接失败: {self.responses_url} 不可达",
                      level=logging.WARNING)
            return (f"{ERROR_PREFIX} {ENGINE_DOWN_TAG}（无法连接到 LM Studio）："
                    f"请确认 LM Studio 已启动并加载模型")
        except requests.exceptions.Timeout:
            _auto_log(f"[调试] Timeout: 流式请求超过 {api_timeout} 秒")
            # 【引擎级故障】服务端无响应（卡死/进程遗留）同理，不属于「模型答得不好」
            _auto_log(f"[警告] ⚠ {stage} 请求超时（>{api_timeout}s），按引擎不可用处理",
                      level=logging.WARNING)
            return (f"{ERROR_PREFIX} {ENGINE_DOWN_TAG}（请求超时 >{api_timeout}秒）："
                    f"LM Studio 无响应，请检查服务是否卡死或模型是否已加载")
        except Exception as e:
            _auto_log(f"[调试] 异常类型: {type(e).__name__}, 消息: {str(e)}")
            return f"{ERROR_PREFIX} 流式调用失败: {str(e)}"
    
    # ── reasoning 通道（只留档，不进正文）──────────────────────

    @staticmethod
    def _extract_reasoning(output_list) -> str:
        """从 output 数组中提取 reasoning 项的文本（非流式路径用）

        与 message / function_call 是平级的 item：type == "reasoning"，思考正文在
        content 段（type=reasoning_text）里。summary 只是压缩摘要，仅在 content
        为空时回退取用，避免同一段思考被记两份。
        """
        if not isinstance(output_list, list):
            return ""
        parts = []
        for item in output_list:
            if not isinstance(item, dict) or item.get("type") != "reasoning":
                continue
            segs = item.get("content") or item.get("summary") or []
            for seg in segs:
                if isinstance(seg, dict) and isinstance(seg.get("text"), str) and seg["text"]:
                    parts.append(seg["text"])
        return "".join(parts)

    # ── 原生工具调用：事件分流与累积 ────────────────────────────

    @staticmethod
    def _extract_tool_calls(output_list) -> list:
        """从 output 数组中提取 function_call 项（非流式与流式终态共用）

        output 是平级的 item 数组：message（正文）与 function_call（工具）并列，
        不是同一条消息的两个字段。只有 function_call 项属于工具通道。
        """
        calls = []
        if not isinstance(output_list, list):
            return calls
        for item in output_list:
            if isinstance(item, dict) and item.get("type") == "function_call":
                calls.append({
                    # 【关键】call_id 缺失时用 item.id 兜底：Responses 规范里二者是两个字段，
                    # 但 LM Studio 的实现可能只给 id。缺 call_id 会使 function_call_output
                    # 无法配对回上一轮的调用，工具执行结果永远回不到模型（整套工具化失效）
                    "call_id": item.get("call_id") or item.get("id") or "",
                    "name": item.get("name") or "",
                    "arguments": item.get("arguments") or "",
                    "_item_id": item.get("id") or "",
                })
        return calls

    @staticmethod
    def _match_tool_call(buf: list, data: dict):
        """按 item_id / output_index 定位事件对应的工具调用（兜底取最后一个）"""
        item_id = data.get("item_id")
        if item_id:
            for call in reversed(buf):
                if call.get("_item_id") == item_id:
                    return call
        index = data.get("output_index")
        if isinstance(index, int):
            for call in reversed(buf):
                if call.get("_index") == index:
                    return call
        return buf[-1] if buf else None

    def _route_tool_event(self, evt_type: str, data: dict) -> bool:
        """处理一条流式工具调用事件

        返回 True 表示该事件属于工具通道（不得并入正文）。四种事件：
          output_item.added               → 新建 function_call（拿到 call_id / name）
          function_call_arguments.delta   → 参数 JSON 片段（绝不能进正文）
          function_call_arguments.done    → 完整参数（覆盖累积值）
          output_item.done                → item 终态，其中的 arguments 最权威
        """
        if not evt_type:
            return False
        if evt_type.endswith("output_item.added"):
            item = data.get("item")
            if isinstance(item, dict) and item.get("type") == "function_call":
                self._tool_calls_buf.append({
                    "call_id": item.get("call_id") or item.get("id") or "",
                    "name": item.get("name") or "",
                    "arguments": item.get("arguments") or "",
                    "_item_id": item.get("id") or "",
                    "_index": data.get("output_index"),
                })
                return True
            return False
        if evt_type.endswith("function_call_arguments.delta"):
            delta = data.get("delta")
            target = self._match_tool_call(self._tool_calls_buf, data)
            if target is not None and isinstance(delta, str) and delta:
                target["arguments"] += delta
            return True
        if evt_type.endswith("function_call_arguments.done"):
            args = data.get("arguments")
            target = self._match_tool_call(self._tool_calls_buf, data)
            if target is not None and isinstance(args, str) and args:
                target["arguments"] = args
            return True
        if evt_type.endswith("output_item.done"):
            item = data.get("item")
            if isinstance(item, dict) and item.get("type") == "function_call":
                target = self._match_tool_call(self._tool_calls_buf, {"item_id": item.get("id")})
                if target is None:
                    self._tool_calls_buf.append({
                        "call_id": item.get("call_id") or item.get("id") or "",
                        "name": item.get("name") or "",
                        "arguments": item.get("arguments") or "",
                        "_item_id": item.get("id") or "",
                        "_index": data.get("output_index"),
                    })
                else:
                    target["call_id"] = (item.get("call_id") or item.get("id")
                                        or target["call_id"])
                    target["name"] = item.get("name") or target["name"]
                    if item.get("arguments"):
                        target["arguments"] = item["arguments"]
                return True
            return False
        return False

    def _parse_json_response(self, text: str) -> str:
        """
        解析可能包含 JSON 格式的响应
        
        某些情况下，LLM 可能返回类似 {'type': 'reasoning_text', 'text': '...'} 的 JSON 格式
        需要从中提取实际的文本内容
        
        【简化】Responses API 稳定后仅保留标准 json.loads 一层解析；
        早期的单引号修复 / ast.literal_eval / 正则提取等启发式兜底已移除
        （它们存在误伤合法 JSON 内容的可能）
        
        Args:
            text: LLM 原始响应文本
            
        Returns:
            提取后的纯文本内容
        """
        import json
        
        original_text = text
        text = text.strip()
        
        # 检查是否是 JSON/字典对象格式（以 { 开头）
        if text.startswith('{'):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                # 非合法 JSON，按普通文本原样返回
                return original_text
            
            # 如果成功解析为字典，提取 'text' 或 'content' 字段
            if isinstance(parsed, dict):
                for key in ('text', 'content'):
                    if key in parsed:
                        extracted = parsed[key]
                        if isinstance(extracted, str):
                            return extracted
                        elif isinstance(extracted, (dict, list)):
                            return json.dumps(extracted, ensure_ascii=False)
                        else:
                            return str(extracted)
                _auto_log("[调试]  未找到 'text' 或 'content' 字段，返回原始文本")
        
        # 返回原始文本（未检测到 JSON 格式）
        return original_text
    
    def chat(self, messages: list[dict], temperature: float = None, timeout: int = None,
             stage: str = "", stream: bool = True, max_tokens: int = MAX_OUTPUT_TOKENS,
             apply_session: bool = True, tool_choice: str = None,
             tool_outputs: list = None) -> str:
        """
        统一 LLM 调用入口（主会话链的唯一出口）

        【约定】任何面向主会话的请求都必须经由此方法：它会自动携带并推进
        self._previous_response_id，使所有调用共用同一条服务端会话链。
        
        Args:
            messages: 消息列表
            temperature: 生成温度（None 时使用实例默认值）
            timeout: 超时时间（秒），默认使用 LLM_API_TIMEOUT
            stage: 阶段标识（流式调用时用于日志与调试记录）
            stream: True=流式调用（推荐，防超时）；False=非流式
            max_tokens: 本次输出上限（默认取 config.MAX_OUTPUT_TOKENS，0/未设 = 服务端默认不限）；
                  轻量探测必须显式传小值。内部映射为 Responses API 的 max_output_tokens
                  （该端点的 max_tokens 被静默忽略，实测传 1 实际输出 108 token）
            apply_session: 是否接管本次返回的 response_id 为会话链头。
                  探测类调用传 False：校验通过前不得接管，否则会把一条已失效的
                  链当成主链继续用；新链头始终写入 last_response_id
            tool_choice: "auto"（None 默认）/ "none"（禁用工具）。none 会让服务端把工具段
                  从提示里整个去掉，与 auto 是两套前缀；在 auto 链上插一次 none 会整段
                  重算，故除“收口”这类一次性强制停手外不要用。
            tool_outputs: function_call_output 列表（回传上一轮的工具执行结果）；
                  非空时 input 改为结构化 item 列表（回执在前，本轮增量文本在后）
            
        Returns:
            LLM 生成的文本（错误时返回 ERROR_PREFIX 前缀字符串，可用 is_llm_error() 判断）；
            **原生工具调用不经返回值传递**，读取 self.last_tool_calls
            （工具轮次可以没有正文，此时返回空字符串而不得视为错误）；
            **推理文本同样不经返回值传递**，读取 self.last_reasoning
            （reasoning 与正文是两条独立事件链，混入正文会污染裸文本消费者）
        """
        current_temperature = temperature if temperature is not None else self.temperature
        # 【关键】每次调用先清空，避免调用方读到上一次调用残留的链头
        self.last_response_id = None
        # 【工具】同理清空：调用方只能读到本次调用产生的工具调用
        self.last_tool_calls = []
        # 【推理】同理：只暴露本次调用的思考（出口统一 join）
        self.last_reasoning = ""
        self._reasoning_buf = []
        # 【上下文采集】同步清空上次 usage（no-token 超时/引擎拒绝时不会误读残留值），
        # 并记录本次请求的 parent 作为「换链」判定锚点（响应 id 每次都变，只能靠 parent 关系识别）
        self.last_usage = None
        self._usage_parent_id = self._previous_response_id
        
        # 【封装】消息序列化统一在此完成，调用方无需再手动拼接
        if tool_outputs:
            # 【工具】回执按协议顺序排在最前：上一个响应的末尾是 function_call，
            # 本次输入先给它配对，再追加本轮增量文本；否则后端会认为该调用仍悬空
            input_content = list(tool_outputs) + self._messages_to_structured_input(messages)
        else:
            input_content = self._messages_to_input(messages)
        
        if stream:
            text = self._call_responses_api_streaming(
                input_content, current_temperature, stage=stage, timeout=timeout,
                max_tokens=max_tokens, apply_session=apply_session,
                tool_choice=tool_choice
            )
        else:
            # 解析可能的 JSON 格式响应（非流式路径保留兜底）
            text = self._parse_json_response(self._call_responses_api(
                input_content, current_temperature, timeout=timeout,
                max_tokens=max_tokens, apply_session=apply_session,
                tool_choice=tool_choice
            ))

        # 【推理】思考通道同样在出口收口：只落到 last_reasoning 供 debug 留档，
        # 绝不并入返回值——正文与思考的分流在解析层完成，消费方拿到的永远是纯正文。
        # 放在错误返回之前也成立：超时/中断时保留已收到的半截思考，便于排查。
        self.last_reasoning = "".join(self._reasoning_buf)

        # 【上下文采集】单入口收口：无论流式/非流式、成功/失败，都在出口判定一次
        self._record_usage(stage)
        # 【保活】成功调用即视为服务端「刚被增热」，通知外部窗口后移；
        # 失败/超时不算（服务端若已卡死，不能因为发生过请求就认为它热）
        if self._on_llm_activity is not None and not is_llm_error(text):
            try:
                self._on_llm_activity()
            except Exception:
                pass
        return text
    
    def _messages_to_input(self, messages: list[dict]):
        """
        将 messages 列表转换为 Responses API 的 input
        
        优化策略：
        - 首次请求：智能选择关键上下文，避免过长（延迟加载）
        - 后续请求：构建完整的对话历史（包含 assistant 消息）
        
        【新增】返回 str（纯文本，原有行为不变）或 list（含图像时的结构化 input）
        """
        # 【新增】多模态检测：存在结构化 content（图像）时构建结构化 input
        if any(isinstance(msg.get("content"), list) for msg in messages):
            return self._messages_to_structured_input(messages)
        
        # 如果没有 previous_response_id，说明是首次请求或 session 已重置
        if not self._previous_response_id:
            # 提取 system prompt
            system_prompt = ""
            conversation_parts = []
            
            for msg in messages:
                if msg["role"] == "system":
                    system_prompt = msg["content"]
                elif msg["role"] == "user":
                    # 自带 【EGO:】/【系统:】 角色标签的消息不再叠加 [用户] 前缀
                    conversation_parts.append(_apply_role_prefix("user", msg["content"]))
                elif msg["role"] == "assistant":
                    # 【修改】不过滤 <<EGO: >> 格式，原样传递
                    conversation_parts.append(_apply_role_prefix("assistant", msg["content"]))
        
            # 延迟加载策略：如果对话轮次过多，只保留最近的关键对话
            max_rounds = RESPONSES_API_MAX_INITIAL_ROUNDS
            max_parts = max_rounds * 3
            
            if len(conversation_parts) > max_parts:
                start_idx = len(conversation_parts) - max_parts
                recent_parts = conversation_parts[start_idx:]
                
                skipped_count = start_idx // 3
                summary_hint = f"[提示：之前有约 {skipped_count} 轮对话已被省略以优化性能，以下是最近的对话内容。]"
                
                parts = [system_prompt, summary_hint] + recent_parts
            else:
                parts = [system_prompt] + conversation_parts
            
            # 无 system prompt 时不产生前导空行（探测类请求只有一条用户消息）
            return "\n\n".join(p for p in parts if p)
        else:
            # 后续请求：构建完整的对话历史（包含 assistant 消息）
            input_parts = []
            
            for msg in messages:
                if msg["role"] == "user":
                    # 自带 【EGO:】/【系统:】 角色标签的消息不再叠加 [用户] 前缀
                    input_parts.append(_apply_role_prefix("user", msg["content"]))
                elif msg["role"] == "assistant":
                    # 【修改】不过滤 <<EGO: >> 格式，原样传递
                    input_parts.append(_apply_role_prefix("assistant", msg["content"]))
            
            # 返回所有消息的组合
            if input_parts:
                return "\n\n".join(input_parts)
            else:
                return ""
    
    # 【新增】构建多模态结构化 input（Responses API message items）
    def _messages_to_structured_input(self, messages: list[dict]) -> list:
        """
        将含图像的消息转换为 Responses API 结构化 input 列表。
        纯文本部分保持与原有逻辑相同的 "[用户]/[自己]" 前缀约定。
        """
        items = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "system":
                text = content if isinstance(content, str) else "".join(
                    p.get("text", "") for p in content
                    if isinstance(p, dict) and p.get("type") == "input_text"
                )
                if text:
                    items.append({"role": "system", "content": text})
                continue
            
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "input_text":
                        parts.append({
                            "type": "input_text",
                            "text": _apply_role_prefix(role, part.get("text", "")),
                        })
                    else:
                        # input_image 等结构原样透传
                        parts.append(part)
                items.append({"role": role, "content": parts})
            else:
                items.append({"role": role, "content": _apply_role_prefix(role, str(content))})
        
        return items

    def close(self):
        """关闭 Session，释放连接资源"""
        if hasattr(self, 'session'):
            self.session.close()
    
    def reset_and_reconnect(self):
        """
        完全重置连接：关闭旧 Session 并创建新 Session
        
        用于 /clear 等需要彻底清理资源的场景
        """
        # 先关闭旧连接
        self.close()
        
        # 创建新的 Session 和适配器
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=HTTP_POOL_CONNECTIONS,
            pool_maxsize=HTTP_POOL_MAXSIZE,
            max_retries=0
        )
        self.session.mount('http://', adapter)
        self.session.mount('https://', adapter)
        
        # 重置会话链（统一走 set_session_id，勿直写 _previous_response_id）
        self.set_session_id(None)
        self.last_response_id = None
        
        _auto_log("[系统] ✓ 已重置 LLM 连接并重建 Session")
    
    def _rebuild_session_keep_state(self):
        """仅重建连接、保留 _previous_response_id 会话链：用于连接层失败后的安全重连。
    
        与 reset_and_reconnect() 的区别：后者用于 /clear 等需要彻底清空会话的场景，
        会置 _previous_response_id = None；而连接层失败（ConnectionError）时本次请求
        并未成功，_previous_response_id 仍是上一轮有效的会话链 ID，必须保留以便重试延续上下文。
        """
        try:
            self.close()
        except Exception as e:
            _auto_log(f"[调试] 关闭旧 Session 失败（不影响重连）: {e}")
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=HTTP_POOL_CONNECTIONS,
            pool_maxsize=HTTP_POOL_MAXSIZE,
            max_retries=0
        )
        self.session.mount('http://', adapter)
        self.session.mount('https://', adapter)
        _auto_log("[系统] ✓ 已重建 Session（保留会话链，用于连接重连）")
    
    def __del__(self):
        """析构函数，确保 Session 被正确关闭"""
        try:
            self.close()
        except Exception:
            pass
        
    def warmup_session(self, messages: list[dict]) -> bool:
        """
        Session 预热：快速重建 KV cache
        
        Args:
            messages: 用于预热的消息列表
            
        Returns:
            bool: 预热是否成功
        """

        _auto_log("[预热] 开始重建 KV cache...")
        
        try:
            # 添加一个虚拟的用户输入来触发响应
            warmup_messages = messages.copy()
            warmup_messages.append({
                "role": "user",
                "content": "[请确认你已理解上述对话历史。回复'已就绪'即可。]"
            })
            
            # 使用低温度，快速响应（stage 仅供日志/调试辨识，不影响主会话链推进）
            # 【工具】用 auto 而非 none：none 会让服务端**不渲染工具段**（实测带同一组 tools
            # 时，none 的 input 与不带 tools 逐 token 相同，auto 多出 813）。预热本就要重放
            # 历史、自己付一次全量，但那一次留下的 KV 必须能被后续 main-chat 继承——用 none
            # 写下的是一套不同的序列，主链用 auto 时于工具段处分叉，没法接。
            response = self.chat(warmup_messages, temperature=TEMPERATURE_WARMUP,
                                 stage="prewarm", tool_choice="auto")
            
            # 【修复】错误契约必须判失败：原实现连 "[EGO 错误] …" 都走“响应不完美也算成功”，
            # 于是预热根本没跑时日志仍是 “✓ 预热完成”，排障被误导，且会让调用方误以为 KV 已建立
            if is_llm_error(response):
                _auto_log(f"[警告] ✗ 预热失败（服务端返回错误）: {str(response)[:80]}，"
                          f"将在首次请求时重建上下文", level=logging.WARNING)
                return False
            if "已就绪" in response or "ready" in response.lower():
                _auto_log(f"[预热] ✓ KV cache 重建完成，session_id: {self._previous_response_id}")
                return True
            # 非错误但措辞不同：历史已完整重放，KV 前缀已建立，仍视为成功（仅提醒措辞不符）
            _auto_log(f"[预热] ⚠ 预热响应不含就绪确认（历史已重放，不影响 KV 重建）: {response[:50]}...",
                      level=logging.WARNING)
            return True
        except Exception as e:
            _auto_log(f"[警告] ✗ 预热失败: {e}，将在首次请求时重建上下文", level=logging.WARNING)
            return False

    # ── 模型就绪确认（/api/v0/models 的 state）────────────────────────
    # 背景：模型未加载（或被 TTL 卸载、引擎崩溃后）时，任何生成请求都只会得到
    # “Model is unloaded.”；在启动链路里这会白烧一轮冷启动/预热，在对话里会
    # 以“EGO 无输出……”的形式污染历史与记忆。故先查只读接口确认 state。
    # 判定不了（端点 404 / 网络失败 / 列表里没有目标模型）一律降级放行，不阻断启动：
    # 宁可交给后续请求自行暴露，也不能因匹配不上就误拦。

    def _fetch_v0_models(self, timeout: int = None) -> list[dict]:
        """GET /api/v0/models 的模型项列表（含 state / loaded_context_length）

        Raises:
            Exception: 网络失败 / 非 2xx / 响应格式异常（由调用方决定如何处理）
        """
        base = self.api_base[:-3] if self.api_base.endswith("/v1") else self.api_base
        url = f"{base}/api/v0/models"
        resp = self.session.get(url, timeout=timeout or MODEL_DETECT_TIMEOUT)
        try:
            resp.raise_for_status()
            data = resp.json()
        finally:
            try:
                resp.close()
            except Exception:
                pass
        return [m for m in (data.get("data") or []) if isinstance(m, dict)]

    def _loaded_model_id(self) -> Optional[str]:
        """/api/v0/models 中 state == loaded 的**非嵌入**模型 id（无 / 多个 / 不可用 → None）

        仅当“恰好一个非嵌入模型已加载”时才返回（多槽位并行加载时无法判定主模型）。
        【修复】必须排除 type == embeddings：嵌入模型与主模型可能同时常驻 loaded，
        不过滤会导致 loaded 数量 >1 而退化为 /v1/models 列首项（可能是 embedding）。
        """
        try:
            items = self._fetch_v0_models(min(MODEL_DETECT_TIMEOUT, CONTEXT_INFO_TIMEOUT))
        except Exception:
            return None
        loaded = [str(m.get("id")) for m in items
                  if m.get("id") and str(m.get("state") or "").lower() == "loaded"
                  and str(m.get("type") or "").lower() != "embeddings"]
        return loaded[0] if len(loaded) == 1 else None

    def _match_model_item(self, items: list[dict]) -> Optional[dict]:
        """在 /api/v0/models 的项里定位主模型

        逐组解析（组间不透传，避免拿「同基名的另一个量化」冒充目标模型的 state）：
          1. 同名组里有 ``state=loaded`` 的 → 取之
          2. 同名组存在 → 取首项（state 如实反映，由调用方判定）
          3. 否则去量化后缀同名组（LM Studio 的 id 常带 ``@q4_k_xl`` 之类后缀，
             配置里常写基名）→ 同样先取 loaded，再回落到首项
          4. 都不命中 → None（调用方降级放行，不得阻断）

        【修复】原实现跨组直接取首个命中项：同基名下载了多个量化时，会锁到列表里
        靠前但 state=not-loaded 的那一项，导致 ensure_model_loaded 拒启动、每轮
        对话前也拒收；「组内优先 loaded」与 refresh_context_limit 的口径保持一致。
        """

        if not items:
            return None
        same = [it for it in items if it.get("id") == self.model]
        base_name = str(self.model or "").split("@")[0]
        based = ([it for it in items
                  if base_name and str(it.get("id") or "").split("@")[0] == base_name]
                 if base_name else [])
        for group in (same, based):
            if not group:
                continue
            for it in group:
                if str(it.get("state") or "").strip().lower() == "loaded":
                    return it
            return group[0]
        return None

    def probe_model_state(self) -> Optional[str]:
        """查询目标模型当前的 state（"loaded" / "loading" / "not-loaded" …）

        Returns:
            state 字符串（小写）；None = 无法判断（端点不可用 / 列表里没有目标模型），
            调用方一律按“可用”处理，不得因探不到就阻断。
        """
        try:
            # 每轮对话前都会探一次，必须用短超时（本地服务）：
            # 服务端挂住/网络黑洞时不能把首字延迟拖成几十秒
            items = self._fetch_v0_models(min(MODEL_DETECT_TIMEOUT, CONTEXT_INFO_TIMEOUT))
        except Exception as e:
            _auto_log(f"[调试] 模型 state 探测跳过（/api/v0/models 不可用: {e}）")
            return None
        item = self._match_model_item(items)
        if item is None:
            return None
        return str(item.get("state") or "").strip().lower() or None

    def warn_unknown_state(self, state) -> None:
        """未识别 state 的一次性提示（启动就绪检查 / 每轮前置探测共用去重）

        只提示一次，不阻断：未知取值交给后续真实请求暴露失败，
        那时会走引擎级故障分流（本轮作废、不写历史/记忆）。
        """
        if self._unknown_state_warned:
            return
        self._unknown_state_warned = True
        _auto_log(f"[警告] 无法判定模型 state（{state}），按可用处理继续：{self.model}",
                  level=logging.WARNING)

    def ensure_model_loaded(self, timeout: int = None) -> None:
        """启动期模型就绪确认：阻塞至目标模型 state == loaded

        state == loading → 按 MODEL_LOAD_POLL_INTERVAL 轮询等待（上限 MODEL_LOAD_WAIT_TIMEOUT）；
        其余取值分两类：
          · 明确未加载（not-loaded / not_loaded / unloaded）→ 立即判定失败；
          · 未识别的取值（LM Studio 日后新增或改名）→ 提示一次后放行，
            不凭一个没见过的字符串把启动挡死。

        Raises:
            ModelNotLoadedError: 目标模型确认未加载 / 加载超时
        """
        import time
        wait = MODEL_LOAD_WAIT_TIMEOUT if timeout is None else timeout
        deadline = time.time() + max(0, wait)
        last_state = None
        while True:
            state = self.probe_model_state()
            if state is None:
                _auto_log(f"[警告] 无法确认模型 state（/api/v0/models 不可用或未列出 {self.model}），"
                          f"跳过就绪检查", level=logging.WARNING)
                return
            if state == "loaded":
                _auto_log(f"[信息] ✓ 模型已就绪: {self.model}（state=loaded）")
                return
            if state != "loading":
                if is_definitely_not_loaded(state):
                    raise ModelNotLoadedError(
                        f"目标模型 {self.model} 当前状态为 {state}："
                        f"请先在 LM Studio 加载模型，再启动 EGO")
                self.warn_unknown_state(state)
                return
            if state != last_state:
                _auto_log(f"[信息] ⏳ 模型加载中（{self.model}），最大等待 {int(wait)}s...")
                last_state = state
            if time.time() >= deadline:
                raise ModelNotLoadedError(
                    f"等待模型加载超时（>{int(wait)}s）：{self.model} 仍为 loading，"
                    f"请先在 LM Studio 完成加载或在设置中确认可加载，再启动 EGO")
            time.sleep(max(1, MODEL_LOAD_POLL_INTERVAL))

    # ── 上下文占用采集（只读统计，不重建/不裁剪/不改请求体）────────────────
    # 数据全来自响应自带的 usage 与 /api/v0/models 的 loaded_context_length：不发额外生成请求。
    # 日志在调用线程落盘，显示层只读 last_context_info（不在 UI 线程发网络请求）。
    # 探测类调用（warmup/canary）只记 usage，不参与链基线与阶段行：
    # apply_session=False 的探测不推进主链，其 input 也不代表真实上下文。
    _CHAIN_EXEMPT_STAGES = ("warmup", "canary")

    @staticmethod
    def _normalize_stage(stage: str) -> str:
        """阶段归一化：剥掉 -retry/-Round-N/-Batch-N/Step N 后缀，EGO→chat，空→warmup"""
        s = (stage or "").strip()
        s = re.sub(r"-retry$", "", s)
        s = re.sub(r"(-Round-\d+)+$", "", s)
        s = re.sub(r"-Batch-\d+$", "", s)
        s = re.sub(r"\s*Step\s*\d+$", "", s).strip()
        if not s:
            return "warmup"
        return "chat" if s == "EGO" else s

    @staticmethod
    def _fmt_tokens(n) -> str:
        """token 数缩写（日志/状态栏用）：14210 → 14.2k"""
        if not n:
            return "0"
        if n >= 100000:
            return f"{n / 1000:.0f}k"
        if n >= 10000:
            return f"{n / 1000:.1f}k"
        return str(int(n))

    def refresh_context_limit(self, force: bool = False) -> Optional[int]:
        """取上下文总长度（分母）：/api/v0/models 的 loaded_context_length，带 TTL 缓存

        失败只提示一次、且失败后把 TTL 放宽 4 倍再重试：服务未启动时
        既不能拖慢首轮对话，也不能每轮刷一条告警。返回 None = 上限未知，
        显示层降级为只报 tokens（不拿 max_context_length 充当上限，避免虚报余量）。
        """
        import time
        if not CONTEXT_MONITOR_ENABLED:
            return None
        now = time.time()
        if not force and now < self._ctx_limit_ts:
            return self._ctx_limit

        try:
            # 【复用】与模型就绪确认同一取数出口（/api/v0/models）
            items = self._fetch_v0_models(CONTEXT_INFO_TIMEOUT)
            # 匹配优先级：同名且 loaded → 唯一的 loaded 非嵌入项 → 唯一带 loaded_context_length 的非嵌入项
            # 【修复】回退候选须排除 type == embeddings：嵌入模型与主模型可同时常驻，
            # 不排除就可能把 embedding 的上下文窗口（如 2048）当作主模型上限（显示上千 %）
            def _is_embedding(m: dict) -> bool:
                return str(m.get("type") or "").lower() == "embeddings"
            target = next((m for m in items
                           if m.get("id") == self.model and m.get("state") == "loaded"), None)
            if target is None:
                loaded = [m for m in items
                          if m.get("state") == "loaded" and not _is_embedding(m)]
                if len(loaded) == 1:
                    target = loaded[0]
            if target is None:
                cands = [m for m in items
                         if m.get("loaded_context_length") and not _is_embedding(m)]
                target = cands[0] if len(cands) == 1 else None

            limit = int((target or {}).get("loaded_context_length") or 0)
            if limit > 0:
                if self._ctx_limit and self._ctx_limit != limit:
                    _auto_log(f"[上下文] ⟲ 上下文容量变更: {self._ctx_limit} → {limit}")
                self._ctx_limit = limit
                self._ctx_limit_warned = False
                self._ctx_limit_ts = now + CONTEXT_INFO_CACHE_TTL
                return limit
            self._ctx_limit = None
            self._ctx_limit_ts = now + CONTEXT_INFO_CACHE_TTL
            if not self._ctx_limit_warned:
                _auto_log("[上下文] 未取到 loaded_context_length，上限未知（仅统计 tokens）")
                self._ctx_limit_warned = True
            return None
        except Exception as e:
            self._ctx_limit = None
            self._ctx_limit_ts = now + CONTEXT_INFO_CACHE_TTL * 4
            if not self._ctx_limit_warned:
                _auto_log(f"[上下文] 上限获取失败: {e}；{CONTEXT_INFO_CACHE_TTL * 4}s 后重试")
                self._ctx_limit_warned = True
            return None

    def _record_usage(self, stage: str) -> None:
        """采集单次调用的 usage：换链判定 → 累积到阶段桶 → 按需落盘

        流式路径在 response.completed 里取 usage，非流式在响应顶层取；
        input_tokens 是「同一条链上的累计值」，取到即是当前上下文占用。
        """
        if not CONTEXT_MONITOR_ENABLED:
            return
        usage = self.last_usage
        if not isinstance(usage, dict):
            return
        input_tokens = int(usage.get("input_tokens") or 0)
        if input_tokens <= 0:
            return
        output_tokens = int(usage.get("output_tokens") or 0)
        details = usage.get("input_tokens_details")
        cached = int((details or {}).get("cached_tokens") or 0) if isinstance(details, dict) else 0

        norm = self._normalize_stage(stage)
        self._usage_seq += 1

        # 1) 换链判定：parent 必须等于「上次调用推进出的 id」才算同一条链。
        #    响应 id 每次都变，不能当「链」标识；靠 parent 关系才能识别
        #    /clear、纯思考流回滚、会话重建、重启复用这四种链头变更
        parent = self._usage_parent_id
        new_chain = False
        if norm in self._CHAIN_EXEMPT_STAGES:
            # 探测类：不取基线、不刷显示，但**必须跟着链头走**。
            # 保活探测是链内探测（apply_session=True，会推进 previous_response_id），
            # 口令 canary 校验通过后由调用方接管新链头；若此处不跟随，下一次真实调用
            # 的 parent 就对不上 _usage_last_id，会误报「新链」并把基线重置掉
            # （实测：Session-Init → warmup → 首轮对话 会凭空报一次换链）。
            # 仅当探测确实接在已知链头上时才跟随：无链冷启动 / 失败探测不碰锚点。
            if (self._usage_last_id is not None and parent == self._usage_last_id
                    and self.last_response_id):
                self._usage_last_id = self.last_response_id
        else:
            same_chain = self._usage_last_id is not None and parent == self._usage_last_id
            if not same_chain:
                # 首次建立基线（_usage_last_id 为 None）不算「换链」：
                # 否则每次启动后的首轮对话都会提示「本轮发生过换链」
                if self._usage_last_id is not None:
                    new_chain = True
                    _auto_log("[上下文] ⟲ 会话链已切换（新链），基线重置")
                self._usage_baseline = input_tokens
            self._usage_last_id = self.last_response_id or parent

        # 2) 累积到阶段桶（阶段切换时先把上一阶段落盘，避免跨阶段数据混行）
        b = self._usage_bucket
        if b["calls"] and b["stage"] != norm:
            self._flush_usage_row()
            # _flush_usage_row 末尾会换上全新空桶，这里的局部变量 b 仍指向旧桶；
            # 不重新取引用的话，本次调用的统计会写进已丢弃的旧桶而静默丢失
            # （实测：chat 两轮 → Self-Definition 时，Self-Definition 整行不落盘）
            b = self._usage_bucket
        b["stage"] = norm
        b["calls"] += 1
        b["max_input"] = max(b["max_input"], input_tokens)
        b["last_input"] = input_tokens
        b["max_out"] = max(b["max_out"], output_tokens)
        b["max_cached"] = max(b["max_cached"], cached)
        b["last_cached"] = cached
        b["new_chain"] = b["new_chain"] or new_chain

        # 3) 实时快照：多轮阶段要到循环出口才汇总，期间状态栏靠它看到「本轮此刻」的值
        if norm not in self._CHAIN_EXEMPT_STAGES:
            self._live_info = self._build_info(norm, input_tokens, b["max_input"],
                                               b["calls"], b["max_out"], b["max_cached"],
                                               b["new_chain"])

        # 4) 落盘判据：多轮阶段（*-Round-N*）只累积，由循环出口 flush_usage() 汇总；
        #    单次调用阶段（Think step / 冷启动 / 重建 / 自省 / 探测）立即一行
        if "-Round-" not in (stage or ""):
            self._flush_usage_row()

    @staticmethod
    def _new_bucket() -> dict:
        """新建空聚合桶（一个阶段内多次调用的累积容器）"""
        return {"stage": "", "calls": 0, "max_input": 0, "last_input": 0,
                "max_out": 0, "max_cached": 0, "last_cached": 0, "new_chain": False}

    def _build_info(self, stage, last_input, peak, calls, max_out, max_cached, new_chain) -> dict:
        """由桶内数据生成占用快照（日志行 / 状态栏 / 命令共用同一套口径）

        只读 `_ctx_limit` 缓存，不在采集路径发网络请求；上限未知时 ratio 为 None，
        显示层据此降级为「只报 tokens」，不拿 max_context_length 冒充上限。
        """
        limit = self._ctx_limit
        ratio = (peak / limit) if limit else None
        return {
            "stage": stage,
            "input_tokens": last_input,
            "peak_input": peak,
            "limit": limit,
            "ratio": ratio,
            "remaining": (limit - peak) if limit else None,
            "delta_chain": (peak - self._usage_baseline) if self._usage_baseline is not None else None,
            "delta_prev": (last_input - self._usage_prev_input) if self._usage_prev_input is not None else None,
            "cached": max_cached,
            "output_peak": max_out,
            "calls": calls,
            "new_chain": new_chain,
            "level": ("unknown" if ratio is None else
                      "crit" if ratio >= CONTEXT_CRIT_RATIO else
                      "warn" if ratio >= CONTEXT_WARN_RATIO else "ok"),
            "enabled": CONTEXT_MONITOR_ENABLED,
        }

    def _flush_usage_row(self) -> None:
        """把累积桶汇总成一行日志，并刷新 last_context_info（显示层数据源）"""
        b = self._usage_bucket
        if not b["calls"]:
            return
        self.refresh_context_limit()   # 只为刷新 _ctx_limit（TTL 内不发请求）
        info = self._build_info(b["stage"], b["last_input"], b["max_input"],
                                b["calls"], b["max_out"], b["max_cached"], b["new_chain"])
        peak, limit, ratio = info["peak_input"], info["limit"], info["ratio"]
        exempt = b["stage"] in self._CHAIN_EXEMPT_STAGES

        if ratio is None:
            head = f"峰值 {peak} (上限未知)"
        else:
            head = f"峰值 {peak} ({ratio * 100:.1f}%/{limit} 余{self._fmt_tokens(limit - peak)})"
        # 探测类的 input 不代表真实上下文，链内/环比对它没有意义，不打以免误读
        if not exempt:
            if info["delta_chain"] is not None:
                head += f" 链内{info['delta_chain']:+d}"
            if info["delta_prev"] is not None:
                head += f" 环比{info['delta_prev']:+d}"
        tail = f"调用{b['calls']} out峰值{b['max_out']}"
        if b["max_cached"]:
            tail += f" cached峰值{b['max_cached']}"
        # 「未缓存」= 末次调用真正需要重算 prefill 的 token 数（≈ 新增量）。
        # 它是判断「服务端 KV 是否被重建」最直接的指标：接近 input 就是整段重算，
        # 只有几百则说明前缀缓存生效、本轮是增量。
        tail += f" 未缓存≈{max(b['last_input'] - b['last_cached'], 0)}"
        _auto_log(f"[上下文] {b['stage']:<15}| {head} | {tail}")

        # 探测类调用（warmup/canary）到此为止：其 input 不代表真实上下文（无 system/
        # 历史），不能拿去刷新显示值或当环比基准，否则状态栏会闪一下小数值
        if exempt:
            self._usage_bucket = self._new_bucket()
            return

        # 告警只在「级别升级」时提示一次：跨阶段反复刷同一条没有价值
        level = info["level"]
        order = {"ok": 0, "unknown": 0, "warn": 1, "crit": 2}
        if order[level] > order[self._usage_alert_level]:
            if level == "crit":
                _auto_log(f"[上下文] ✗ 已用 {ratio * 100:.1f}% ({peak}/{limit})，建议尽快重建会话链",
                          level=logging.ERROR)
            elif level == "warn":
                _auto_log(f"[上下文] ⚠ 已用 {ratio * 100:.1f}% ({peak}/{limit})，接近上限",
                          level=logging.WARNING)
        self._usage_alert_level = level

        self.last_context_info = info
        # 汇总已取代实时快照：否则状态栏会一直停在阶段末的那次调用上
        self._live_info = {}
        self._usage_prev_input = b["last_input"]
        self._usage_bucket = self._new_bucket()

    def flush_usage(self) -> None:
        """循环出口落盘（幂等）：把 *-Round-N* 累积的桶汇总成一行"""
        try:
            self._flush_usage_row()
        except Exception as e:
            _auto_log(f"[调试] 上下文汇总失败: {e}")

    def get_context_info(self) -> dict:
        """上下文占用快照（只读内存字段、不发请求；供 GUI 状态栏 / CLI / 命令使用）

        优先返回实时快照：多轮阶段未到出口 flush 时，它是「此刻」的值；
        阶段汇总后实时快照被清空，回退到带环比/告警的落盘值。
        """
        return dict(self._live_info or self.last_context_info)