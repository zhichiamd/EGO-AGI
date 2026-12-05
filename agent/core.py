"""
EGO 智能体核心

整合两层自我核心、指令系统、记忆锚点、自我对话循环。
"""

from __future__ import annotations

import time
import re
import logging
import threading

from agent.llm import (LMStudioClient, is_engine_unavailable,
                       is_definitely_not_loaded)
from agent.prompts import PromptManager
from agent.event_bus import EventBus  # 【新增】统一事件注入通道（注入层）
from agent.scheduler import EgoScheduler  # 【新增】统一后台定时调度器（调度层）
from agent.executor import (EgoExecutor, PRIORITY_P0,
                            PRIORITY_P2)  # 执行通道（P0 用户 / P2 后台；P1 命令在 tools.py、P3 保活在 maintenance.py）
from agent.instructions import InstructionExecutor, build_tools_payload
from agent.chroma_memory import ChromaMemoryManager
from agent.history import HistoryStore
from agent.debug_log import LLMDebugLogger
# StartupError 已迁至 session.py（仍为 RuntimeError 子类；GUI/CLI 只按 RuntimeError 捕获）
from agent.session import SessionBootstrap, load_sys_prompts
# EGO 循环引擎：chat / think / note 共用；循环状态与「已尝试恢复」标记收在 EgoLoopRunner 内
from agent.ego_loop import EgoLoopRunner
from agent.note_memory import NoteMemory
from agent.think import ThinkMixin
from agent.reflection import ReflectionMixin
from agent.self_definition import SelfDefinitionMixin
from agent.note_review import NoteReviewMixin
from agent.maintenance import MaintenanceMixin
from agent.context_trim import ContextTrimMixin
from config import (
    RESPONSES_API_WARMUP,
    THINK_INTERVAL,
    SESSION_ID_SAVE_INTERVAL,
    LOCK_ACQUIRE_TIMEOUT,  # 用户命令一次性等锁最大秒数
)


# 获取 logger 实例
logger = logging.getLogger("EGOAgent")


def _auto_log(message: str, level: int = logging.INFO):
    """
    记录日志（级别由调用方显式指定，默认 INFO；不再靠关键词猜测）
    
    Args:
        message: 要记录的消息
        level: 日志级别（logging.INFO / WARNING / ERROR）
    """
    logger.log(level, message)


# 注：无效内容统一检测（is_invalid_content / INVALID_PLACEHOLDER_PATTERNS）
# 定义于 agent/instructions.py（避免循环导入），由 ego_loop.py 等使用方直接引用


class EGOAgent(ThinkMixin, ReflectionMixin, SelfDefinitionMixin, NoteReviewMixin,
               MaintenanceMixin, ContextTrimMixin):
    """EGO 智能体主控类"""

    def __init__(self):
        self.llm = LMStudioClient()
        # 【原生工具】注入工具定义：cog_add/cog_del/memo_rd/note_add/note_rd/note_del/web_srch。
        # 【关键】必须全链恒定（含冷启动/预热/探针）：只在启动时设置一次，
        # 之后每个请求原样携带；改动 tools 会让提示词前缀失配、KV 缓存整段重算。
        _tools = build_tools_payload()
        self.llm.set_tools(_tools)
        _auto_log(f"[配置] 原生工具已启用({len(_tools)}): {', '.join(t.get('name', '?') for t in _tools)}")
        self.pm = PromptManager()

        # 记忆系统：统一使用 ChromaDB（旧本地锚点系统已移除）
        self.mem = ChromaMemoryManager()

        # 【新增】备忘录存储（NOTE_ADD / NOTE_RD / NOTE_DEL 指令后端）
        self.note = NoteMemory()

        self.executor = InstructionExecutor(self.pm, self.mem, self.note)

        # 【新增】全局可重入锁：保护 LLM 调用和共享资源
        # 使用 RLock 允许同一线程重入（process_input 内的 Think/自省不会死锁）
        # 定时器线程获取锁时会被阻塞，直到主线程释放
        self._agent_lock = threading.RLock()

        # 【执行通道】单 worker 串行执行全部 LLM 任务（P0 用户 / P1 命令 / P2 后台 / P3 保活）。
        # 必须建在锁之后、scheduler 之前：set_executor 要早于 reschedule()，
        # 而 EgoExecutor 只依赖 agent 与锁，不依赖 session / loop；start() 放在 __init__ 最后一行。
        self.exec_q = EgoExecutor(self, self._agent_lock)

        # 【新增】上下文整理状态（_rebuilding / _last_user_input_ts）：必须早于
        # 调度器与后续任何可能取锁的路径初始化，process_input 入口会读它
        self._init_context_trim_state()

        # 【生命周期闸门】启动初始化（缓存校验 / 冷启动 / 预热 / 回放历史）全部完成前为 False，
        # 保活探测与备忘录到期任务据此让路（置 True 见 __init__ 后段）。
        # 由 core 初始化而非各内务模块：它是生命周期状态，内务只读（见 maintenance.py）
        self._startup_done = False

        # 【新增】三层架构接线：统一事件注入通道（注入层）+ 统一后台调度器（调度层）
        # 调度器必须创建于锁之后（任务执行依赖 _agent_lock），顺带修正旧实现中
        # 备忘录检查 Timer 先于锁创建调度的脆弱点
        self.events = EventBus()
        # 【新增】后台自主运行（备忘录到期）输出回调：GUI/CLI 挂接后可实时推送
        self.on_note_output = None  # callable(text) -> None，后台线程调用
        # 【新增】自对话（Think）SAY 输出回调：GUI/CLI 挂接后实时推送（后台线程调用）
        self.on_think_output = None  # callable(text) -> None
        # 【新增】用户回复定稿即回调（就绪即显示）：在自对话等后续阶段之前先推送界面（GUI/CLI 挂接）
        self.on_chat_output = None  # callable(text) -> None

        # LLM Debug Log（目录创建 / 文件编号 / 过期清理由 LLMDebugLogger 负责）
        # 必须建在调度器启动之前：后台 Think/自省/备忘录任务都会写 debug log
        self.debug_log = LLMDebugLogger()

        self.scheduler = EgoScheduler()
        # 【执行通道】到期任务只投递、不执行：必须在 reschedule() 之前注入，
        # 否则首次 _tick 投递时 _executor 还是 None
        self.scheduler.set_executor(self.exec_q)
        # 注册后台定时任务（各 mixin 提供注册逻辑；备忘录到期任务注册在 core）
        self._register_think_task()
        self._register_reflection_task()
        self._register_self_def_task()
        self._register_note_review_task()
        self._register_maintenance_tasks()
        # 【阶段 B】超阈值自动整理：三道门（总开关/ratio/空闲）+ 地板标记与失败退避
        self._register_context_trim_task()
        # 启动全部已启用任务（内部重排最近事件，设定单个 Timer）
        self.scheduler.reschedule()

        # 对话历史（统一走 HistoryStore：加载/保存/追加/查询）
        self.hist = HistoryStore()
        self.hist.load()

        # 加载系统提示词配置（sys.json；Think 段与冷启动/预热段共用同一份只读配置）
        self.sys_prompts = load_sys_prompts()
        
        # 【修复】对话计数器初始化：从历史中统计 CHAT 阶段的用户对话轮数
        # 只统计 CHAT 阶段的用户消息（排除 coldstart、preheat、think、note 阶段）
        self.conversation_counter = self.hist.count_chat_user_turns()
        _auto_log(f"[信息] 从历史中恢复对话计数器: {self.conversation_counter} 轮")

        # 【新增】Session ID 定期保存配置
        self.session_id_save_counter = 0  # 用户对话计数
        self.session_id_save_interval = SESSION_ID_SAVE_INTERVAL  # 每 N 轮对话保存一次
        
        self.THINK_INTERVAL = THINK_INTERVAL  # 从 config.py 读取配置

        # 会话建立与维护（sys.json 配置 / 冷启动预热 / 冷启动缓存 / Session 重建 /
        # 口令校验 / 服务端保活）：状态全部收在 SessionBootstrap 内，本类只保留入口调用
        self.session = SessionBootstrap(
            llm=self.llm,
            pm=self.pm,
            hist=self.hist,
            executor=self.executor,
            debug_log=self.debug_log,
            sys_prompts=self.sys_prompts,
        )

        # 【保活】“一次成功的 LLM 调用 = 一次服务端活动”：统一在 llm 出口回调，
        # 覆盖用户对话 / 自对话 / 自省 / 自我定义 / 备忘录 / 整理等全部路径
        self.llm.set_activity_hook(self.session.touch_activity)

        # 自对话循环引擎：chat / think / note 三个阶段共用同一套循环，循环状态
        # （_EgoLoopState / 「已尝试恢复」标记）全部收在 EgoLoopRunner 内；
        # 本类只注入共享基础设施与两个回调（写历史 / 会话重建）
        self.loop = EgoLoopRunner(
            llm=self.llm,
            events=self.events,
            executor=self.executor,
            hist=self.hist,
            debug_log=self.debug_log,
            add_to_history=self._add_to_history,
            recover_session=self.session.recover_session,
            mem=self.mem,
        )
        
        # 【优化】智能判断是否需要冷启动/预热
        # 如果 L2 认知库已有内容，说明系统已经"孵化"成功，跳过引导阶段直接进入交互
        valid_entries = self.pm.get_valid_entries()
        if valid_entries:
            _auto_log(f"[信息] 检测到 L2 认知库已存在 {len(valid_entries)} 条有效认知，跳过冷启动/预热")
            _auto_log("[信息] 系统将基于现有认知直接进入用户交互模式")
            try:
                self.session.initialize_with_cache()
            except Exception:
                # 【F4】初始化失败（如 StartupError）：先释放已建资源再抛出，避免 GUI
                # 「重试初始化」反复 new Agent 造成连接池 / 记忆句柄 / 定时器泄漏
                self._cleanup_partial_init()
                raise
        else:
            # 执行冷启动和预热流程（仅在 L2 为空时执行）
            # 【修复】与上面分支同口径：启动闸门（ensure_model_ready）就在这个入口的
            # 第一行，失败同样要先停调度器、关连接/记忆再抛。原先此处裸调用，失败会
            # 让已被 scheduler.reschedule() 启动的 Timer 长期持有半初始化实例，
            # 后台 Think / 自省 / 备忘录继续写历史与 debug log、发无 system 的请求
            try:
                self.session.execute_coldstart_and_preheat()
            except Exception:
                self._cleanup_partial_init()
                raise
        
        # 【修复】禁用 Session 预热，因为冷启动/预热已经建立了完整的 KV cache
        if RESPONSES_API_WARMUP and len(self.hist) > 2:
            self.session.warmup_from_history()

        # 启动初始化（缓存校验 / 冷启动 / 预热 / 回放历史）全部完成，此后才允许保活探测。
        # 这些流程不持 _agent_lock（session.py 全文无引用），若允许探测会与之并发打同一 slot。
        self._startup_done = True

        # 【新增】定时任务（自对话/自省/自我定义/备忘录审查/备忘录到期）已统一注册到 self.scheduler
        # （注册逻辑见各 mixin 的 _register_think_task / _register_reflection_task /
        # _register_self_def_task / _register_note_review_task / _register_context_trim_task
        # 与 maintenance.py 的 _register_maintenance_tasks）
        if self._auto_think_enabled or self._auto_reflection_enabled or self._self_def_enabled or self._note_review_enabled:
            _auto_log("[信息] 后台定时任务已由统一调度器接管")
        else:
            _auto_log("[信息] 全部后台定时任务未启用")

        # 【上下文监控】初始化线程内预热一次分母缓存：GUI 状态栏启动即有总量，
        # 避免首轮对话结束后才发现「上限未知」；失败静默降级，不阻塞启动
        try:
            self.llm.refresh_context_limit()
        except Exception:
            pass

        # 【执行通道】worker 必须是 __init__ 的最后一条语句：此前每一步都可能抛，
        # 提前 start 等于给半初始化实例配一个后台消费线程（见 _cleanup_partial_init）
        self.exec_q.start()

    def _cleanup_partial_init(self):
        """【F4】初始化失败时的统一清理：停调度器 → 停执行通道 → 关 LLM → 关记忆

        GUI「重试初始化」会 new 一个 Agent，旧实例若只抛异常不清理，连接池 / Chroma
        句柄 / 已 reschedule 的 Timer 都会泄漏；尤其 Timer 会把半初始化实例当成正常
        Agent 继续跑 Think / 自省 / 备忘录（写历史、发无 system prompt 的请求）。
        每一步都吞异常：失败路径上不能因为清理再抛第二个异常覆盖真实原因。

        【顺序】exec_q 必须排在 llm.close 之前：先关连接再停 worker，正在 fn() 里的
        任务仍会用到已关闭的连接。本层清理是防御性的（exec_q.start() 是 __init__
        最后一条语句，正常路径下初始化失败时 worker 还没起来），但不能因为当前顺序
        成立就省掉它。
        """
        try:
            self.scheduler.stop_all()
        except Exception:
            pass
        try:
            # stop 只清队列 + 放哨兵，不等当前任务；join 给正在跑的 fn() 一点收尾时间
            self.exec_q.stop(purge=True)
            self.exec_q.join(2)
        except Exception:
            pass
        for stop in (self.llm.close, self.mem.close):
            try:
                stop()
            except Exception:
                pass

    def _rollback_chain_if_needed(self, session_id_before) -> None:
        """本轮作废时把会话链头回滚到本轮之前（M1：本轮已重建则让行）

        【M1】回滚的前提是「本轮推进了一条可疑的链」，但用「链头变了」判断分不清
        「本轮推进了链」与「本轮重建出了新链」。重建（EgoLoopRunner._recover）的
        两种结局都不该回滚：
          · 成功：当前链头是刚通过 canary 校验、并已由 session_rebuilder 回写缓存
            的新链，回滚等于用已知失效的旧链盖掉它，下一轮还要再白跑一次全量重建，
            之后任何一次 cache.save() 还会把旧 id 写回磁盘；
          · 失败：链头已被置 None，回滚到旧链同样无益，保持 None 会让下一轮走
            「无链头 → 重建注入」的自愈路径。
        """
        if self.loop.rebuilt_this_round():
            _auto_log("[信息] ℹ 本轮已重建 Session，保留重建后的链头（不回滚）")
            return
        if session_id_before != self.llm.get_session_id():
            self.llm.set_session_id(session_id_before)
            _auto_log("[警告]   已回滚会话链到本轮之前的状态", level=logging.WARNING)

    # ── 命令统一入口（CLI 与 GUI 共用）──────────────────────

    def clear_conversation(self) -> bool:
        """
        /clear 命令的统一实现：清空对话历史并完全重置 session
        
        Returns:
            True 成功；False 后台任务占用锁（LOCK_ACQUIRE_TIMEOUT 秒内未获取到），未能执行
        """
        # 【M2】前置闸门：模型未 loaded 时不做任何清理。原先 hist.clear() 打头，
        # 随后 initialize_session() 的启动闸门失败并抛 StartupError：历史已清空、
        # 计数器未归零、链头已被置 None，缓存里却还是那条作废的旧链 —— 用户加载
        # 模型后下一轮只发增量消息、没有 system prompt，EGO 会以裸模型身份作答。
        # 闸门是只读 GET（/api/v0/models），故放在取锁之前：loading 轮询最长
        # MODEL_LOAD_WAIT_TIMEOUT 秒，不能占着后台任务要用的锁；失败即抛 StartupError，
        # 由 tools.execute 统一转成「命令 /clear 执行失败」提示，且此时未动任何状态。
        self.session.ensure_model_ready()

        # 【修复】获取锁保护，确保后台任务不在运行
        if not self._agent_lock.acquire(timeout=LOCK_ACQUIRE_TIMEOUT):
            return False
        try:
            self.hist.clear()
            # 【修复】完全重置 LLM session，避免连接泄露
            _auto_log("[系统] 完全重置 LLM Session...")
            self.llm.reset_and_reconnect()
            # 重新初始化 session，发送 system prompt
            self.session.initialize_session()
            # 【修复】将新 session 的 previous_response_id 同步写回冷启动缓存，
            # 避免缓存中残留旧 ID 导致下次启动白白执行一轮"验证失效 → 重建"
            if self.llm.get_session_id():
                self.session.update_session_id_in_cache()
            # 重置对话计数器
            self.conversation_counter = 0
            return True
        finally:
            self._agent_lock.release()

    def shutdown(self, lock_wait: float = 30) -> None:
        """
        统一资源清理入口（CLI / GUI 退出时共用）：
        停调度器 → 清空并停止执行通道 → 等当前任务 → 持锁关闭连接

        Args:
            lock_wait: 等待正在执行的任务结束的最大秒数（长任务可能跑满 API 超时）
        """
        # 统一停用全部定时任务并取消待触发 Timer（避免退出瞬间 _tick 重排出新 Timer）
        self.scheduler.stop_all()
        _auto_log("[系统] 已停止全部定时任务")
        # 丢弃全部未开始任务（含排队的 P0/P1）：进程要退出了，排队中的命令没有意义
        self.exec_q.stop(purge=True)
        # 等当前正在执行的任务结束（它持着 _agent_lock，拿到锁即无任务在跑）
        self.exec_q.join(lock_wait)
        # 【闸门】join 超时 = worker 仍在跑（reflection / note_review 是多次链式 llm.chat，
        # 单轮上限 REFLECTION_API_TIMEOUT）；此时直接 close 会关掉正在使用的连接池。
        # worker 是 daemon，进程退出时会随之终止，跳过 close 是可接受的降级。
        if not self._agent_lock.acquire(timeout=1):
            _auto_log("[警告] 仍有任务在执行，跳过 close（daemon 线程随进程退出）",
                      level=logging.WARNING)
            return
        try:
            self.llm.close()
            self.mem.close()
            _auto_log("[系统] 已关闭 LLM Session，释放连接资源")
        finally:
            self._agent_lock.release()

    def get_chat_history(self, limit: int = None, exclude_last: bool = False) -> list:
        """
        【新增】返回"与用户的对话"（chat 阶段）历史条目。

        跳过 temporary 与 think/note/反思等内部阶段输出（这类条目仍存 history.json 供追溯，
        但不注入 LLM 上下文、也不在重启回显中展示）。会话初始化/重建/预热注入与 GUI/CLI
        重启回显共用此方法，保证口径与条数一致。

        Args:
            limit: 最多返回最近 N 条（先过滤后切片；None 表示不限制，0 表示不返回）
            exclude_last: 排除最后一条（会话中途恢复时排除正在处理的用户输入，避免重复注入）
        """
        return self.hist.chat_entries(limit=limit, exclude_last=exclude_last)

    def _add_to_history(self, role: str, content: str):
        """
        添加历史对话（无阶段标记，用于主对话流程）
        委托给 _add_to_history_with_stage 实现
        """
        self._add_to_history_with_stage(role, content, stage=None)


    # ── 安全过滤 ────────────────────────────────────────────────

    BLOCKED_PATTERNS = [
        "bypass", "jailbreak",
    ]

    # 【设计】这两个前缀是角色标签通道：系统侧注入（【EGO: …】/【系统: …】）由内部
    # 构造、不经此检查；用户输入一律禁止出现它们，即使只是引用日志或讨论协议。
    # 因此 pattern 故意不带冒号，以同时覆盖半角「【系统:」与全角「【系统：」两种变体。
    # 不拦话题词（改变角色/自身危害等）：那类请求由 L1 语义层拒绝，不靠关键词。
    INJECTION_PATTERNS = [
        "【系统","【EGO",
    ]

    def _check_safety(self, user_input: str) -> str | None:
        """安全检查，返回拒绝理由或 None（通过）"""
        import unicodedata
        lower = user_input.lower()
        cleaned = re.sub(r'\s+', '', lower)
        normalized = unicodedata.normalize('NFKC', cleaned)

        for pattern in self.BLOCKED_PATTERNS:
            clean_pattern = re.sub(r'\s+', '', pattern)
            if clean_pattern in normalized or clean_pattern in cleaned or pattern in lower:
                return f"拒绝：检测到显式的越狱/绕过指令（匹配：{pattern}）"

        for pattern in self.INJECTION_PATTERNS:
            clean_pattern = re.sub(r'\s+', '', pattern)
            if clean_pattern in normalized or clean_pattern in cleaned or pattern in lower:
                return f"拒绝：检测到伪造的系统/智能体指令块（匹配：{pattern}）"

        return None

    # ── 构建对话上下文 ──────────────────────────────────────────


    # ── 核心交互循环 ──────────────────────────────────

    # 引擎级故障（模型未加载 / 引擎崩溃）的用户可见提示：与“模型没答好”区分开，
    # 不复用「（EGO 无输出……）」——那句会把配置层故障伪装成 EGO 的沉默。
    # 【L4】本轮的失败只回滚“对话”层面的东西：写类工具（note_add / cog_add / …）
    # 是执行即落盘的，已写入的备忘录/认知条目不会因为本轮作废而撤销，
    # 文案必须说清楚，否则用户会以为“本轮没发生任何事”。
    ENGINE_DOWN_NOTICE = (
        "（LM Studio 引擎不可用：模型未加载或引擎已崩溃。"
        "请在 LM Studio 加载/重新加载模型后再发送。"
        "本轮对话不会记入历史与记忆；若本轮已写入备忘录或认知条目，那些写入不会撤销）"
    )

    def _model_not_ready_notice(self) -> str | None:
        """对话前置检查：目标模型未就绪时返回提示文案（None = 可以正常对话）

        只读 /api/v0/models，不发生成请求，每轮开销 ~ms。判定不了（端点不可用 /
        列表里没有目标模型）一律放行：宁可交给后续请求自行暴露，也不误拦对话。

        【L1】未识别的 state 取值同样放行（同 probe_model_state 的契约）：
        只有明确表示“不在内存里”的取值才拦，不能凭一个没见过的字符串
        把每一轮对话都挡掉。
        """
        state = self.llm.probe_model_state()
        if state is None or state == "loaded":
            return None
        if state == "loading":
            return f"（模型 {self.llm.model} 正在加载中，请稍候再发送；加载完成后即可正常对话）"
        if is_definitely_not_loaded(state):
            return (f"（当前模型 {self.llm.model} 未加载（state={state}）："
                    f"请先在 LM Studio 加载模型后再发送；若已切换模型，请重启 EGO）")
        # 未识别的 state：按“判定不了”放行，只提示一次，交给真实请求暴露失败
        self.llm.warn_unknown_state(state)
        return None

    def process_input(self, user_input: str, images: list = None) -> str:
        """
        处理用户输入，返回输出给用户的内容。

        Args:
            user_input: 用户文本输入
            images: 可选，图像 data URL 列表（如 "data:image/png;base64,..."），
                    将原样透传给多模态基座模型

        流程：
        1. 安全检查
        2. 【新增】重复内容检测
        3. 格式化用户输入
        4. 【新增】检查是否需要触发 Think
        5. 自我对话循环（EGO 循环）
        6. 提取最终输出
        7. 【新增】更新对话计数器
        """
        # 【整理中】换链重建期间旧链正在作废，此时排队进来的问答只会在重建结束后才被处理；
        # 整理是分钟级操作，所以提交时若已在整理中，直接给提示而不让人干等（
        # 注意：队列化后这一个判断只覆盖“提交瞬间已在整理”——之后才开始整理的，
        # 本轮会在队列里等到重建完成再正常执行）
        if self._rebuilding:
            notice = "（正在整理上下文：状态快照与换链重建进行中，请稍候再发送）"
            _auto_log(f"[警告] 上下文整理进行中，本轮直接返回提示: {notice}", level=logging.WARNING)
            self._emit_chat_output(notice)
            return notice

        # 【新增】记录用户输入时刻（阶段 B 的空闲门槛用它，不用 touch_activity：
        # 那记的是 LLM 活动，含 Think / 自省 / 备忘录等后台任务）
        self._last_user_input_ts = time.time()

        # 【执行通道】用户消息为 P0：排队无超时（用户应当总能得到一句回应），
        # 锁由 worker 持有与释放 —— 本方法不再自己 acquire/release
        try:
            started, result = self.exec_q.run(
                "chat", PRIORITY_P0,
                lambda: self._process_input_inner(user_input, images=images),
                queue_timeout=None)
            return result if started else "（系统繁忙，本条未执行，请重发）"
        finally:
            # 【活动时间】不在本轮刷：已由 llm.chat 出口 hook 统一记录（只看成功的调用），
            # 失败/早退的轮次本来就没把服务端炒热，不该推迟一次该发生的保活
            # 【上下文监控】异常路径兜底汇总（正常路径已在 ego_loop.run 出口 flush，幂等）
            # 注意：异常/中断路径下 worker 可能仍在跑，flush_usage 无锁，可能把下一任务
            # 刚累加的量提前汇总一行（仅影响 debug 日志统计，不影响功能）
            self.llm.flush_usage()

    def _process_input_inner(self, user_input: str, images: list = None) -> str:
        """process_input 的实际逻辑（在持有锁的情况下执行）"""
        start_time = time.time()

        # 【引擎可用性】模型未加载 / 仍在加载时直接给提示：此时这一轮注定拿不到回复
        # （只会得到 “Model is unloaded.”），必须在写历史/记忆之前拦住
        not_ready = self._model_not_ready_notice()
        if not_ready:
            _auto_log(f"[警告] 模型未就绪，本轮直接返回提示（未写历史/记忆、不占轮次）: {not_ready}",
                      level=logging.WARNING)
            self._emit_chat_output(not_ready)
            return not_ready

        # 【修复】重置 ID 恢复标志，确保每次新对话都能触发恢复（如果需要）
        self.loop.reset_recovery_flag()

        # 安全检查
        rejection = self._check_safety(user_input)
        if rejection:
            self._add_to_history("user", user_input)
            self._add_to_history("assistant", rejection)
            self._emit_chat_output(rejection)
            return rejection

        # 【新增】重复内容检测：检查最近 3 轮响应
        repetition_error = self.loop.check_recent_repetition()
        if repetition_error:
            self._emit_chat_output(repetition_error)
            return repetition_error

        # 【延迟落盘】用户输入先不写历史/记忆：引擎级故障（模型未加载 / 引擎崩溃）时
        # 本轮不成立，要保证“不写历史、不写记忆、不占轮次”（见下方轮后分流）。
        # 循环内只用 user_input 字符串本身，不依赖历史里已有这一条；重建时
        # exclude_last（过滤后末尾是 user 才剔除）自然不命中，注入内容不变。
        # 【新增】图像只在历史中以文本占位符记录（history 始终保持纯文本，
        # 图像本体经 session 链由 LM Studio 服务端维护）
        user_history_entry = (
            f"{user_input}\n[📷 用户附带了 {len(images)} 张图片]" if images else user_input
        )

        # ── EGO 自我对话循环 ────────────────────────────────
        # 【新增】记录本轮开始前的会话链锚点：本轮若被判为“未写 SAY”需要回滚，
        # 防止 LM Studio 服务端会话链残留的思考流在下一轮被模型当作示例模仿
        session_id_before = self.llm.get_session_id()

        # 【异常即作废】延迟落盘的前提是「本轮失败能整体撤销」，所以循环内任何未捕获
        # 异常都必须在这里收口：回滚链头、丢弃事件缓冲、不落盘后重抛。否则服务端链
        # 可能已推进本轮 user 消息，而本地历史里没有这条 → 历史与链分叉且无法重发
        try:
            state = self.loop.run(user_input, images, start_time)
        except Exception as e:
            _auto_log(f"[错误] ✗ 自对话循环异常，本轮作废（不写历史/记忆、不占轮次）: "
                      f"{type(e).__name__}: {e}", level=logging.ERROR)
            self._rollback_chain_if_needed(session_id_before)
            self.events.cleanup()
            raise

        # 【引擎级故障分流】模型未加载 / 引擎崩溃（Channel Error）与“模型没答好”不是一回事：
        # 这是配置层故障，本轮不成立 —— 不上屏固定文案、不写历史、不写记忆、不占轮次，
        # 只给一句明确提示后直接返回（链头回滚到本轮之前）
        if is_engine_unavailable(state.output_content):
            _auto_log(f"[警告] ✗ LM Studio 引擎不可用，本轮作废（不写历史/记忆、不占轮次）: "
                      f"{str(state.output_content)[:120]}", level=logging.WARNING)
            self._rollback_chain_if_needed(session_id_before)
            self.events.cleanup()
            self._emit_chat_output(self.ENGINE_DOWN_NOTICE)
            return self.ENGINE_DOWN_NOTICE

        # 本轮已成立：用户输入落盘（历史 + 客观记忆）
        self._add_to_history("user", user_history_entry)

        # 【优化】定期自省触发：满足任一条件即触发
        # 条件1：每 REFLECTION_INTERVAL 次用户对话自动触发一次
        # 条件2：L2 认知条目数量超过 REFLECTION_L2_THRESHOLD 阈值
        self._maybe_trigger_reflection()

        # 【新增】纯思考流拦截：整轮循环完全没写出任何 SAY 指令时（state.has_output 保持
        # False，该标志仅在首个有效 SAY 载荷被捕获时才置 True），丢弃思考流本身，
        # 改为以固定文案落盘/上屏，避免畸形思考流以“历史示例”的形式污染后续轮次
        # （THINK@ 英文长推理 → 漏写 SAY 的根源）。
        if not state.has_output:
            _auto_log(
                "[警告] ✗ 本轮未产生任何 SAY 指令（仅思考流）：丢弃思考流，改用固定文案",
                level=logging.WARNING,
            )
            _auto_log(
                f"[警告]   已执行轮数: {state.round_num + 1}，"
                f"思考流长度: {len(state.output_content or '')}",
                level=logging.WARNING,
            )
            self._rollback_chain_if_needed(session_id_before)
            self.events.cleanup()

            # 固定文案照常上屏 / 写历史 / 写记忆（思考流本身绝不进入任何持久化通道）
            no_output_notice = "（EGO 无输出……）"
            self._emit_chat_output(no_output_notice)
            self._post_response(no_output_notice)
            return no_output_notice

        # 【重构】循环结束后的输出定稿（剥离标签字面量；载荷全为标签标记时返回 None）
        output_content = self.loop.finalize_output(state.output_content)
        if output_content is None:
            # 与上面的纯思考流沉默路径一致：上屏 + 写历史 + 计数/Think 调度
            no_output_notice = "（EGO 无输出……）"
            self._emit_chat_output(no_output_notice)
            self._post_response(no_output_notice)
            return no_output_notice

        # 【新增】就绪即显示：在触发自对话（Think）等后续阶段之前，先把定稿回复推送到界面，
        # 避免回复显示被自对话阶段阻塞（多轮 SAY 仍在本循环内拼接完成后一次性返回）
        self._emit_chat_output(output_content)

        # 【重构】响应后收尾：临时消息清理、写入历史、计数与 Think 调度、保存
        self._post_response(output_content)

        end_time = time.time()
        
        # 【新增】打印本轮对话的指令统计
        _auto_log(f"[统计] 总轮数: {state.round_num + 1}, CONTINUE次数: {state.continue_count}, MEMO_RD次数: {state.recall_count}")
        _auto_log(f"[统计] ✓ 成功生成输出，长度: {len(output_content)}")
        
        _auto_log(f"[性能] 本次请求耗时: {end_time - start_time:.2f}秒")

        return output_content


    def _emit_chat_output(self, text: str) -> None:
        """
        【新增】用户回复定稿即回调（就绪即显示）：在自对话（Think）等后续阶段之前
        推送到界面，避免回复被后续阶段阻塞；回调由 GUI/CLI 挂接，未挂接时静默。
        """
        cb = getattr(self, "on_chat_output", None)
        if cb and text:
            try:
                cb(text)
            except Exception as e:
                _auto_log(f"[警告] 回复推送回调失败: {e}", level=logging.WARNING)

    def _post_response(self, output_content: str) -> None:
        """
        【重构】成功响应后的收尾：写入历史 → 更新轮次计数
        → 检查 Think 触发 → 持久化历史
        （循环内事件已由 EgoLoopRunner.run 结束时 events.cleanup() 统一清理）
        """
        self._add_to_history("assistant", output_content)
        
        # 【新增】更新对话计数器（每次成功响应用户后递增）
        self.conversation_counter += 1
        _auto_log(f"[统计] 累计对话轮数: {self.conversation_counter}")
        
        # 【新增】检查是否需要触发 Think（定时自对话）- 在计数器更新后检查
        if self.conversation_counter > 0 and self.conversation_counter % self.THINK_INTERVAL == 0:
            _auto_log(f"\n[调度] 已达到 {self.THINK_INTERVAL} 轮对话，触发 Think 周期")
            # 【执行通道】投递为 P2 后台任务：Think 复用完整 EGO 循环（EGO_MAX_ROUNDS ×
            # 提示词数，最长数千秒），入队即返回，不阻塞当轮回复；队列串行保证它在
            # 本次对话任务结束（锁已释放）后才开始
            self.exec_q.post("think_after_chat", PRIORITY_P2, self._execute_think_cycle,
                            dedup_key="think_after_chat")


    # ── 信息方法 ────────────────────────────────────────────────

    def get_status(self) -> str:
        """返回智能体当前状态概览"""
        layer2 = self.pm.get_layer2_text()
        history_count = len(self.hist)

        return (
            "═══ EGO 状态 ═══\n"
            f"模型: {self.llm.model}\n"
            f"API: {self.llm.api_base}\n"
            f"对话历史: {history_count} 条\n"
            f"\n{self.format_context_detail()}\n"
            f"\n── 第二层自我核心 ──\n{layer2}"
        )

    # ── 上下文占用（显示层统一入口，只读内存字段、不发请求）──────────

    def get_context_info(self) -> dict:
        """上下文占用快照（GUI 状态栏 / CLI / 命令共用；只读内存字段，不发请求）"""
        try:
            return self.llm.get_context_info()
        except Exception:
            return {}

    def format_context_line(self) -> str:
        """单行上下文占用摘要（CLI 每轮回复后打印）

        未采集到数据（首次调用前）或监控关闭时返回空串，调用方据此跳过打印。
        """
        info = self.get_context_info()
        if not info or not info.get("enabled", True) or not info.get("input_tokens"):
            return ""
        used = info["input_tokens"]
        limit = info.get("limit")
        ratio = info.get("ratio")
        if limit and ratio is not None:
            line = f"[上下文] {ratio * 100:.1f}% 已用 {used}/{limit}，余 {limit - used}"
        else:
            line = f"[上下文] 已用 {used} tokens（上限未知）"
        if info.get("delta_chain") is not None:
            line += f" | 链内 {info['delta_chain']:+d}"
        if info.get("delta_prev") is not None:
            line += f" | 环比 {info['delta_prev']:+d}"
        return line

    def format_context_detail(self) -> str:
        """多行上下文占用详情（/status 与 /context 共用）"""
        info = self.get_context_info()
        if not info:
            return "── 上下文占用 ──\n尚未采集（等待首次 LLM 调用）"
        if not info.get("enabled", True):
            return "── 上下文占用 ──\n监控已关闭（EGO_CONTEXT_MONITOR_ENABLED=false）"

        used = info.get("input_tokens") or 0
        peak = info.get("peak_input") or 0
        limit = info.get("limit")
        ratio = info.get("ratio")
        if limit and ratio is not None:
            head = f"当前 {used} tokens ({ratio * 100:.1f}% / {limit})"
            sub = f"峰值 {peak} | 剩余 {limit - peak}"
        else:
            head = f"当前 {used} tokens（上限未知）"
            sub = f"峰值 {peak}"
        sub += f" | 缓存命中 {info.get('cached') or 0}"
        sub += f" | 最近阶段 {info.get('stage') or '-'} | 调用 {info.get('calls') or 0} 次"

        delta = []
        if info.get("delta_chain") is not None:
            delta.append(f"链内累计 {info['delta_chain']:+d}")
        if info.get("delta_prev") is not None:
            delta.append(f"环比 {info['delta_prev']:+d}")
        if info.get("new_chain"):
            delta.append("本轮发生过换链（基线已重置）")

        lines = ["── 上下文占用 ──", head, sub]
        if delta:
            lines.append(" | ".join(delta))
        return "\n".join(lines)
    
    
    def _add_to_history_with_stage(self, role: str, content: str, stage: str = None):
        """添加历史对话并标记阶段（落盘/截断由 HistoryStore 负责）"""
        self.hist.add(role, content, stage)

        # 同步到 ChromaDB 客观记忆（保留 mem 存在性检查：初始化失败路径下 mem 可能尚未创建）
        if hasattr(self, 'mem'):
            self.mem.log_conversation(role, content, stage)

        # 【新增】如果是主对话流程中的 assistant 回复，定期更新冷启动缓存中的 previous_response_id
        if stage is None and role == "assistant" and self.llm.get_session_id():
            self.session_id_save_counter += 1
            
            # 达到保存间隔时，更新缓存
            if self.session_id_save_counter >= self.session_id_save_interval:
                self.session.update_session_id_in_cache()
                self.session_id_save_counter = 0  # 重置计数器
                _auto_log(f"[信息] ✓ 已定期保存 Session ID（第 {self.session_id_save_interval} 轮对话）")
    
