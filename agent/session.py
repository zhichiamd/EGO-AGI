# -*- coding: utf-8 -*-
"""
会话建立与维护（SessionBootstrap）

从 core.py 抽出的会话生命周期：sys.json 配置加载 → 冷启动/预热 → Session 初始化 →
冷启动缓存读写 → previous_response_id 口令校验 → 失效恢复 → 服务端保活探测。

设计约束：
- 不持有 EGOAgent：llm / pm / hist / executor / debug_log / sys_prompts 全部构造注入，
  因此可脱离主控类单独构造与测试。
- logger 沿用 "EGOAgent"：EGO_GUI 初始化期按该名字挂日志透传，启动日志必须继续可见。
- 历史读取统一走 HistoryStore（hist.chat_entries），不再回落到 EGOAgent.get_chat_history。
- StartupError 随本模块迁出：GUI/CLI 不按名引用它，只按 RuntimeError 捕获，
  因此「初始化失败 / 重试初始化」的语义不变。
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from agent.llm import is_llm_error, is_engine_unavailable, ModelNotLoadedError
from agent.history import CHAT_HISTORY_STAGES
from agent.instructions import merge_tool_calls, tool_output_item
# 冷启动缓存层：文件读写 / 有效性校验 / MD5 指纹 / previous_response_id 回写
from agent.coldstart_cache import ColdstartCache
# 冷启动/预热执行层 与 Session 重建层（本类只做编排与对外透传，不实现细节）
from agent.coldstart_runner import ColdstartRunner
from agent.session_rebuilder import SessionRebuilder
from config import (
    BASE_DIR,
    TEMPERATURE_INIT,  # Session 初始化（首轮 system prompt）
    SESSION_INIT_HISTORY_COUNT,  # 启动注入的最近对话条数
    RESPONSES_API_MAX_INITIAL_ROUNDS,  # KV cache 预热最大轮数
    SERVER_WARMUP_TIMEOUT,  # 保活探测请求超时（秒）
)


# 获取 logger 实例（与 core.py 同名，日志归属不变）
logger = logging.getLogger("EGOAgent")


def _auto_log(message: str, level: int = logging.INFO):
    """记录日志（级别由调用方显式指定，默认 INFO）"""
    logger.log(level, message)


class StartupError(RuntimeError):
    """会话上下文重建后口令校验仍未通过 → 启动失败。

    由 GUI/CLI 顶层捕获：GUI 显示「初始化失败 / 重试初始化」，CLI 打印错误并提示。
    继承 RuntimeError 以复用 CLI 既有的「请确认 LM Studio 已启动」提示分支。
    """
    pass


def load_sys_prompts() -> dict:
    """
    加载冷启动/预热/Think 提示词配置（sys.json）

    Returns:
        包含 coldstart、Preheat、Think 三个部分的字典
    """

    _auto_log("[系统] ═══ 启动：读取配置文件 ═══")

    sys_file = Path(BASE_DIR) / "data" / "sys.json"

    if not sys_file.exists():
        _auto_log("[警告] sys.json 不存在，使用默认配置", level=logging.WARNING)
        return {
            "coldstart": {},
            "Preheat": {},
            "Think": {}
        }

    try:
        with open(sys_file, "r", encoding="utf-8") as f:
            sys_prompts = json.load(f)

        # 验证结构
        required_keys = ["coldstart", "Preheat", "Think"]
        for key in required_keys:
            if key not in sys_prompts:
                _auto_log(f"[警告] sys.json 缺少 '{key}' 字段，使用空字典", level=logging.WARNING)
                sys_prompts[key] = {}

        _auto_log("[配置] ✓ 成功加载 sys.json")
        _auto_log(f"[配置]   - Coldstart: {len(sys_prompts.get('coldstart', {}))} 条")
        _auto_log(f"[配置]   - Preheat: {len(sys_prompts.get('Preheat', {}))} 条")
        _auto_log(f"[配置]   - Think: {len(sys_prompts.get('Think', {}))} 条")

        return sys_prompts

    except Exception as e:
        _auto_log(f"[警告] 加载 sys.json 失败: {e}，使用默认配置", level=logging.WARNING)
        return {
            "coldstart": {},
            "Preheat": {},
            "Think": {}
        }


class SessionBootstrap:
    """会话建立与维护：冷启动/预热、冷启动缓存、Session 重建、口令校验、服务端保活。"""

    def __init__(self, llm, pm, hist, executor, debug_log, sys_prompts, cache_path=None):
        """
        Args:
            llm: LMStudioClient（会话唯一出口：chat / session_id / warmup_session）
            pm: PromptManager（system prompt 与 L2 认知）
            hist: HistoryStore（重建时注入最近 N 条 chat 历史）
            executor: InstructionExecutor（冷启动/预热阶段的指令执行）
            debug_log: LLMDebugLogger（原始响应落盘）
            sys_prompts: sys.json 配置（与 EGOAgent.sys_prompts 为同一只读对象）
            cache_path: 冷启动缓存文件路径（默认 data/coldstart_cache.json，便于测试注入）
        """
        self.llm = llm
        self.pm = pm
        self.hist = hist
        self.executor = executor
        self.debug_log = debug_log
        self.sys_prompts = sys_prompts

        # 冷启动缓存层：文件读写 / 有效性校验 / MD5 指纹 / previous_response_id 回写，
        # 以及冷启动/预热消息缓冲区（待落盘数据，只有 save() 消费）
        self.cache = ColdstartCache(llm=self.llm, pm=self.pm, cache_path=cache_path)

        # 冷启动/预热执行层 与 Session 重建层：只注入共享基础设施，不持有本类
        self.coldstart = ColdstartRunner(
            llm=self.llm,
            pm=self.pm,
            executor=self.executor,
            debug_log=self.debug_log,
            sys_prompts=self.sys_prompts,
            cache=self.cache,
        )
        self.rebuilder = SessionRebuilder(
            llm=self.llm,
            pm=self.pm,
            hist=self.hist,
            cache=self.cache,
        )

        # 上次「成功」LLM 调用的时间（保活滑动窗口基准），由 core 注入的 hook 在
        # chat() 出口统一刷新——保活探测也走这条路径，返回空正文同样会刷新
        # （"" 不属错误契约）；0 = 进程内从未成功调用过
        self._last_llm_activity = 0.0

    # ── 启动入口 ──────────────────────────────────────────────

    def ensure_model_ready(self):
        """启动期模型就绪确认：/api/v0/models 的 state 必须为 loaded

        在建立会话链之前调用。模型未加载（含被 TTL 卸载 / 引擎崩溃后）时，链上任何
        请求只会得到 “Model is unloaded.”，白烧一轮冷启动/预热且难定位；
        loading 则轮询等待，not-loaded 立即失败。

        Raises:
            StartupError: 目标模型确认未加载 / 加载超时（GUI 显示「重试初始化」，
                CLI 提示先加载模型）
        """
        try:
            self.llm.ensure_model_loaded()
        except ModelNotLoadedError as e:
            _auto_log(f"[错误] ✗ {e}", level=logging.ERROR)
            raise StartupError(str(e)) from None

    def initialize_with_cache(self):
        """
        初始化 session，支持缓存检查和续传
    
        【核心】根据缓存状态决定执行策略
        """
        # 【启动闸门】先确认模型已加载：后面的每一步（口令 canary / 冷启动 / 预热）
        # 都要发真实请求，模型没加载时只会全链失败
        self.ensure_model_ready()

        # 【优化】智能判断是否需要冷启动/预热
        # 核心逻辑：只有当缓存完整有效且 L2 有内容时，才使用缓存重建 Session
        # 否则，重新执行冷启动和预热
        cache = self.cache.load()

        # 【新增】如果缓存不存在但 L2 有内容，创建初始缓存并使用历史对话初始化
        if not cache and self.pm.get_valid_entries():
            _auto_log("[信息] ℹ 缓存不存在但 L2 已有内容，将使用历史对话初始化 Session")
        
            # 直接使用历史对话初始化 Session（不经过冷启动/预热）
            self.initialize_session()

            # 【修复·骨架落盘时机】原顺序是先 create_initial()（写入 status=complete
            # 但无链头的空骨架）再建链：建链失败（模型未加载 / 引擎崩溃 / 口令校验
            # 不通过）会把这个空骨架留在磁盘上，下次启动 load() 拿到 status=complete
            # 却无 previous_response_id，于是走「无链头 → 重建 Session」分支，
            # Session-Init 里那条「请检索备忘录」的初始化指令再也不发。
            # 现在改为建链成功后才一次性落骨架 + 链头；失败则磁盘无变化，
            # 下次仍按「缓存不存在但 L2 有内容」走同一条完整初始化路径。
            if self.llm.get_session_id():
                self.cache.create_initial()
                self.cache.update_session_id()

            return    
    
        if cache and self.cache.is_valid(cache):
            status = cache.get("status", "complete")
        
            if status == "complete":
                # 完整缓存
                _auto_log("[信息] ✓ 检测到完整的冷启动缓存")

                # 【诊断】磁盘 L2 与建链时的快照不一致：不在这里重建（理由见
                # ColdstartCache.l2_drift）：模型在链上已经见过相关变更，只是新条目
                # 不在 system 段落里；只输出一条 WARNING 让这种「快照落后」可观测
                if self.cache.l2_drift(cache):
                    _auto_log("[警告] ⚠ 磁盘 L2 与建链时的快照不一致（自我定义重写/认知条目增删），"
                              "本次仍复用旧链、不重建：变更已在后续轮次里被模型见过，"
                              "仅新条目不在 system 段落中；需要精确对齐时可执行 /clear（会整体重建）",
                              level=logging.WARNING)
            
                # 获取保存的 previous_response_id
                previous_id = cache.get("previous_response_id")
            
                # 【关键】如果有 previous_response_id，直接复用（不重建）
                # 服务器已有完整上下文，无需重新发送消息
                if previous_id:
                    if self.rebuilder.validate_previous_response_id(previous_id):
                        # 【统一调用】校验探针走 chat() 并在通过时接管新链头；
                        # 此处不得再把链头回退到 previous_id——回退会让主会话与服务端最新
                        # 链尾分叉，探针已推进的那段 KV 前缀随即作废（下次请求需回滚重算），
                        # 也违背“启动拿到 response_id 后主会话都走这条链”的约定
                        _live = self.llm.get_session_id()
                        _auto_log(f"[信息]   - 复用 previous_response_id: {(_live or previous_id)[:20]}...")
                        # 链头已是探针产生的新 ID → 立即回写缓存，下次启动直接走这条
                        self.cache.update_session_id()
                        _auto_log("[信息] ✓ 跳过重建，直接复用服务器上下文")
                        return
                    else:
                        _auto_log("[警告] ⚠ previous_response_id 已失效（LMStudio 可能已重启）", level=logging.WARNING)
                        _auto_log("[信息] 重建策略: System Prompt + 最近 N 条对话（跳过冷启动/预热，认知已在 L2 中）")
                        self.llm.set_session_id(None)
                    
                        rebuild_msgs = self.rebuilder.build_rebuild_messages(cache, include_recent_history=True, include_coldstart=False) #是否包含冷启动信息
                        if self.rebuilder.rebuild_session(rebuild_msgs, cache=cache):
                            _auto_log("[信息] ✓ Session 重建完成")
                        else:
                            # 【启动失败】重建后口令校验仍未通过 → 不再静默降级，交由用户重试/重启
                            raise StartupError(
                                "会话上下文重建后口令校验未通过：LM Studio 未保留系统提示词/历史。"
                                "请重启 LM Studio 或重载模型后点击「重试初始化」；若反复失败请检查口令配置。"
                            )
                        return
            
                # 没有 previous_response_id，需要从头重建
                _auto_log("[信息]   - 无 previous_response_id，需要重建 Session")
                rebuild_msgs = self.rebuilder.build_rebuild_messages(cache, include_recent_history=True)
                if self.rebuilder.rebuild_session(rebuild_msgs, cache=cache):
                    _auto_log("[信息] ✓ Session 重建完成，跳过冷启动和预热")
                else:
                    # 【启动失败】重建后口令校验仍未通过 → 交由用户重试/重启
                    raise StartupError(
                        "会话上下文重建后口令校验未通过：LM Studio 未保留系统提示词/历史。"
                        "请重启 LM Studio 或重载模型后点击「重试初始化」；若反复失败请检查口令配置。"
                    )
                return
            
            elif status == "incomplete":
                # 不完整缓存，需要续传
                failed_step = cache.get("failed_step")
                previous_id = cache.get("previous_response_id")
                _auto_log(f"[信息] ⚠ 检测到不完整的缓存 (失败于 Step {failed_step})", level=logging.WARNING)

                # 【修复】“复用旧链”与“重放已完成步骤”必须二选一：
                # 原实现既把 previous_id 交给 rebuild_session（=链上已有 system+1..k），
                # 又重放整套 system+1..k（=再发一遍）。只要 LM Studio 没重启（只重启了 EGO），
                # 链上就变成 [system,1..k,system,1..k]：上下文直接翻倍，重启第一步就可能撞上限，
                # 且缓存的步号账与链内容错位。
                # 现在先探针校验：链仍有效就原地续跑（0 重放，KV 前缀直接命中）；
                # 链已失效才回退重放，且不再传 restore_previous_id（避免叠加）。
                # failed_step < 2 时链上可能只有半截 system、没有可复用的完成步骤，一律走重放。
                reuse_chain = (
                    isinstance(failed_step, int) and failed_step >= 2
                    and bool(previous_id)
                    and self.rebuilder.validate_previous_response_id(previous_id)
                )
                if reuse_chain:
                    _auto_log(f"[信息]   旧链仍有效，直接在原链上从 Step {failed_step} 续跑（跳过重放）")
                else:
                    if previous_id:
                        _auto_log("[警告] 旧链已失效（LM Studio 可能已重启），将重放已完成的步骤",
                                  level=logging.WARNING)
                    _auto_log(f"[信息]   将重建已完成部分，然后从 Step {failed_step} 续传")
                    # 旧链不可用：清空链头后重放 system + 已完成步骤（仅此一次）
                    self.llm.set_session_id(None)
                    rebuild_msgs = self.rebuilder.build_rebuild_messages(cache, include_coldstart=True)
                    if not self.rebuilder.rebuild_session(rebuild_msgs, cache=cache):
                        # 【启动失败】不完整缓存续传的重建也走同一闸门 → 交由用户重试/重启
                        raise StartupError(
                            "会话上下文重建后口令校验未通过（不完整缓存续传）：LM Studio 未保留系统提示词/历史。"
                            "请重启 LM Studio 或重载模型后点击「重试初始化」；若反复失败请检查口令配置。"
                        )
            
                # 重建成功后立即补跑剩余步骤并收口缓存。
                # 不再经由实例标志交给 execute_coldstart_and_preheat：core 的两个启动入口互斥
                # （L2 非空只调 initialize_with_cache、L2 为空只调 execute_coldstart_and_preheat），
                # 标志永远读不到非默认值，续传因此长期不可达。
                self.resume_coldstart_and_preheat(failed_step)
                return
            else:
                # 状态未知，重新执行
                _auto_log("[警告] 缓存状态未知，将按现有认知库重新初始化", level=logging.WARNING)

        # ── 无缓存或缓存已失效 ───────────────────────────────
        # 【修复】缓存"存在但失效"（sys.json 变更 / 文件被截断）时，三个 if/elif 全不命中，
        # 原代码只打一句"将执行完整冷启动"就调 initialize_session——但 L2 非空时 core 只走
        # 本方法，冷启动根本不会被触发（二者互斥），日志与行为不符；更要命的是旧哈希一直
        # 留在缓存文件里，每次启动都判失效、都多花一次初始请求，快路径永久报废。
        # 这里按"缓存不存在但 L2 有内容"同一口径处理：用当前 sys.json/L2 重建缓存 →
        # 初始化 Session → 立即回写链头，使下次启动回到正常快路径。
        if self.pm.get_valid_entries():
            if cache:
                _auto_log("[警告] 缓存已失效（sys.json 变更等），将按现有认知库重建缓存",
                          level=logging.WARNING)
            else:
                _auto_log("[信息] 未检测到有效缓存，将按现有认知库初始化 Session")
            # 【修复·骨架落盘时机】同上方「缓存不存在」分支：骨架缓存必须在建链
            # 成功后才写，否则失败会留下 status=complete 却无链头的空缓存
            self.initialize_session()
            if self.llm.get_session_id():
                self.cache.create_initial()
                self.cache.update_session_id()
            return

        # L2 为空时 core 不会走到这里（改走 execute_coldstart_and_preheat），仅保留兜底
        _auto_log("[警告] L2 认知库为空，冷启动/预热应由启动入口执行；此处仅初始化 Session",
                  level=logging.WARNING)
        self.initialize_session()

    def initialize_session(self, stage_name: str = "Session-Init"):
        """
        初始化 session
    
        【关键】系统启动后，首次与模型对话并发送 system prompt 获取 session。
        之后所有对话都使用这个 session 进行增量对话。
    
        【新增】如果存在历史对话，会在初始化时一并发送，确保模型记住之前的对话

        Args:
            stage_name: 日志/采集用的阶段名。启动为 "Session-Init"；运行期整理上下文
                为 "Context-Rebuild"——两者消息结构完全相同，只靠它区分开销归因
        """

        _auto_log(f"═══ 建立 LM Studio 会话（{stage_name}）═══")

        try:
            # 【新增】构建初始消息列表
            messages = [
                {"role": "system", "content": self.pm.build_system_prompt()}
            ]
        
            # 【新增】如果有历史对话，添加最近的 N 条到初始消息中（N 由配置控制）
            if len(self.hist):
                # 从配置读取历史对话注入数量
                history_count = SESSION_INIT_HISTORY_COUNT
            
                # 【修复】仅"与用户的对话"（chat 阶段），且先过滤后切片（N = 最近 N 条用户对话）
                recent_history = self.hist.chat_entries(limit=history_count)
            
                _auto_log(f"[信息] 检测到 {len(recent_history)} 条历史对话，将注入到 Session 中（配置上限: {history_count}）")
   
                for msg in recent_history:
                    # 跳过临时消息和系统消息
                    if msg.get("temporary", False):
                        continue
                    # 【新增】仅注入与用户的对话（chat）阶段，跳过自对话/备忘录执行/反思等内部阶段输出
                    if msg.get("stage") not in CHAT_HISTORY_STAGES:
                        continue
                
                    role = msg.get("role", "user")
                    content = msg.get("content", "")
                
                    # 只添加 user 和 assistant 的消息
                    if role in ["user", "assistant"]:
                        messages.append({"role": role, "content": content})
            
                _auto_log(f"[信息] ✓ 已注入 {len([m for m in messages if m['role'] in ['user', 'assistant']])} 条历史消息")
        
            # 添加系统初始化消息
            # 【格式】用【系统: …】自述角色包裹：命中 llm 的前缀白名单，序列化时不再叠加
            # "[用户]" 前缀，与 L1“被【系统: 内容】包裹的内容视为系统信息提示”的约定一致。
            # 【调整】状态快照已写入 system prompt，这里不再指向 notes——但“检索备忘录”
            # 仍保留：notes 里除快照外还有待办、未完成事项、跨 Session 识别协议等非快照内容。
            messages.append({"role": "user", "content": "【系统: 工作上下文重建完成；可以检索备忘录（LIST所有条目，读取感兴趣条目）接续重建前状态细节。】"})
        
            # 【封装】统一通过 chat() 调用
            response = self.llm.chat(
                messages, TEMPERATURE_INIT, stage=stage_name
            )

            # 【工具】初始化提示要求“检索备忘录接续状态”：工具化后这条路径走 function_call，
            # 本轮正文可以是空的。必须执行并把 function_call_output 回传给模型，
            # 否则模型拿不到自己检索到的条目（后续会自行编造），接续状态落空。
            response = self._settle_init_tool_calls(response, stage_name=stage_name)
        
            # 【增强】校验调用结果，尽早暴露初始化失败
            # 【引擎级故障】模型未加载 / 引擎崩溃（Channel Error）不是“首轮运气不好”：
            # 此时继续启动只会让每条请求都得到同一报错，并以“（EGO 无输出……）”
            # 上屏、入历史、占轮次。直接抛 StartupError，由 GUI「重试初始化」重新来过
            if is_engine_unavailable(response):
                raise StartupError(
                    f"LM Studio 引擎不可用（{str(response)[:120]}）："
                    f"请在 LM Studio 重新加载模型后点「重试初始化」")
            if not response or is_llm_error(response):
                _auto_log(f"[警告] ⚠ Session 初始化返回异常（不影响后续流程，首次用户对话时会重新建立）: {(response or '空响应')[:80]}", level=logging.WARNING)
                return
        
            _sid = self.llm.get_session_id()
            prev_id = _sid[:20] if _sid else 'None'
            _auto_log(f"[信息] ✓ Session 初始化完成（previous_response_id: {prev_id}...）")
        
        except StartupError:
            # 启动闸门：不得被下面的宽泛 except 吞成一条 WARNING
            raise
        except Exception as e:
            _auto_log(f"[错误] ✗ Session 初始化失败: {e}", level=logging.ERROR)

    def _settle_init_tool_calls(self, response: str, *, stage_name: str = "Session-Init",
                                max_rounds: int = 3) -> str:
        """执行初始化期间产生的原生工具调用，并把回执回传给模型

        初始化提示要求模型“检索备忘录接续重建前状态”。工具化后这条路径走
        function_call：正文可以是空的，动作只在 llm.last_tool_calls 里。
        只执行不回传等于让模型看不见检索结果（它会自行编造），因此每轮都要带
        function_call_output 再要一次输出，直到模型不再调用工具或用尽轮次。

        【阶段】执行上下文取 "chat"：检索类指令声明了 allowed_stages=(chat/think/note)，
        取 coldstart/preheat 之类的阶段会被门控静默跳过，初始化就检不到备忘录。

        Returns:
            最后一轮（或原响应，若模型未调用工具）的文本
        """
        round_no = 0
        while self.llm.last_tool_calls and round_no < max_rounds:
            round_no += 1
            tool_calls = list(self.llm.last_tool_calls or [])
            _auto_log(f"[信息] Session 初始化：原生工具调用 {len(tool_calls)} 个"
                      f"（{', '.join(c.get('name', '?') for c in tool_calls)}），执行并回传")

            self.executor.set_context({"stage": "chat", "round_number": 0})
            outputs = []
            for instr in merge_tool_calls([], tool_calls):
                result = self.executor.execute(instr)
                item = tool_output_item(instr, result)
                if item:
                    outputs.append(item)
                if result.success and not result.skipped:
                    _auto_log(f"[信息]   ✓ {instr.kind} 执行完成（回执 {len(result.message or '')} 字）")
                elif not result.skipped:
                    _auto_log(f"[警告]   ✗ {instr.kind} 执行失败: {result.message[:80]}",
                              level=logging.WARNING)

            if not outputs:
                break

            # 空 messages + tool_outputs：input 只含回执项，链内继续（不动系统提示词前缀）
            response = self.llm.chat([], TEMPERATURE_INIT,
                                     stage=f"{stage_name}-回执{round_no}",
                                     tool_outputs=outputs)
            if is_llm_error(response):
                _auto_log(f"[警告] Session 初始化回执轮失败: {response[:80]}",
                          level=logging.WARNING)
                break

        if self.llm.last_tool_calls:
            _auto_log(f"[警告] Session 初始化仍有 {len(self.llm.last_tool_calls)} 个工具调用"
                      f"未收口（已用尽 {max_rounds} 轮），继续初始化不影响启动",
                      level=logging.WARNING)
        return response

    def execute_coldstart_and_preheat(self):
        """
        执行冷启动和预热流程
    
        调用方（core）仅在 L2 认知库为空时进入本入口；使用缓存的场景走
        initialize_with_cache，两者互斥，因此这里不做跳过/续传判定。
        """
        # 【启动闸门】同 initialize_with_cache：模型未加载时冷启动/预热必然全链失败
        self.ensure_model_ready()

        # 正常执行完整冷启动和预热
        _auto_log("═══ 系统启动：冷启动与预热 ═══")
    
        # ─ 冷启动阶段 ────────────────────────────────
        coldstart_prompts = self.sys_prompts.get("coldstart", {})
        if coldstart_prompts:
            _auto_log(f"[冷启动] 开始执行 {len(coldstart_prompts)} 条冷启动提示...\n")
        
            success = self.coldstart.run_coldstart(start_from=1)
        
            if not success:
                _auto_log("[警告] 冷启动未完成，缓存已保存进度", level=logging.WARNING)
                return
        else:
            _auto_log("[冷启动] ⚠ 无冷启动提示词，跳过", level=logging.WARNING)
    
        # ─ 预热阶段 ────────────────────────────────
        preheat_ok = self.coldstart.run_preheat(use_incremental=True)

        if not preheat_ok:
            self._mark_preheat_incomplete(resume_from=1)
            return

        # 保存完整缓存
        self.cache.save(status="complete")
    
        _auto_log("═══ 系统就绪 ══")

    def _mark_preheat_incomplete(self, resume_from: int):
        """预热失败时的收口：不写 complete（否则下次启动会跳过预热），只记“待续跑的预热位置”

        【修复】failed_step 编码为「冷启动步数 + 预热失败条号」：步号在冷启动段与预热段之间
        连续编号（冷启动 1..N，预热从 N+1 开始）。run_coldstart 会跳过全部已完成步骤，
        run_preheat 从 start_from 续跑，因此续传等价于“冷启动已完成、从预热第 k 条接着跑”。

        已成功的预热消息保留在缓冲区里与旧缓存按步合并落盘（不再丢弃）：否则下次续跑
        会从第 1 条重跑，而链上已经躺着前 k-1 条，预热段在上下文里出现两份。
        """
        total = len(self.sys_prompts.get("coldstart", {}) or {})
        failed_in_preheat = getattr(self.coldstart, "last_failed_step", None) or 1
        self.cache.save(status="incomplete", failed_step=total + failed_in_preheat,
                        resume_from=resume_from)
        _auto_log(f"[警告] 预热未完成（第 {failed_in_preheat} 条失败），缓存记为 incomplete："
                  f"下次启动将跳过冷启动与已完成的预热，从第 {failed_in_preheat} 条续跑",
                  level=logging.WARNING)

    def resume_coldstart_and_preheat(self, start_from):
        """从指定步骤续传冷启动，再跑预热并收口缓存（incomplete 缓存的续传出口）

        仅在 initialize_with_cache 的 incomplete 分支调用：该分支已完成「重建已走过的
        上下文」，本方法负责把剩下的冷启动步骤补齐，使缓存回到 complete。

        Args:
            start_from: 续传起始步号（1 基，即缓存中的 failed_step）；
                缺失/非法时归一化为 1（重跑全部冷启动，避免静默丢步骤）

        失败语义：冷启动续传再次失败时缓存保持 incomplete（执行层已落盘最新进度），
        本方法不抛异常——与 execute_coldstart_and_preheat 的失败处理一致，
        启动继续，下次启动按新的 failed_step 再续。
        """
        try:
            start_from = int(start_from)
        except (TypeError, ValueError):
            _auto_log(
                f"[警告] 缓存中的 failed_step 不可用（{start_from!r}），将重跑全部冷启动",
                level=logging.WARNING,
            )
            start_from = 1
        if start_from < 1:
            start_from = 1

        total_coldstart = len(self.sys_prompts.get("coldstart", {}) or {})
        if start_from > total_coldstart:
            preheat_start = max(1, start_from - total_coldstart)
            _auto_log(f"\n[续传] 冷启动已完成（{total_coldstart} 步），从预热第 {preheat_start} 条继续...\n")
        else:
            preheat_start = 1
            _auto_log(f"\n[续传] 从 Step {start_from} 继续冷启动...\n")

        if not self.coldstart.run_coldstart(start_from=start_from, include_system=False):
            _auto_log("[警告] 续传失败，缓存已保存进度", level=logging.WARNING)
            return

        _auto_log("[信息] 冷启动完成，开始执行预热...")
        # 【修复】增量模式：续传链（复用旧链或重放）必定以 system prompt 开头，再发一份 system
        # 只会把它重复注入一次并多算一段 prefill；与 execute_coldstart_and_preheat 的预热口径统一
        preheat_ok = self.coldstart.run_preheat(use_incremental=True, start_from=preheat_start)
        if not preheat_ok:
            self._mark_preheat_incomplete(resume_from=start_from)
            return

        # resume_from 告诉缓存层：旧缓存中前 start_from-1 步需要保留并与本轮缓冲拼接
        self.cache.save(status="complete", resume_from=start_from)
        _auto_log("[信息] ✓ 续传完成，Session 已建立")

    # ── KV cache 预热（按最近对话重建） ──────────────────────

    def warmup_from_history(self):
        """
        Session 预热：快速重建 KV cache
    
        策略：
        1. 如果历史较短（< 20 条），一次性发送所有历史
        2. 如果历史较长，发送最近的 N 条
        """
        # 【新增】仅使用与用户的对话（chat）阶段重建 KV cache（先过滤后切片，统一走 get_chat_history）
        chat_history = self.hist.chat_entries()
        if len(chat_history) < 2:
            return
    
        _auto_log(f"[预热] 检测到 {len(chat_history)} 条历史对话，正在重建 KV cache...")
    
        # 构建预热消息
        warmup_messages = []
    
        # 添加 system prompt
        warmup_messages.append({
            "role": "system",
            "content": self.pm.build_system_prompt()
        })
    
        # 策略选择：根据历史长度决定
        max_warmup_rounds = RESPONSES_API_MAX_INITIAL_ROUNDS
        if len(chat_history) <= max_warmup_rounds * 2:
            # 短历史：发送全部
            for entry in chat_history:
                role = entry["role"]
                content = entry["content"]
            
                if role == "user":
                    warmup_messages.append({"role": "user", "content": content})
                elif role == "assistant":
                    warmup_messages.append({"role": "assistant", "content": content})
        else:
            # 长历史：只发送最近的 N 轮
            recent_history = chat_history[-(max_warmup_rounds * 2):]
        
            # 添加一个摘要提示
            early_count = len(chat_history) - len(recent_history)
            summary = f"【系统：之前有 {early_count} 轮和用户的对话但很多已遗忘，以下是最近的对话内容】"
            warmup_messages.append({"role": "user", "content": summary})
        
            for entry in recent_history:
                role = entry["role"]
                content = entry["content"]
            
                if role == "user":
                    warmup_messages.append({"role": "user", "content": content})
                elif role == "assistant":
                    warmup_messages.append({"role": "assistant", "content": content})
    
        # 执行预热
        success = self.llm.warmup_session(warmup_messages)
        if success:
            _auto_log("[预热] ✓ 预热完成，后续对话将享受 KV cache 加速")
        else:
            _auto_log("[预热] ⚠ 预热未完成，将使用延迟加载策略", level=logging.WARNING)

    # ── 运行期失效恢复 ────────────────────────────────────────

    def recover_session(self, reason: str = "") -> bool:
        """previous_response_id 失效恢复（实现在 SessionRebuilder）

        签名兼容 () -> bool：EgoLoopRunner 以回调方式无参注入，返回 True 表示重建成功、
        调用方应重试本轮请求。reason 仅供内部任务说明触发原因，不影响行为。
        """
        return self.rebuilder.recover_session(reason=reason)

    def ensure_chain(self, reason: str = "") -> bool:
        """内部任务（审查 / 自省 / 自我定义）执行前确保会话链可用

        EGO 是有状态推理：链在，system（L1 + L2 快照）就已经在链上，调用方不得重复注入；
        链断（为空）则先重建再执行——但不能让内部任务自己去建链：它建出来的链根节点
        是“审查提示”而不是 EGO 的人格，之后所有对话都会接在这条异常链上。

        Args:
            reason: 日志里的任务名（如“备忘录审查”），用于区分是谁触发的重建

        Returns:
            True 链可用（原本就在，或重建成功）；False 重建失败，调用方应放弃本次任务
        """
        if self.llm.get_session_id():
            return True
        _auto_log(f"[信息] {reason or '内部任务'}：会话链为空，先重建 Session 再执行")
        return self.recover_session(reason=f"{reason or '内部任务'}前发现会话链为空")

    # ── 运行期整理（上下文超阈重建）──────────────────────────

    def rebuild_to_initial(self, stage_name: str = "Context-Rebuild") -> bool:
        """换链整理：弃掉当前链，按「启动初始化」重建一条干净链

        【与 rebuild_session() 的分工】
          · rebuild_session()：链失效恢复——逐条重放历史（与全链同为 tool_choice="auto"）、
        　　伪装成没断过，并会付出数分钟的额外往返；
          · rebuild_to_initial()：整理上下文——只建 system + 最近 N 条 + 接续指令，
        　　靠 system 里的状态快照接状态（快照由调用方在重建前写入）。
        两者都省上下文，但后者才是“整理”该做的事：链上不多出模型对历史的回声。

        【失败保留旧链】新链未立起时把链头改回 saved_id：旧链在服务端仍完整，
        用户可继续对话（不能把链头留成 None，否则下一轮会被当成“链失效”再去重建）。

        Args:
            stage_name: 采集/日志用的阶段名

        Returns:
            True 新链已建立且缓存已回写；False 本次放弃（已回滚，旧链可继续用）
        """
        saved_id = self.llm.get_session_id()
        _auto_log(f"[整理] 开始重建会话链（stage={stage_name}，"
                  f"旧链头 {saved_id[:20] if saved_id else 'None'}）")
        self.llm.set_session_id(None)

        try:
            self.initialize_session(stage_name=stage_name)
        except StartupError as e:
            # 引擎不可用：不向外抛（本路径由定时任务/命令触发，不是启动闸门），
            # 但必须恢复链头，否则后续对话会以裸模型身份发请求
            self.llm.set_session_id(saved_id)
            _auto_log(f"[整理] ✗ 引擎不可用，已恢复旧链：{e}", level=logging.ERROR)
            return False

        # 【关键】initialize_session 会吞掉除 StartupError 外的所有异常（只落一条 ERROR
        # 日志），所以成功判据只能是“链头非空”，不能靠 try/except
        new_id = self.llm.get_session_id()
        if not new_id:
            self.llm.set_session_id(saved_id)
            _auto_log("[整理] ✗ 新链未建立，已恢复旧链（旧链在服务端仍完整）", level=logging.ERROR)
            return False

        # 【顺序不能反】先写骨架（无链头）再回写链头：先写带链头的缓存会留下
        # “status=complete 但无 previous_response_id”的文件，下次启动会跳过初始化
        try:
            self.cache.create_initial()
            self.cache.update_session_id()
        except Exception as e:
            # 链已可用，缓存写失败只影响下次启动的诊断路径，不回滚
            _auto_log(f"[整理] ⚠ 缓存回写失败（链已可用，不影响对话）：{e}", level=logging.WARNING)

        # 【必须】重建刚发过真实请求，服务端已热（活动时间由 chat 出口 hook 记录）
        _auto_log(f"[整理] ✓ 会话链已重建（新链头 {new_id[:20]}...）")
        return True

    # ── 缓存回写（对外入口）──────────────────────────────────

    def update_session_id_in_cache(self):
        """把当前 previous_response_id 写回冷启动缓存（缓存层实现在 ColdstartCache）

        保留此公共入口：core 在 /clear 重建与定期保存时调用；内部一律直接用 self.cache。
        """
        self.cache.update_session_id()

    # ── 服务端保活探测 ──────────────────────────────────────────

    def touch_activity(self):
        """记录一次「成功的」 LLM 调用时间（保活滑动窗口基准）

        【唯一触发点】由 core 注入给 llm 的出口 hook 调用：任何一次非错误返回的
        chat() 都会走到这里，包括冷启动 / 预热 / canary / 会话重建 / 自对话 /
        自省 / 备忘录 / 保活探测。调用方不得自行调用（散点写法已于 2026-11-23 收敛）。
        """
        self._last_llm_activity = time.time()

    def last_activity_ts(self) -> float:
        """上次成功 LLM 调用的绝对时间戳（time.time() 口径；0 = 进程内从未成功）

        供保活调度算 next_run 基准。基准必须是「活动发生的时刻」而不是任务触发时刻：
        hook 在探测请求返回后才触发，比任务触发时刻晚一次探测的耗时，用任务 last_run
        会让到点判定永远差几秒 → 每次保活都要多等一个探测时长。
        """
        return self._last_llm_activity

    def idle_seconds(self) -> float:
        """距上次成功 LLM 调用的秒数（供保活预检判定）"""
        return time.time() - self._last_llm_activity

    def warmup_server(self) -> bool:
        """发一次轻量"链内"探测，把服务端 KV 增热；成功后回滚链头，不留痕迹。

        服务端在空闲/模型恢复阶段处理首个请求时容易卡住（no_token 超时、0 token），
        提前发一个只允许极短输出的探测，迫使服务端完成模型加载/资源预热，使随后的
        正式请求能快速产出。

        【修复】探测改为"链内探测"：存在 previous_response_id 时将其一并携带，并从响应
        同步新的会话链头（与 _validate_previous_response_id 同构）。原实现发的是"无
        previous_response_id 的全新无状态请求"，在单 slot（LRU 换入）下会顶掉主会话已
        缓存的 KV 前缀，使紧随其后的正式请求 t_last=-1、从 0% 重算整段上下文（空闲越久
        上下文越大，代价越高）。链内探测只延长、不替换 KV 前缀，兼得"唤醒模型"与
        "保留会话缓存"。无会话链（冷启动）时仍按无状态探测处理。

        【临时】链头回滚当前停用（下方 `if False and cur_id`，2026-11-25 为定位
        "回滚把紧随其后的正式请求打成全量"而临时关闭）。停用期间探测会在链上留下一轮
        "保活探测 / OK"，正式请求从探测的分支接续——正好继承探测刚增热的 KV。

        Returns:
            True  探测成功：链头已回滚到探测前（活动时间已由 chat 出口的 hook 刷新）
            False 探测失败 / 空输出 / 异常：链头同样已回滚到探测前，但活动时间口径不同——
                  错误串与异常不触发活动 hook（idle_seconds 继续增长，加冷却后即可重探）；
                  空输出（正文与推理皆空）时 chat 返回 ""、不属错误契约，活动 hook 照常
                  触发，故活动时间已被刷新，重探要等满一个保活周期
                  （SERVER_KEEPALIVE_MINUTES），不只是等冷却。
        """
        cur_id = self.llm.get_session_id()
        try:
            _auto_log(f"[信息] ⏳ 服务端保活探测（{SERVER_WARMUP_TIMEOUT}s 超时）...")
            # 【统一调用】走主会话唯一出口：存在 previous_response_id 时自动携带（链内探测），
            # 只延长、不替换 KV 前缀；apply_session=bool(cur_id) 保持原语义——
            # 仅在原本就有链时接管探测产生的新链头，冷启动无链时不接管
            response = self.llm.chat(
                [{"role": "user", "content": "【系统：保活探测，仅输出“<SAY>OK</SAY>”即可。】"}],
                temperature=0.0,
                stage="warmup",
                timeout=SERVER_WARMUP_TIMEOUT,
                max_tokens=16,
                apply_session=bool(cur_id),
                # 【工具】用 auto：tool_choice=none 会让服务端**不渲染工具段**（实测带同一组
                # tools 时，none 的 input 与完全不带 tools 逐 token 相同，auto 则多出 813）。
                # 探测接在 auto 链尾，却因前缀从工具段起失配而整段重算（实测 unc 22940/99.2s）。
                # 改回 auto 后与本链其它调用同序列，可继承热 KV。
                # 假阳性由下方判定兜住：正文 / 推理 / 原生工具调用任一非空都说明服务端出了字。
                tool_choice="auto",
            )
            # 【两条失败路径都要回滚（当前临时停用）】错误串与空输出都不代表“探测未接管链头”：
            # apply_session=bool(cur_id) 下探测可能已推进 _previous_response_id，不回去
            # 就会把“仅输出 OK”那句留在主链上。rollback_session 幂等，未接管时空操作。
            # 【空输出单列一条】错误串能判出来，空输出判不出来：模型若把这一轮走成
            # function_call（或引擎只回了空 delta），响应既不是错误、也没有一个字，
            # 记成“✓ 已保活”就是假阳性——而探测的全部意义就是确认服务端能出 token。
            # 【“出字”= 正文 / 推理 / 工具调用任一非空】reasoning 是服务端产 token 的
            # 直接证据：推理模型可能把本就稀缺的 max_tokens 全用在思考上，正文为空却
            # 已证明服务端活着。原生工具调用同样是（auto 下模型若选择调工具，说明引擎
            # 确实在跑）。三者全空才是真未出字——只看正文会把这两种情况误判为失败
            # （方向相反的假阴性）。
            tool_calls = list(self.llm.last_tool_calls or [])
            fail_msg = ""
            if is_llm_error(response):
                fail_msg = f"保活探测失败，正式请求可能仍会较慢: {str(response)[:80]}"
            elif not ((response or "").strip() or (self.llm.last_reasoning or "").strip()
                      or tool_calls):
                fail_msg = "保活探测既无正文也无推理也无工具调用，未确认服务端已出字（下轮重试）"
            if fail_msg:
                _auto_log(f"[警告] {fail_msg}", level=logging.WARNING)
                # 【临时停用】保活探测的链头回滚：观察「回滚」本身对 KV 缓存复用的影响。
                # 恢复时把 False and 去掉即可。
                if False and cur_id:
                    self.llm.rollback_session(cur_id)
                return False
            # 【临时停用】保活探测的链头回滚：观察「回滚」本身对 KV 缓存复用的影响。
            # 恢复时把 False and 去掉即可。
            if False and cur_id:
                # 【必须无条件回滚】探测只为增热 KV 前缀，其响应绝不能被主链复用：
                # 探测那句指令与回复会作为真实历史留在链上。回滚到探测前的节点，
                # 下一次请求从那里分叉，探测文本留在被丢弃的分支上。增热不受影响——
                # 缓存按 token 前缀命中，前缀正是探测前那条链。
                # （原先还在此检查 last_tool_calls、告警“探测产生了工具调用”。改用 auto 后
                # 该情形确实可能发生：探测被模型当成一次工具调用回应。它同样证明引擎在出
                # token，上方判定按“出字”放行，仍会走到这里回滚，探测指令与这次调用一起
                # 留在被丢弃的分支上。故此处只剩回滚。）
                self.llm.rollback_session(cur_id)
            if tool_calls and not cur_id:
                # auto 下模型可能把探测当成一次工具调用来回应（无链时也无处回滚）：这证明
                # 引擎在出字，故不算失败，但这枚 call_id 没有回传，会留在链上。只记一笔备查。
                names = "、".join(c.get("name", "?") for c in tool_calls)
                _auto_log(f"[警告] 保活探测产生 {len(tool_calls)} 个工具调用（{names}）且未回传，"
                          f"已留在链上", level=logging.WARNING)
            if not (response or "").strip() and not (self.llm.last_reasoning or "").strip():
                # auto 下被当成工具调用：也是出了字（上方已告警留痕）
                _auto_log(f"[信息] ✓ 服务端已保活（仅产出 {len(tool_calls)} 个工具调用）")
            elif not (response or "").strip():
                # 仅推理也算出字：单独记一笔，否则日志里看不出保活究竟靠什么判定通过
                _auto_log(f"[信息] ✓ 服务端已保活（仅产出推理 {len(self.llm.last_reasoning or '')} 字）")
            else:
                _auto_log("[信息] ✓ 服务端已保活")
            return True
        except Exception as e:
            _auto_log(f"[警告] 保活探测异常: {e}", level=logging.WARNING)
            return False
