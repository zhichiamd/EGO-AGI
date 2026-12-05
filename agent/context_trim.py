# -*- coding: utf-8 -*-
"""
上下文整理子系统（状态快照 + 换链重建，Mixin 文件级解耦）

阶段 A：手动入口 `/trim`，不受阈值与空闲门槛约束（用户主动要求即视为合适时机）。
阶段 B：`context_trim` 定时任务——三道门全部满足才自动整理：
        总开关 / ratio ≥ CONTEXT_REBUILD_RATIO / 距最近用户输入 ≥ 空闲门槛。
        两道防抖代替次数上限：地板过高标记（整理后仍超阈值 → 停止自动只告警）
        与失败指数退避（5→15→30→60 分钟封顶，成功后清零）。

【为什么必须两步连做】快照要先写进 system prompt，新链才拿得回来；而 system 一变，
旧链的 KV 前缀全部作废——"只更新快照不重建"会留下一条永远命中不了的旧链。
因此生成快照与换链必须在同一个锁内连续完成，不能拆成两个定时步骤。

【为什么不压缩消息】实测重建落点 ≈ system 14.3k + 最近 20 条 3.2k ≈ 17.5k：system
是地板，历史最多省 4%。真正能跨链传下去的是"语义状态"，也就是这份快照。
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta

from agent.instructions import strip_instructions
from agent.llm import is_llm_error, add_timestamps
from agent.executor import PRIORITY_P2
from config import (
    CONTEXT_SNAPSHOT_MAX_CHARS,   # 快照字数上限（超限即放弃，不截断）
    TEMPERATURE_CONTEXT_SNAPSHOT,  # 快照生成温度
    CONTEXT_SNAPSHOT_TIMEOUT,     # 快照请求超时（秒）
    LOCK_ACQUIRE_TIMEOUT,         # 手动 /trim 的等锁超时
    CONTEXT_REBUILD_ENABLED,      # 自动整理总开关（阶段 B）
    CONTEXT_REBUILD_RATIO,        # 自动整理阈值（占 loaded_context_length）
    CONTEXT_REBUILD_IDLE_MINUTES,  # 空闲门槛：距最近一次用户输入的分钟数
    CONTEXT_REBUILD_RETRY_BASE_MIN,  # 失败退避基数（5→15→30→60 封顶）
    CONTEXT_REBUILD_CHECK_SECONDS,  # 自动触发的检查间隔（秒）
)


# 获取 logger 实例（与 core.py 同名，日志归属不变）
logger = logging.getLogger("EGOAgent")


def _auto_log(message: str, level: int = logging.INFO):
    """记录日志（级别由调用方显式指定，默认 INFO）"""
    logger.log(level, message)


def _ratio_text(ratio) -> str:
    """占比显示：上限未知时不给数字（不拿 max_context_length 冒充上限）"""
    return f"{ratio * 100:.1f}%" if isinstance(ratio, (int, float)) else "上限未知"


# 快照提示词：内联为代码常量（与 self_definition / 自省一致，不进 sys.json）
# —— 版本随代码走，不会被误改；改它等于改"接续点的写法"，应当有 diff 可查。
_SNAPSHOT_PROMPT = (
    "【系统: 即将触发工作上下文（KV Cache）压缩重建。为重建后的自己写一份“意识快照”，直接输出正文，严禁任何前缀、解释或指令标签。\n"
    "[锚点] 当前认知焦点及所处能级；\n"
    "[原点] 已达成的核心结论（仅限影响后续的内容）；\n"
    "[悬置] 被中断的逻辑链条及下一步触发方向；\n"
    "[快照] 主体性状态与对用户的实时感知。\n\n"
    f"要求：第一人称，极简且高保真，总字数不超过 {CONTEXT_SNAPSHOT_MAX_CHARS} 字。】"
)


class ContextTrimMixin:
    """上下文整理（快照 + 换链重建）：由 EGOAgent 继承混入"""

    def _init_context_trim_state(self):
        """初始化整理状态（由 EGOAgent.__init__ 调用，必须早于调度器注册）"""
        # 重建进行中：process_input 用它拦断新问题。process_input 取锁是无超时的
        # acquire()，不拦会让人干等整轮重建（快照 + prefill，实测分钟级）
        self._rebuilding = False
        # 最近一次用户输入时刻（阶段 B 的空闲门槛，不用 touch_activity：
        # 那记的是 LLM 活动，含后台任务）
        self._last_user_input_ts = 0.0

    # ── 阶段 B：超阈值自动触发（统一调度器任务：context_trim）──────────

    def _register_context_trim_task(self):
        """注册超阈值自动整理任务（由 EGOAgent.__init__ 调用，必须早于 reschedule）

        三道门（全部满足才执行）：总开关 / ratio ≥ CONTEXT_REBUILD_RATIO /
        距最近用户输入 ≥ CONTEXT_REBUILD_IDLE_MINUTES。
        两道防抖代替“每日次数上限”：地板过高标记防“每次重建都救不回来”，
        失败指数退避防“引擎不可用时每分钟重试”。
        """
        self._ctx_trim_ceiling_high = False   # 整理后占比仍≥阈值：system 自身太高
        self._ctx_trim_fail_count = 0         # 连续失败次数（决定退避阶梯）
        self._ctx_trim_backoff_until = 0.0    # 退避截止（time.time() 口径）
        self.scheduler.register(
            "context_trim",
            enabled=CONTEXT_REBUILD_ENABLED,
            next_run_fn=self._context_trim_next_run,
            execute_fn=self._execute_context_trim_task,
            priority=PRIORITY_P2,
            cancel_check=self._context_trim_cancel_,   # 出队复查（True = 丢弃）
        )
        if CONTEXT_REBUILD_ENABLED:
            _auto_log(f"[信息] ✓ 上下文自动整理已启用：阈值 {CONTEXT_REBUILD_RATIO:.0%}、"
                      f"空闲门槛 {CONTEXT_REBUILD_IDLE_MINUTES:g} 分钟、"
                      f"失败退避基数 {CONTEXT_REBUILD_RETRY_BASE_MIN:g} 分钟")
        else:
            _auto_log("[信息] ℹ 上下文自动整理未启用（可通过 EGO_CONTEXT_REBUILD_ENABLED=true 启用）")

    def _context_trim_next_run(self, task):
        """下次检查：退避期内排到退避截止，否则固定 CONTEXT_REBUILD_CHECK_SECONDS

        ratio 只随真实 LLM 调用变化，get_context_info() 只读内存不产生请求，
        因此固定间隔复查比“精确推算最早满足时刻”更简单、也可预期
        （代价：窗口满足后最多晚一个间隔接手，不影响正确性）。
        """
        now = datetime.now()
        if self._ctx_trim_backoff_until > now.timestamp():
            return datetime.fromtimestamp(self._ctx_trim_backoff_until)
        return now + timedelta(seconds=CONTEXT_REBUILD_CHECK_SECONDS)

    def _context_trim_cancel_(self) -> bool:
        """出队复查：返回 True 表示本次不整理（三道门 + 两道防抖 + 防重入）

        ratio 为 None（上限未知）时一律不自动整理：没有分母就没有“余量”可言，
        此时自动重建是在猜，而重建是分钟级操作，猜错的代价由用户承担。
        """
        ratio = self.get_context_info().get("ratio")

        # 地板过高：整理救不回来（system 自身过高），只等 ratio 自然回落
        if self._ctx_trim_ceiling_high:
            if isinstance(ratio, (int, float)) and ratio < CONTEXT_REBUILD_RATIO:
                self._ctx_trim_ceiling_high = False
                _auto_log("[整理] ℹ 占比已回落至阈值下，恢复自动整理")
            return True

        if time.time() < self._ctx_trim_backoff_until:
            return True
        if not isinstance(ratio, (int, float)) or ratio < CONTEXT_REBUILD_RATIO:
            return True
        if time.time() - self._last_user_input_ts < CONTEXT_REBUILD_IDLE_MINUTES * 60:
            return True
        return self._rebuilding

    def _execute_context_trim_task(self):
        """执行自动整理（worker 内、已持锁）

        锁由执行通道 worker 持有，本方法不再 acquire；_rebuilding 必须置位——
        process_input 靠它在入队前拦断新提问（重建是分钟级，不拦会让人干等）。
        """
        if self._rebuilding:
            return
        started = time.time()
        self._rebuilding = True
        try:
            ok, message = self._trim_locked()
        except Exception as e:
            ok, message = False, f"[错误] 自动整理异常: {e}"
        finally:
            self._rebuilding = False

        _auto_log(f"[整理] 自动整理{'完成' if ok else '未完成'}，耗时 {time.time() - started:.1f}s")
        self._apply_trim_outcome(ok, message)

    # ── 对外入口（/trim）──────────────────────────────────

    def run_context_trim(self, timeout: float = LOCK_ACQUIRE_TIMEOUT):
        """手动 /trim 的统一实现：生成状态快照 → 换链重建

        不受阈值与空闲门槛约束（用户主动要求即视为合适时机），但仍串 _agent_lock
        与后台任务互斥，并用 _rebuilding 拦断整理途中发来的提问。

        Args:
            timeout: 等锁超时（秒）

        Returns:
            (ok, message)：ok=False 时 message 说明原因，CLI/GUI 原样展示
        """
        if not self._agent_lock.acquire(timeout=timeout):
            return False, "[错误] 后台任务正在运行，未能获取锁，请稍后再试"

        started = time.time()
        self._rebuilding = True
        try:
            ok, message = self._trim_locked()
        except Exception as e:
            _auto_log(f"[整理] ✗ 执行异常: {e}", level=logging.WARNING)
            ok, message = False, f"[错误] 上下文整理异常: {e}"
        finally:
            self._rebuilding = False
            self._agent_lock.release()

        _auto_log(f"[整理] 本次整理{'完成' if ok else '未完成'}，耗时 {time.time() - started:.1f}s")
        self._apply_trim_outcome(ok, message)   # 手动与自动共用同一套防抖处置
        return ok, message

    # ── 内部流程 ──────────────────────────────────────────

    def _trim_locked(self):
        """持锁执行整理（快照 → 写盘 → 换链），调用方保证已持锁且已置 _rebuilding"""
        before = self.get_context_info()
        _auto_log(f"[整理] 开始：当前占用 {before.get('peak_input') or '?'} "
                  f"({_ratio_text(before.get('ratio'))})")

        snapshot = self._build_context_snapshot()
        if not snapshot:
            # 旧链、旧快照都不动：接续点比上下文占用重要
            return False, "[错误] 状态快照生成失败，本次不重建（旧链与旧快照均未改动）"

        self.pm.update_snapshot(snapshot)

        if not self.session.rebuild_to_initial():
            return False, ("[错误] 会话链重建失败，已回到原链；新快照已写入 "
                           "（下次重建/重启生效），当前对话不受影响")

        after = self.get_context_info()
        return True, (
            f"[系统] ✓ 上下文已整理：{before.get('peak_input') or '?'}"
            f"（{_ratio_text(before.get('ratio'))}）→ "
            f"{after.get('peak_input') or '?'}（{_ratio_text(after.get('ratio'))}）\n"
            f"  状态快照 {len(snapshot)} 字已写入系统提示，新链已接续"
        )

    def _build_context_snapshot(self):
        """在当前链上让模型写一份状态快照（1 次请求；失败返回 None）

        【链为空先补链】否则链的根节点会变成"快照提示"，之后所有对话都接在这条
        异常链上（与自我定义同一处置，见 session.ensure_chain 的说明）。
        """
        if not self.session.ensure_chain("状态快照"):
            _auto_log("[整理] ✗ 会话链不可用且重建失败，放弃本次整理", level=logging.WARNING)
            return None

        messages = [{"role": "user", "content": _SNAPSHOT_PROMPT}]
        add_timestamps(messages)  # 统一附加当前时间戳（增量消息）

        _auto_log(f"[整理] 生成状态快照（上限 {CONTEXT_SNAPSHOT_MAX_CHARS} 字）...")

        try:
            response = self.llm.chat(
                messages, TEMPERATURE_CONTEXT_SNAPSHOT, stage="Context-Snapshot",
                timeout=CONTEXT_SNAPSHOT_TIMEOUT,
                # 【工具】用 auto 而非 none：none 会让服务端**不渲染工具段**（实测带同一组 tools
                # 时，none 的 input 与不带 tools 逐 token 相同，auto 多出 813），本请求接在 auto
                # 链上，前缀从工具段起即失配 → 整段重算。与本链其余调用同序列才能继承热 KV。
                # 若模型误走 function_call 得到空正文，下方“快照内容为空”分支已能兜住。
                tool_choice="auto",
            )
            self.debug_log.save(response, round_num=-1, stage="context-snapshot", step=0,
                                tool_calls=self.llm.last_tool_calls,
                                reasoning=self.llm.last_reasoning)
        except Exception as e:
            _auto_log(f"[整理] ✗ 快照请求异常: {e}", level=logging.WARNING)
            return None

        if is_llm_error(response):
            _auto_log(f"[整理] ✗ 快照请求失败: {str(response)[:80]}", level=logging.WARNING)
            return None

        content = strip_instructions(response).strip()

        if not content:
            _auto_log("[整理] ✗ 快照内容为空，放弃本次整理", level=logging.WARNING)
            return None

        if len(content) > CONTEXT_SNAPSHOT_MAX_CHARS:
            # 不截断：截断的快照会让接续点信息残缺，而残缺的接续点比没有更危险
            _auto_log(f"[整理] ✗ 快照超字数（{len(content)} > {CONTEXT_SNAPSHOT_MAX_CHARS}），"
                      f"放弃本次整理", level=logging.WARNING)
            return None

        _auto_log(f"[整理] ✓ 快照已生成（{len(content)} 字）")
        return content

    # ── 结果处置（手动 /trim 与自动路径共用）────────────────

    def _apply_trim_outcome(self, ok: bool, message: str):
        """根据整理结果更新防抖状态

        成功：清失败计数与退避；若占比仍 ≥ 阈值则置“地板过高”（只告警，停止自动整理）。
        失败：失败计数 +1，按 基数×{1,3,6,12} 退避（5→15→30→60 分钟封顶）。
        手动 /trim 也走这里：用户主动整理失败也说明环境有问题，应当让自动路径自己退避；
        手动入口本身不受退避约束（随时可再试）。
        """
        if ok:
            self._ctx_trim_fail_count = 0
            self._ctx_trim_backoff_until = 0.0
            ratio = self.get_context_info().get("ratio")
            if isinstance(ratio, (int, float)) and ratio >= CONTEXT_REBUILD_RATIO:
                self._ctx_trim_ceiling_high = True
                _auto_log(f"[整理] ⚠ 整理后占比仍为 {ratio * 100:.1f}%（阈值 "
                          f"{CONTEXT_REBUILD_RATIO:.0%}）：system 自身已过高，停止自动整理，"
                          f"仅告警（需 L2 认知瘦身或调低阈值）", level=logging.WARNING)
            else:
                self._ctx_trim_ceiling_high = False
            return

        self._ctx_trim_fail_count += 1
        steps = (1, 3, 6, 12)     # × 基数 → 5 / 15 / 30 / 60 分钟
        mult = steps[min(self._ctx_trim_fail_count - 1, len(steps) - 1)]
        delay = CONTEXT_REBUILD_RETRY_BASE_MIN * mult
        self._ctx_trim_backoff_until = time.time() + delay * 60
        _auto_log(f"[整理] ⚠ 第 {self._ctx_trim_fail_count} 次失败，{delay:g} 分钟后重试；"
                  f"{message}", level=logging.WARNING)
