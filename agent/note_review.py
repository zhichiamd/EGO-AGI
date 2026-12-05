# -*- coding: utf-8 -*-
"""
定点审查备忘录子系统（Mixin 文件级解耦）

借鉴定点自省（审查 L2 认知库）的调度模式，每日定点审查备忘录条目：
调度（_calculate_next_note_review_time / 统一调度器注册 _register_note_review_task）、
后台执行（_execute_note_review_task，由执行通道 worker 持锁执行）、
启停与状态（stop/start/set/get + 手动入口 run_note_review_cycle）、
审查周期（_execute_note_review_cycle：LLM 输出 NOTE_DEL / NOTE_ADD 白名单指令执行）。
方法体通过 self 鸭子类型访问 EGOAgent 实例属性，行为与既有 mixin 风格一致。
"""

from __future__ import annotations

import logging
import traceback
from datetime import datetime

from agent.instructions import (
    parse_instructions, merge_tool_calls, run_instruction_batch,
    deferred_tool_outputs, close_scope_messages,
)
from agent.llm import add_timestamps, is_llm_error
from agent.executor import PRIORITY_P2
from config import (
    AUTO_NOTE_REVIEW_ENABLED,  # 是否启用定点备忘录审查
    AUTO_NOTE_REVIEW_TIME,  # 定点审查时间（格式："HH:MM"）
    TEMPERATURE_NOTE_REVIEW,  # 审查温度
    NOTE_REVIEW_API_TIMEOUT,  # 审查阶段超时（秒）
    LOCK_ACQUIRE_TIMEOUT,  # 手动触发等锁超时（秒）
)


# 获取 logger 实例（与 core.py 同名，日志归属不变）
logger = logging.getLogger("EGOAgent")


def _auto_log(message: str, level: int = logging.INFO):
    """
    记录日志（级别由调用方显式指定，默认 INFO；不再靠关键词猜测）

    Args:
        message: 要记录的消息
        level: 日志级别（logging.INFO / WARNING / ERROR）
    """
    logger.log(level, message)


class NoteReviewMixin:
    """EGO 智能体的定点备忘录审查子系统（由 EGOAgent 继承混入）"""

    def _register_note_review_task(self):
        """在统一调度器中注册定点备忘录审查任务（由 EGOAgent.__init__ 调用）"""
        self._note_review_enabled = AUTO_NOTE_REVIEW_ENABLED
        self._note_review_time = AUTO_NOTE_REVIEW_TIME
        self.scheduler.register(
            "note_review",
            enabled=self._note_review_enabled,
            next_run_fn=self._note_review_next_run,
            execute_fn=self._execute_note_review_task,
            priority=PRIORITY_P2,
        )
        if self._note_review_enabled:
            _auto_log(f"[信息] ✓ 定点备忘录审查已启用，时间: {AUTO_NOTE_REVIEW_TIME}")
        else:
            _auto_log("[信息] ℹ 定点备忘录审查未启用（可通过 EGO_AUTO_NOTE_REVIEW_ENABLED=true 启用）")

    def _calculate_next_note_review_time(self):
        """计算下一次备忘录审查执行时间"""
        now = datetime.now()

        try:
            hour, minute = map(int, self._note_review_time.split(':'))
        except Exception:
            _auto_log(f"[错误] 无效的备忘录审查时间格式: {self._note_review_time}，应为 'HH:MM'", level=logging.ERROR)
            return None

        # 【修复】捕获数值越界（如 env 误配 "99:99"）：replace 会抛 ValueError，此前未捕获导致启动崩溃
        try:
            target_time = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        except ValueError:
            _auto_log(f"[错误] 备忘录审查时间数值越界: {self._note_review_time}，小时应为 00-23，分钟应为 00-59", level=logging.ERROR)
            return None

        if target_time <= now:
            from datetime import timedelta
            target_time += timedelta(days=1)

        return target_time

    def _note_review_next_run(self, task):
        """备忘录审查下次执行：下一个目标定点（今天未到则今天，已过则明天）"""
        return self._calculate_next_note_review_time()

    def _execute_note_review_task(self):
        """执行定点备忘录审查任务（业务回调；由执行通道 worker 持锁执行，不再自己取锁）"""
        _auto_log(f"\n{'='*60}")
        _auto_log(f"[定时任务] ⏰ 触发定点备忘录审查任务（{datetime.now().strftime('%Y年%m月%d日 %H:%M')}）")
        _auto_log(f"{'='*60}\n")
        self._execute_note_review_cycle()
        _auto_log("\n[定时任务] ✓ 定点备忘录审查任务完成\n")

    def stop_note_review(self):
        """停止定点备忘录审查任务（统一调度器停用）"""
        # 【修复】同步置位禁用标志：防止运行中任务结束后复活，且允许 start_note_review 重新启用
        self._note_review_enabled = False
        self.scheduler.stop("note_review")
        _auto_log("[系统] 已停止定点备忘录审查任务")

    def start_note_review(self):
        """启动定点备忘录审查任务"""
        if self._note_review_enabled:
            _auto_log("[系统] 定点备忘录审查已在运行中")
            return

        self._note_review_enabled = True
        _auto_log(f"[系统] 启动定点备忘录审查任务，时间: {self._note_review_time}")
        self.scheduler.start("note_review")

    def set_note_review_time(self, time_str: str):
        """设置定点备忘录审查时间（格式："HH:MM"）"""
        # 验证时间格式
        try:
            hour, minute = map(int, time_str.split(':'))
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                _auto_log("[错误] 时间格式无效，小时应为 0-23，分钟应为 0-59", level=logging.ERROR)
                return
        except Exception:
            _auto_log("[错误] 时间格式无效，应为 'HH:MM' 格式", level=logging.ERROR)
            return

        old_time = self._note_review_time
        self._note_review_time = time_str

        self._note_review_enabled = True

        _auto_log(f"[系统] 定点备忘录审查时间已更新: {old_time} → {time_str}")

        # 重新调度（next_run_fn 读取新时间，调度器重排最近事件）
        self.scheduler.start("note_review")

    def get_note_review_status(self) -> str:
        """获取定点备忘录审查状态文本（/auto-note-review status 的统一实现，CLI 与 GUI 共用）"""
        enabled = self._note_review_enabled
        time_str = self._note_review_time
        timer_active = self.scheduler.is_enabled("note_review")

        lines = [
            "[定点备忘录审查状态]",
            f"  启用状态: {'✓ 已启用' if enabled else '✗ 已禁用'}",
            f"  定时器运行: {'✓ 运行中' if timer_active else '✗ 未运行'}",
            f"  设定时间: {time_str}",
        ]
        if enabled and timer_active:
            next_run = self.scheduler.get_next_run("note_review")
            if next_run:
                lines.append("  下次执行: " + next_run.strftime("%Y年%m月%d日 %H:%M:%S"))
        return "\n".join(lines)

    def run_note_review_cycle(self, timeout: float = LOCK_ACQUIRE_TIMEOUT) -> bool:
        """
        /note-review 命令的统一实现：手动触发一次备忘录审查任务

        Args:
            timeout: 锁等待超时（秒）；默认 LOCK_ACQUIRE_TIMEOUT（env 可覆盖）

        Returns:
            True 执行成功；False 超时未获取到锁
        """
        if not self._agent_lock.acquire(timeout=timeout):
            return False
        try:
            self._execute_note_review_cycle()
            return True
        finally:
            self._agent_lock.release()

    def _execute_note_review_cycle(self, stage_label: str = "note-review"):
        """
        执行备忘录审查任务（统一入口，供定时任务和手动命令调用）

        审查全部备忘录条目（含已触发的执行类），找出失效、错误、过时或可合并的内容；
        LLM 输出 NOTE_DEL（删除）/ NOTE_ADD（合并新条目）白名单指令并执行。

        Args:
            stage_label: debug log 的阶段标签（默认 "note-review"）
        """
        entries = self.note.all_entries()

        if not entries:
            _auto_log("[备忘录审查] 备忘录为空，跳过审查")
            return

        _auto_log(f"[备忘录审查] 当前备忘录条目数: {len(entries)}")

        # 构建条目列表（含完整内容，供 LLM 判断失效/合并）
        entries_text = "\n".join(
            f"{i+1}. [{entry.get('id', 'N/A')}] 性质:{entry.get('nature', '')}"
            f" 触发时间:{entry.get('trigger_time') or '无'} 标题:{entry.get('title', '')}"
            f" 内容:{entry.get('content', '')}"
            for i, entry in enumerate(entries)
        )

        review_prompt = (
            "【EGO: 按下述要求审查备忘录条目，找出其中错误或失效的内容并直接处理。】\n"
            f"当前共有 {len(entries)} 条备忘录：\n\n{entries_text}\n\n"
            "如果通过整合多条备忘录条目产生更凝练的新条目，调用 note_add 工具添加（若nature=执行，trigger_time、title 与 content 必填;若nature=备忘，title 与 content 必填）；\n"
            "如果发现需要删除的条目，调用 note_del 工具删除，id 只填条目 ID（如 N_001），严禁添加注解文本；\n"
            "重要：\n"
            "一、本次审查只允许调用 note_add 和 note_del 两个工具，不得调用其它工具。\n"
            # 【收口】旧提示词“需要说明审查结论时可以写一段简短文字”等于给了“交一份
            # 审查报告”这个合法终点：实测 2026-11-17 21:16 那轮正文写了“我将通过
            # note_add 合并…”却一条工具调用都没发，审查完全空转。审查报告不是产出，
            # 增删才是产出，措辞必须把执行摆在唯一出口。
            "二、先审查后执行。审查如果判定需要增删备忘录条目，必须调用工具完成操作；不能只计划不执行。\n"
            "三、不要重复条目原文，也不要把工具参数写进正文。\n"
            "四、如果审查后确认没有任何需要增删的内容，不要调用任何工具，只输出一行【无需操作】。\n"
            # 【P1】一次审查只做一次代谢：step=0 是唯一读到全量清单的时刻，此时交齐；
            # step=1 只用于确认结果，再动手就属于基于局部信息操作，必须拦住
            "五、所有增删必须在本次响应的工具调用中一次性交齐；工具执行结果会在下一轮告知你，"
            "拿到结果后不要再调用工具，仍有待办就留到下次审查。\n"
        )

        # 【P2】有状态推理：链上已有 system（L1 + 当前自我定义 + L2 快照），审查只需补
        # “可变状态”——即上面的备忘录清单，它每轮都从磁盘重读，才是最准的那一份。
        # 重复注入会把同一段 22585 字符的 system 再追加一份：多付一次 prefill，
        # 而且它永久留在链上，抬高之后每一轮请求的 input。
        # 链为空则先重建再审查：审查自己不能去建链，否则链的根节点会变成“审查提示”。
        if not self.session.ensure_chain("备忘录审查"):
            _auto_log("[备忘录审查] ✗ 会话链不可用且重建失败，跳过本次审查", level=logging.WARNING)
            return

        review_messages = [{"role": "user", "content": review_prompt}]
        add_timestamps(review_messages)  # 统一附加当前时间戳（增量消息）

        _auto_log(f"[备忘录审查] 开始审查备忘录条目（共 {len(entries)} 条）...\n")

        try:
            review_response = self.llm.chat(
                review_messages, TEMPERATURE_NOTE_REVIEW,
                stage=stage_label, timeout=NOTE_REVIEW_API_TIMEOUT,
            )

            # 保存审查阶段的 LLM 响应到 debug log
            self.debug_log.save(review_response, round_num=-1, stage=stage_label, step=0,
                                tool_calls=self.llm.last_tool_calls,
                                reasoning=self.llm.last_reasoning)

            # 【P2】链“失效”也是链断：引擎重启后旧 id 不再被认，首调必然报错。
            # 与 ego_loop 同一处置——重建后重试一次；重建失败才作废本轮。
            if is_llm_error(review_response) and self.llm.get_session_id():
                if self.session.recover_session("备忘录审查请求失败"):
                    _auto_log("[备忘录审查] ℹ 会话已重建，重试本次审查")
                    review_response = self.llm.chat(
                        review_messages, TEMPERATURE_NOTE_REVIEW,
                        stage=stage_label, timeout=NOTE_REVIEW_API_TIMEOUT,
                    )
                    self.debug_log.save(review_response, round_num=-1,
                                        stage=f"{stage_label}-重试", step=0,
                                        tool_calls=self.llm.last_tool_calls,
                                        reasoning=self.llm.last_reasoning)

            # 【P1】错误串不是“无需操作”：LLM 调用失败时返回的是 ERROR_PREFIX 文本，
            # 解析不出任何指令，若继续往下走就会被记成“所有条目均有效”，把引擎故障
            # 伪装成“无事可做”（think 循环 L368 有同一判定，唯独两个审查阶段漏了）
            if is_llm_error(review_response):
                _auto_log(f"[备忘录审查] ✗ LLM 调用失败，本轮审查作废（不计为“无需操作”）: "
                          f"{str(review_response)[:200]}", level=logging.WARNING)
                return

            # 【原生工具】工具通道与文本标签通道是两条独立事件链：模型改用 note_add /
            # note_del 工具时正文为空，动作只在 last_tool_calls 里——必须合并后再执行，
            # 否则这轮审查会被当成“没有动作”静默失效
            review_instructions = merge_tool_calls(parse_instructions(review_response),
                                                  self.llm.last_tool_calls)

            # 【P1】本周期已执行过的 (kind, payload) → 是否成功：回执轮若重复发起同一调用，
            # 要告诉它“已执行过”，否则它会把“未执行”当成“上次失败”而反复重试
            executed = {}

            total_note_del = sum(1 for instr in review_instructions if instr.kind == "NOTE_DEL")
            total_note_add = sum(1 for instr in review_instructions if instr.kind == "NOTE_ADD")
            _auto_log(f"[备忘录审查] 检测到 {total_note_del} 条 NOTE_DEL、{total_note_add} 条 NOTE_ADD 指令，开始执行...")

            # 【R1】去重 → 空载荷过滤 → 优先级排序 → 白名单内执行 → 收集回执，与
            # 主循环 / 自省共用同一实现（此前三处各抄一份，这里少了去重与排序）。
            # 白名单是审查的核心语义：其余指令在此阶段不执行，但来自 function_call 的
            # 调用仍要回执——漏一个 call_id 就在链上留下未匹配的 function_call。
            outcomes = run_instruction_batch(
                self.executor.execute, review_instructions,
                set_context=self.executor.set_context,
                context={"stage": stage_label},
                allow=("NOTE_DEL", "NOTE_ADD"),
                task_name="备忘录审查",
                log_prefix="[备忘录审查]",
                executed=executed,
                log_fn=_auto_log,
            )
            tool_outputs = [o.output_item for o in outcomes if o.output_item]
            success_count = sum(1 for o in outcomes
                                if o.result is not None and o.result.success)
            failed_count = sum(1 for o in outcomes
                               if o.result is not None and not o.result.success)

            # 【原生工具】回传收口：模型走工具通道时正文为空，不回传它就看不到执行结果，
            # 后续对话会自行编造“审查已完成”。多一次轻量请求换取会话链无悬空调用。
            if tool_outputs:
                receipt_response = self.llm.chat(
                    add_timestamps(close_scope_messages("备忘录审查")),
                    TEMPERATURE_NOTE_REVIEW, stage=f"{stage_label}-回执",
                    timeout=NOTE_REVIEW_API_TIMEOUT, tool_outputs=tool_outputs)
                # 【可观测】回执轮的响应同样落盘（step=1 与首次请求区分）
                self.debug_log.save(receipt_response, round_num=-1,
                                    stage=f"{stage_label}-回执", step=1,
                                    tool_calls=self.llm.last_tool_calls,
                                    reasoning=self.llm.last_reasoning)

                # 【P1 收口】一个审查周期只做一次代谢：step=1 若又发起工具调用，不执行、
                # 不再续轮，但必须回执——漏掉 call_id 会在会话链留下未匹配的 function_call，
                # 模型也会以为刚那次删改生效了（连“没做”都没有记录）。
                # 这条回执只能靠再发一次请求投递（function_call_output 必须是下一次请求的
                # input item），因此 step=2 是纯防御路径：模型守约时根本走不到这里。
                if is_llm_error(receipt_response):
                    _auto_log(f"[备忘录审查] ⚠ 回执轮调用失败，模型未确认执行结果: "
                              f"{str(receipt_response)[:120]}", level=logging.WARNING)
                else:
                    close_outputs = deferred_tool_outputs(
                        merge_tool_calls(parse_instructions(receipt_response),
                                         self.llm.last_tool_calls),
                        executed)
                    if close_outputs:
                        names = "、".join(c.get("name", "?") for c in self.llm.last_tool_calls)
                        _auto_log(f"[备忘录审查] ⚠ 回执轮又发起 {len(close_outputs)} 个工具调用"
                                  f"（{names}），本轮不执行，已告知延后到下次审查",
                                  level=logging.WARNING)
                        # 【工具】收口也用 auto：none 会让服务端把工具段从提示里整个去掉，
                        # 与 auto 是两套前缀——本请求接在 auto 链上，用 none 等于把整段上下文
                        # 重算一遍（实测同规模链 unc 可达 2 万 / 近两分钟），而这里只为“让模型
                        # 停手”。收口语义改由 prompt（closed=True 已声明“本轮不再执行”）加
                        # 下方残余调用告警兜底：真再发起也不会被执行，留待下次审查代谢。
                        close_response = self.llm.chat(
                            add_timestamps(close_scope_messages("备忘录审查", closed=True)),
                            TEMPERATURE_NOTE_REVIEW, stage=f"{stage_label}-收口",
                            timeout=NOTE_REVIEW_API_TIMEOUT,
                            tool_outputs=close_outputs, tool_choice="auto")
                        self.debug_log.save(close_response, round_num=-1,
                                            stage=f"{stage_label}-收口", step=2,
                                            tool_calls=self.llm.last_tool_calls,
                                            reasoning=self.llm.last_reasoning)
                        if is_llm_error(close_response):
                            _auto_log("[备忘录审查] ⚠ 收口请求失败，链上可能留下未回传调用",
                                      level=logging.WARNING)
                        elif self.llm.last_tool_calls:
                            # auto 下收口轮仍可能再发起调用：不执行、不续轮，只是把这些
                            # call_id 留在链上（与 step=1 同一处置，下轮审查再代谢）。
                            names = "、".join(c.get("name", "?") for c in self.llm.last_tool_calls)
                            _auto_log(f"[备忘录审查] ⚠ 收口轮又发起 {len(self.llm.last_tool_calls)} 个工具调用"
                                      f"（{names}），已忽略，下轮审查再处理", level=logging.WARNING)

            if success_count > 0:
                _auto_log(f"[备忘录审查] ✓ 共处理 {success_count} 条指令")
            if failed_count > 0:
                _auto_log(f"[备忘录审查] ⚠ 共 {failed_count} 条处理失败", level=logging.WARNING)
            if success_count == 0 and failed_count == 0:
                # 【P2】0 条指令不等于“无需操作”：模型可能只输出一段计划性正文就收工。
                # 只有模型显式给出【无需操作】才是真空转；其余一律 WARNING，
                # 否则这种“只说不做”在日志里永远无声（21:16 那轮就是这样被记成“均有效”）
                body = (review_response or "").strip()
                if "无需操作" in body:
                    _auto_log("[备忘录审查] ✓ 所有备忘录条目均有效，无需操作")
                elif body:
                    _auto_log(f"[备忘录审查] ⚠ 本轮未产生任何操作指令，模型只输出了 {len(body)} 字正文"
                              f"（可能只写了计划、没有执行）: {body[:80]}...", level=logging.WARNING)
                else:
                    _auto_log("[备忘录审查] ⚠ 本轮既无工具调用也无正文，审查未产生任何结果",
                              level=logging.WARNING)

        except Exception as e:
            _auto_log(f"[备忘录审查] ✗ 审查任务执行失败: {e}", level=logging.WARNING)
            _auto_log(traceback.format_exc())

        _auto_log("[备忘录审查] ✓ 审查任务完成\n")
