"""
自省（Reflection）子系统（Mixin 文件级解耦）

从 think_reflection.py 拆出，分 3 区块：
A 定点自动自省调度（注册 / 启停 / 时间 / 状态）；B 手动执行入口（/reflect）；
C 自省执行周期与对话触发。
与 think.py 的边界：本文件只做「审查 L2 认知库并增删条目」，不碰 Think 提示词。
方法体通过 self 鸭子类型访问 EGOAgent 实例属性，行为零变化。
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
    TEMPERATURE_REFLECTION,
    REFLECTION_API_TIMEOUT,
    REFLECTION_INTERVAL,  # 自省阶段间隔配置
    REFLECTION_L2_THRESHOLD,  # L2 条目数量阈值
    LOCK_ACQUIRE_TIMEOUT,  # 用户命令/自省一次性等锁最大秒数
    AUTO_REFLECTION_ENABLED,  # 是否启用定点自动自省
    AUTO_REFLECTION_TIME,  # 定点自省时间（格式："HH:MM"）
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


class ReflectionMixin:
    """EGO 智能体的自省子系统（由 EGOAgent 继承混入）"""

    # 【新增】定点自动自省任务（统一调度器任务：auto_reflection）

    def _register_reflection_task(self):
        """在统一调度器中注册定点自省任务（由 EGOAgent.__init__ 调用）"""
        # 定点自省任务：每日定点（下一个 HH:MM）
        self._auto_reflection_enabled = AUTO_REFLECTION_ENABLED
        self._auto_reflection_time = AUTO_REFLECTION_TIME
        self.scheduler.register(
            "auto_reflection",
            enabled=self._auto_reflection_enabled,
            next_run_fn=self._auto_reflection_next_run,
            execute_fn=self._execute_auto_reflection_task,
            priority=PRIORITY_P2,
        )
        if self._auto_reflection_enabled:
            _auto_log(f"[信息] ✓ 定点自动自省已启用，时间: {AUTO_REFLECTION_TIME}")
        else:
            _auto_log("[信息] ℹ 定点自动自省未启用（可通过 EGO_AUTO_REFLECTION_ENABLED=true 启用）")

    def _calculate_next_reflection_time(self):
        """计算下一次自省执行时间"""
        now = datetime.now()
        
        # 解析配置的时间（格式："HH:MM"）
        try:
            hour, minute = map(int, self._auto_reflection_time.split(':'))
        except Exception:
            _auto_log(f"[错误] 无效的自省时间格式: {self._auto_reflection_time}，应为 'HH:MM'", level=logging.ERROR)
            return None
        
        # 创建今天的目标时间
        # 【修复】捕获数值越界（如 env 误配 "99:99"）：replace 会抛 ValueError，此前未捕获导致启动崩溃
        try:
            target_time = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        except ValueError:
            _auto_log(f"[错误] 自省时间数值越界: {self._auto_reflection_time}，小时应为 00-23，分钟应为 00-59", level=logging.ERROR)
            return None
        
        # 如果今天的目标时间已过，则设置为明天
        if target_time <= now:
            from datetime import timedelta
            target_time += timedelta(days=1)
        
        return target_time

    def _auto_reflection_next_run(self, task):
        """自省下次执行：下一个目标定点（今天未到则今天，已过则明天）"""
        return self._calculate_next_reflection_time()

    def _execute_auto_reflection_task(self):
        """执行定点自省任务（业务回调；由执行通道 worker 持锁执行）"""
        _auto_log(f"\n{'='*60}")
        _auto_log(f"[定时任务] ⏰ 触发定点自省任务（{datetime.now().strftime('%Y年%m月%d日 %H:%M')}）")
        _auto_log(f"{'='*60}\n")
        self._execute_reflection_cycle()
        _auto_log("\n[定时任务] ✓ 定点自省任务完成\n")

    def stop_auto_reflection(self):
        """停止定点自省任务（统一调度器停用）"""
        # 【修复】同步置位禁用标志：防止运行中任务结束后复活，且允许 start_auto_reflection 重新启用
        self._auto_reflection_enabled = False
        self.scheduler.stop("auto_reflection")
        _auto_log("[系统] 已停止定点自动自省任务")

    def start_auto_reflection(self):
        """启动定点自省任务"""
        if self._auto_reflection_enabled:
            _auto_log("[系统] 定点自动自省已在运行中")
            return
        
        self._auto_reflection_enabled = True
        _auto_log(f"[系统] 启动定点自动自省任务，时间: {self._auto_reflection_time}")
        self.scheduler.start("auto_reflection")

    def set_auto_reflection_time(self, time_str: str):
        """设置定点自省时间（格式："HH:MM"）"""
        # 验证时间格式
        try:
            hour, minute = map(int, time_str.split(':'))
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                _auto_log("[错误] 时间格式无效，小时应为 0-23，分钟应为 0-59", level=logging.ERROR)
                return
        except Exception:
            _auto_log("[错误] 时间格式无效，应为 'HH:MM' 格式", level=logging.ERROR)
            return
        
        old_time = self._auto_reflection_time
        self._auto_reflection_time = time_str
        
        self._auto_reflection_enabled = True
        
        _auto_log(f"[系统] 定点自省时间已更新: {old_time} → {time_str}")
        
        # 重新调度（next_run_fn 读取新时间，调度器重排最近事件）
        self.scheduler.start("auto_reflection")

    def get_auto_reflect_status(self) -> str:
        """获取定点自省状态文本（/auto-reflect status 的统一实现，CLI 与 GUI 共用）"""
        enabled = self._auto_reflection_enabled
        time_str = self._auto_reflection_time
        timer_active = self.scheduler.is_enabled("auto_reflection")
        
        lines = [
            "[定点自省状态]",
            f"  启用状态: {'✓ 已启用' if enabled else '✗ 已禁用'}",
            f"  定时器运行: {'✓ 运行中' if timer_active else '✗ 未运行'}",
            f"  设定时间: {time_str}",
        ]
        if enabled and timer_active:
            next_run = self.scheduler.get_next_run("auto_reflection")
            if next_run:
                lines.append("  下次执行: " + next_run.strftime("%Y年%m月%d日 %H:%M:%S"))
        return "\n".join(lines)

    def run_reflection_cycle(self, timeout: float = LOCK_ACQUIRE_TIMEOUT) -> bool:
        """
        /reflect 命令的统一实现：手动触发一次自省任务
        
        Args:
            timeout: 锁等待超时（秒）；默认 LOCK_ACQUIRE_TIMEOUT（env 可覆盖）
        
        Returns:
            True 执行成功；False 超时未获取到锁
        """
        if not self._agent_lock.acquire(timeout=timeout):
            return False
        try:
            self._execute_reflection_cycle()
            return True
        finally:
            self._agent_lock.release()

    def _execute_reflection_cycle(self, stage_label: str = "reflection-auto"):
        """
        执行自省任务（统一入口，供定时任务和对话中自省调用）
        
        审查 L2 认知库，找出失效、错误或过时的内容并删除
        
        Args:
            stage_label: debug log 的阶段标签（"reflection-auto" 或 "reflection"）
        """
        entries = self.pm.get_valid_entries()
        
        if not entries:
            _auto_log("[自省] L2 认知库为空，跳过自省")
            return
        
        _auto_log(f"[自省] 当前 L2 认知条目数: {len(entries)}")
        
        # 构建 L2 内容列表
        entries_text = "\n".join([f"{i+1}. [{entry.get('id', 'N/A')}] {entry.get('content', '')}" for i, entry in enumerate(entries)])
        
        reflection_prompt = (
            "【EGO: 按下述要求审查自我核心（L2层）的认知条目，找出其中错误或失效的内容并直接处理。】\n"
            f"当前共有 {len(entries)} 条认知：\n\n{entries_text}\n\n"
            "如果通过整合多条认知产生更高阶的新认知，调用 cog_add 工具添加，content 只填认知正文（不要带条目 ID）；\n"
            "如果发现需要删除的条目，调用 cog_del 工具删除，id 只填条目 ID（如 L2_001）；\n"
            "重要：\n"
            "一、本次审查只允许调用 cog_add 和 cog_del 两个工具，不得调用其它工具。\n"
            # 【收口】与 note-review 同一口径：旧提示词“可以写一段简短文字”给了
            # “交一份自省报告”这个合法终点，模型会写“我决定合并……”而不发工具调用。
            # 自省是每日 23:00 的定点后台任务，空转无人可见，必须把执行钉成唯一出口。
            "二、先审查后执行。审查后如果判定需要增删认知条目，必须调用工具完成操作；不能只计划不执行。\n"
            "三、不要重复条目原文，也不要把工具参数写进正文。\n"
            "四、如果审查后确认没有任何需要增删的内容，不要调用任何工具，只输出一行【无需操作】。\n"
            # 【P1】一次自省只做一次代谢：step=0 是唯一读到全量清单的时刻，此时交齐；
            # step=1 只用于确认结果，再动手就属于基于局部信息操作，必须拦住
            "五、所有增删必须在本次响应的工具调用中一次性交齐；工具执行结果会在下一轮告知你，"
            "拿到结果后不要再调用工具，仍有待办就留到下次自省。\n"
        )
        
        # 【P2】有状态推理：链上已有 system（L1 + 当前自我定义 + L2 快照），自省只需补
        # “可变状态”——即上面的 L2 清单，它每轮都从磁盘重读，才是最准的那一份。
        # 重复注入会把同一段 22585 字符的 system 再追加一份：多付一次 prefill，
        # 而且它永久留在链上，抬高之后每一轮请求的 input。
        # 链为空则先重建再自省：自省自己不能去建链，否则链的根节点会变成“自省提示”。
        if not self.session.ensure_chain("自省"):
            _auto_log("[自省] ✗ 会话链不可用且重建失败，跳过本次自省", level=logging.WARNING)
            return

        reflection_messages = [{"role": "user", "content": reflection_prompt}]
        add_timestamps(reflection_messages)  # 统一附加当前时间戳（增量消息）
        
        _auto_log(f"[自省] 开始审查 L2 内容（共 {len(entries)} 条）...\n")
        
        try:
            reflection_response = self.llm.chat(reflection_messages, TEMPERATURE_REFLECTION, stage=stage_label, timeout=REFLECTION_API_TIMEOUT)
            
            # 保存自省阶段的 LLM 响应到 debug log
            self.debug_log.save(reflection_response, round_num=-1, stage=stage_label, step=0,
                                tool_calls=self.llm.last_tool_calls,
                                reasoning=self.llm.last_reasoning)

            # 【P2】链“失效”也是链断：引擎重启后旧 id 不再被认，首调必然报错。
            # 与 ego_loop 同一处置——重建后重试一次；重建失败才作废本轮。
            if is_llm_error(reflection_response) and self.llm.get_session_id():
                if self.session.recover_session("自省请求失败"):
                    _auto_log("[自省] ℹ 会话已重建，重试本次自省")
                    reflection_response = self.llm.chat(
                        reflection_messages, TEMPERATURE_REFLECTION,
                        stage=stage_label, timeout=REFLECTION_API_TIMEOUT)
                    self.debug_log.save(reflection_response, round_num=-1,
                                        stage=f"{stage_label}-重试", step=0,
                                        tool_calls=self.llm.last_tool_calls,
                                        reasoning=self.llm.last_reasoning)

            # 【P1】错误串不是“无需操作”：LLM 调用失败时返回 ERROR_PREFIX 文本，
            # 解析不出任何指令，若继续往下走就会被记成“所有认知均有效”，把引擎故障
            # 伪装成“无事可做”（think 循环 L368 有同一判定，唯独两个审查阶段漏了）
            if is_llm_error(reflection_response):
                _auto_log(f"[自省] ✗ LLM 调用失败，本轮自省作废（不计为“无需操作”）: "
                          f"{str(reflection_response)[:200]}", level=logging.WARNING)
                return
            
            # 【原生工具】工具通道与文本标签通道是两条独立事件链：模型改用 cog_add /
            # cog_del 工具时正文为空，动作只在 last_tool_calls 里——必须合并后再执行，
            # 否则这轮自省会被当成“没有动作”静默失效
            reflection_instructions = merge_tool_calls(parse_instructions(reflection_response),
                                                       self.llm.last_tool_calls)
            
            # 【P1】本周期已执行过的 (kind, payload) → 是否成功：回执轮若重复发起同一调用，
            # 要告诉它“已执行过”，否则它会把“未执行”当成“上次失败”而反复重试
            executed = {}

            total_cog_del = sum(1 for instr in reflection_instructions if instr.kind == "COG_DEL")
            total_cog_add = sum(1 for instr in reflection_instructions if instr.kind == "COG_ADD")
            _auto_log(f"[自省] 检测到 {total_cog_del} 条 COG_DEL、{total_cog_add} 条 COG_ADD指令，开始执行...")
            
            # 【R1】去重 → 空载荷过滤 → 优先级排序 → 白名单内执行 → 收集回执，与
            # 主循环 / 备忘录审查共用同一实现（此前三处各抄一份，这里少了去重与排序）。
            # 白名单是刻意收紧的：自省只做 L2 代谢，写备忘必须走“何时该记”的判断入口，
            # 不在后台静默发生；但白名单外来自 function_call 的调用仍要回执，
            # 漏一个 call_id 就在链上留下未匹配的 function_call。
            outcomes = run_instruction_batch(
                self.executor.execute, reflection_instructions,
                set_context=self.executor.set_context,
                context={"stage": stage_label},
                allow=("COG_DEL", "COG_ADD"),
                task_name="自省",
                log_prefix="[自省]",
                executed=executed,
                log_fn=_auto_log,
            )
            tool_outputs = [o.output_item for o in outcomes if o.output_item]
            success_count = sum(1 for o in outcomes
                                if o.result is not None and o.result.success)
            failed_count = sum(1 for o in outcomes
                               if o.result is not None and not o.result.success)

            # 【原生工具】回传收口：不回传则模型看不到执行结果，后续会自行编造“已处理”
            if tool_outputs:
                receipt_response = self.llm.chat(
                    add_timestamps(close_scope_messages("自省")),
                    TEMPERATURE_REFLECTION, stage=f"{stage_label}-回执",
                    timeout=REFLECTION_API_TIMEOUT, tool_outputs=tool_outputs)
                # 【可观测】回执轮的响应同样落盘（step=1 与首次请求区分）
                self.debug_log.save(receipt_response, round_num=-1,
                                    stage=f"{stage_label}-回执", step=1,
                                    tool_calls=self.llm.last_tool_calls,
                                    reasoning=self.llm.last_reasoning)

                # 【P1 收口】一次自省只做一次代谢：step=1 若又发起工具调用，不执行、
                # 不再续轮，但必须回执——漏掉 call_id 会在会话链留下未匹配的 function_call，
                # 模型也会以为刚那次增删生效了（连“没做”都没有记录）。
                # step=2 是纯防御路径：模型守约时根本走不到这里。
                if is_llm_error(receipt_response):
                    _auto_log(f"[自省] ⚠ 回执轮调用失败，模型未确认执行结果: "
                              f"{str(receipt_response)[:120]}", level=logging.WARNING)
                else:
                    close_outputs = deferred_tool_outputs(
                        merge_tool_calls(parse_instructions(receipt_response),
                                         self.llm.last_tool_calls),
                        executed)
                    if close_outputs:
                        names = "、".join(c.get("name", "?") for c in self.llm.last_tool_calls)
                        _auto_log(f"[自省] ⚠ 回执轮又发起 {len(close_outputs)} 个工具调用"
                                  f"（{names}），本轮不执行，已告知延后到下次自省",
                                  level=logging.WARNING)
                        # 【工具】收口也用 auto：none 会让服务端把工具段从提示里整个去掉，
                        # 与 auto 是两套前缀——本请求接在 auto 链上，用 none 等于把整段上下文
                        # 重算一遍（实测同规模链 unc 可达 2 万 / 近两分钟），而这里只为“让模型
                        # 停手”。收口语义改由 prompt（closed=True 已声明“不再执行、下轮再见”）
                        # 加下方残余调用告警兜底：真再发起也只是延后到下次自省，不会被执行。
                        close_response = self.llm.chat(
                            add_timestamps(close_scope_messages("自省", closed=True)),
                            TEMPERATURE_REFLECTION, stage=f"{stage_label}-收口",
                            timeout=REFLECTION_API_TIMEOUT,
                            tool_outputs=close_outputs, tool_choice="auto")
                        self.debug_log.save(close_response, round_num=-1,
                                            stage=f"{stage_label}-收口", step=2,
                                            tool_calls=self.llm.last_tool_calls,
                                            reasoning=self.llm.last_reasoning)
                        if is_llm_error(close_response):
                            _auto_log("[自省] ⚠ 收口请求失败，链上可能留下未回传调用",
                                      level=logging.WARNING)
                        elif self.llm.last_tool_calls:
                            # auto 下收口轮仍可能再发起调用：不执行、不续轮，只是把这些
                            # call_id 留在链上（与 step=1 同一处置，下轮自省再代谢）。
                            names = "、".join(c.get("name", "?") for c in self.llm.last_tool_calls)
                            _auto_log(f"[自省] ⚠ 收口轮又发起 {len(self.llm.last_tool_calls)} 个工具调用"
                                      f"（{names}），已忽略，下轮自省再处理", level=logging.WARNING)
            
            if success_count > 0:
                _auto_log(f"[自省] ✓ 共处理 {success_count} 条指令")
            if failed_count > 0:
                _auto_log(f"[自省] ⚠ 共 {failed_count} 条处理失败", level=logging.WARNING)
            if success_count == 0 and failed_count == 0:
                # 【P2】0 条指令不等于“无需操作”：模型可能只输出一段计划性正文就收工。
                # 只有模型显式给出【无需操作】才是真空转；其余一律 WARNING，
                # 否则自省空转在日志里永远无声，只能事后从 L2 条目数反推
                body = (reflection_response or "").strip()
                if "无需操作" in body:
                    _auto_log("[自省] ✓ 所有认知均有效，无需操作")
                elif body:
                    _auto_log(f"[自省] ⚠ 本轮未产生任何操作指令，模型只输出了 {len(body)} 字正文"
                              f"（可能只写了计划、没有执行）: {body[:80]}...", level=logging.WARNING)
                else:
                    _auto_log("[自省] ⚠ 本轮既无工具调用也无正文，自省未产生任何结果",
                              level=logging.WARNING)
                
        except Exception as e:
            _auto_log(f"[自省] ✗ 自省任务执行失败: {e}", level=logging.WARNING)
            _auto_log(traceback.format_exc())
        
        _auto_log("[自省] ✓ 自省任务完成\n")

    def _maybe_trigger_reflection(self) -> None:
        """
        【重构】定期自省调度：满足任一条件即触发
        条件1：每 REFLECTION_INTERVAL 次用户对话自动触发一次
        条件2：L2 认知条目数量超过 REFLECTION_L2_THRESHOLD 阈值（仅首次达到时触发一次）
        """
        
        # 只统计 CHAT 阶段的用户消息（口径与会话重建一致：白名单 CHAT_HISTORY_STAGES）
        chat_user_count = self.hist.count_chat_user_turns()
        
        # 获取当前 L2 条目数量
        current_l2_count = len(self.pm.get_valid_entries())
        
        # 【修复】阈值回落时复位标志，允许未来再次达到阈值时触发
        if current_l2_count < REFLECTION_L2_THRESHOLD:
            self._l2_threshold_reflected = False
        
        # 判断是否触发自省
        should_reflect_by_rounds = chat_user_count > 0 and chat_user_count % REFLECTION_INTERVAL == 0
        # 【修复】阈值触发仅在首次达到时执行一次，避免每轮重复自省
        should_reflect_by_l2_count = (
            current_l2_count >= REFLECTION_L2_THRESHOLD
            and not getattr(self, '_l2_threshold_reflected', False)
        )
        
        should_reflect = should_reflect_by_rounds or should_reflect_by_l2_count
        
        if should_reflect:
            # 【修复】阈值条件参与触发时一律置位标志：原实现仅在"纯阈值"分支置位，
            # 双条件同时命中时标志悬空，阈值条件会在后续每轮持续为真，导致逐轮重复自省
            if should_reflect_by_l2_count:
                self._l2_threshold_reflected = True

            # 记录触发原因
            if should_reflect_by_rounds and should_reflect_by_l2_count:
                _auto_log(f"\n[调度] 已达到 {chat_user_count} 轮对话 且 L2 条目数达到 {current_l2_count} 条，触发自省周期")
            elif should_reflect_by_rounds:
                _auto_log(f"\n[调度] 已达到 {chat_user_count} 轮对话，触发自省周期")
            else:
                _auto_log(f"\n[调度] L2 条目数达到 {current_l2_count} 条（阈值: {REFLECTION_L2_THRESHOLD}），触发自省周期")
            
            # 【执行通道】投递为 P2 后台任务：队列串行保证本次对话任务结束后才执行，
            # 不再起线程自己抢锁；队列本身就是排队，也不需要“等锁超时再重试”的定时器链。
            # 去重键与定时任务（auto_reflection）分开：合并会让本次自省把定时自省顶掉。
            # post 返回 False（去重命中 / 退出中）时复位阈值标志，让下轮对话重新评估
            if not self.exec_q.post("reflection_l2", PRIORITY_P2,
                                    self._execute_reflection_cycle,
                                    dedup_key="reflection_l2"):
                self._l2_threshold_reflected = False
