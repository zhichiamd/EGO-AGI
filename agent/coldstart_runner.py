# -*- coding: utf-8 -*-
"""
冷启动/预热执行（ColdstartRunner）

从 session.py 抽出的「执行层」：按 sys.json 的步骤逐条调用 LLM、解析指令、执行记忆类指令、
把消息对追加进缓存缓冲区。

职责边界：
- 本模块只负责「跑第 i 条」；「是否执行冷启动 / 预热」的决策留在 SessionBootstrap（编排层），不下沉。
- 缓冲区不归本模块：统一通过 cache.append_step() 写入，由 ColdstartCache.save() 落盘。
- 冷启动与预热共用应答处理（解析指令 → 执行 → 取历史内容 → 写缓冲区），
  差异项（提示词来源 / 日志前缀 / 起始偏移 / 超时语义 / messages 组装）由调用方参数化。

设计约束：
- 不持有 SessionBootstrap：llm / pm / executor / debug_log / sys_prompts / cache 全部构造注入。
- logger 沿用 "EGOAgent"：EGO_GUI 初始化期按该名字挂日志透传，启动日志必须继续可见。
- 失败语义不变：单步异常记 WARNING 并中止（冷启动会把进度写成 incomplete 供续传）。
"""

from __future__ import annotations

import logging

from agent.instructions import (
    parse_instructions, strip_instructions, filter_empty_payload,
    get_instruction, merge_tool_calls, tool_output_item,
)
from agent.llm import is_llm_error
from config import TEMPERATURE_COLDSTART, TEMPERATURE_PREHEAT


# 获取 logger 实例（与 core.py 同名，日志归属不变）
logger = logging.getLogger("EGOAgent")


def _auto_log(message: str, level: int = logging.INFO):
    """记录日志（级别由调用方显式指定，默认 INFO）"""
    logger.log(level, message)


def _safe_int_key(key):
    """sys.json 步骤键排序键：无法解析为数字的键排最后（防止用户编辑文件导致启动崩溃）"""
    try:
        return int(key)
    except (ValueError, TypeError):
        return float("inf")


class ColdstartRunner:
    """冷启动与预热阶段的逐条执行（sys.json 驱动的 LLM 步骤）。"""

    def __init__(self, llm, pm, executor, debug_log, sys_prompts, cache):
        """
        Args:
            llm: LMStudioClient（唯一出口：chat）
            pm: PromptManager（system prompt 与 L2 认知）
            executor: InstructionExecutor（记忆类指令执行，带阶段门控）
            debug_log: LLMDebugLogger（原始响应落盘）
            sys_prompts: sys.json 配置（coldstart / Preheat 两段）
            cache: ColdstartCache（缓冲区写入 + incomplete 进度落盘）
        """
        self.llm = llm
        self.pm = pm
        self.executor = executor
        self.debug_log = debug_log
        self.sys_prompts = sys_prompts
        self.cache = cache
        # 预热失败步号（1 基，仅 run_preheat 写入）：编排层据此把 failed_step 编码为
        # 「冷启动步数 + 预热失败步」，供下次启动从该条续跑
        self.last_failed_step: int | None = None

    # ── 冷启动 / 预热 ─────────────────────────────────────────
    def run_coldstart(self, start_from: int = 1, include_system: bool = True) -> bool:
        """
        执行冷启动（支持从任意步骤开始）

        Args:
            start_from: 起始步号（1 基）
            include_system: 第 1 步是否携带 System Prompt。仅“全新建链”时为 True；
                续传路径（链上已有 system prompt）必须传 False，否则同一段 system
                会被注入两次（既多占上下文，又多算一段 prefill）

        Returns:
            bool: 是否全部成功
        """
        coldstart_prompts = self.sys_prompts.get("coldstart", {})
        sorted_keys = sorted(coldstart_prompts.keys(), key=_safe_int_key)

        # 【原生工具】上一步工具调用待回传的回执：本步请求必须带上（每个 call_id 恰好一次）。
        # 冷启动不切 tool_choice（默认 auto）：这不仅是“少一处特殊取值”，也是保缓存的前提——
        # 服务端按 tool_choice 决定是否把工具段渲染进提示，none 下整段不出现，与 auto 是
        # 两套前缀。冷启动写下的 KV 要让首次正式对话（auto）原样接上，就必须同为 auto。
        pending_tool_outputs = []
    
        for i, key in enumerate(sorted_keys, 1):
            # 跳过已完成的步骤
            if i < start_from:
                continue
        
            prompt = coldstart_prompts[key]
            _auto_log(f"[冷启动] [{i}/{len(sorted_keys)}] 执行: {prompt[:50]}{'...' if len(prompt) > 50 else ''}")
        
            try:
                # 【修复】冷启动第一步必须包含 System Prompt，确保模型进入 EGO 状态；
                # 续传路径链上已有 system（复用旧链 / 重放都含），由 include_system=False 关掉
                if i == 1 and include_system:
                    messages = [
                        {"role": "system", "content": self.pm.build_system_prompt()},
                        {"role": "user", "content": prompt}
                    ]
                else:
                    messages = [{"role": "user", "content": prompt}]
            
                response = self.llm.chat(messages, TEMPERATURE_COLDSTART,
                                         stage=f"冷启动 Step {i}",
                                         tool_outputs=pending_tool_outputs or None)
            
                # 【修复】任何 LLM 错误都必须中止本步：原判据是「是错误 且 含"请求超时"」，
                # 于是引擎拒绝（上下文超限）/ 无法连接 / 流式调用失败三种都被当成正常应答——
                # 错误文本会作为 assistant 内容写进缓存缓冲区，本步还打 "✓ 完成"，最终落盘
                # status=complete，下次启动把这段污染当自己的历史复用，缺失步骤也永不补齐
                if is_llm_error(response):
                    _reason = "超时" if "请求超时" in response else "失败"
                    _auto_log(f"[警告] ✗ Step {i} {_reason}: {response[:80]}", level=logging.WARNING)
                    self.cache.save(status="incomplete", failed_step=i, resume_from=start_from)
                    return False
            
                pending_tool_outputs = self._consume_response(
                    response, prompt, stage="coldstart", step=i,
                    tag="[冷启动]", with_failure_message=True,
                )
                _auto_log(f"[冷启动] ✓ Step {i} 完成")
            
            except Exception as e:
                _auto_log(f"[冷启动] ✗ Step {i} 失败: {e}", level=logging.WARNING)
                self.cache.save(status="incomplete", failed_step=i, resume_from=start_from)
                return False
    
        _auto_log("[冷启动] ✓ 冷启动全部完成")
        if pending_tool_outputs:
            # 最后一步产生的回执没有下一步可携带了：实测 LM Studio 容忍未匹配调用，
            # 不回传不影响后续请求，只记一笔便于排查
            _auto_log(f"[警告] 最后一步的 {len(pending_tool_outputs)} 个工具回执未回传",
                      level=logging.WARNING)
        return True

    def run_preheat(self, use_incremental: bool = True, start_from: int = 1) -> bool:
        """
        执行预热阶段的统一方法

        Args:
            use_incremental: True=增量模式（session 已初始化，只发 user 消息）
                            False=完整模式（包含 system prompt，仅用于无链可用的全新构链）
            start_from: 起始条号（1 基）。续传时从上次失败的条目接着跑，
                已成功的条目由调用方按步对齐合并进缓存（见 ColdstartCache.save）

        Returns:
            bool: 是否全部步骤成功。调用方在 False 时不得把缓存收口为 complete，
                否则下次启动会跳过预热，而日志却说“预热完成”
        """
        self.last_failed_step = None
        preheat_prompts = self.sys_prompts.get("Preheat", {})
        if not preheat_prompts:
            _auto_log("[预热] ⚠ 无预热提示词，跳过", level=logging.WARNING)
            return True  # 未配置预热步骤不算失败
    
        if start_from > 1:
            _auto_log(f"[预热] 从第 {start_from} 条续跑（前 {start_from - 1} 条已完成）\n")
        else:
            _auto_log(f"[预热] 开始执行 {len(preheat_prompts)} 条预热提示...\n")
    
        sorted_keys = sorted(preheat_prompts.keys(), key=_safe_int_key)
    
        # 【原生工具】预热同理：回执落到下一条提示上（预热参与会话链，不能留下未匹配的调用）
        pending_tool_outputs = []
        all_ok = True

        for i, key in enumerate(sorted_keys, 1):
            # 跳过已完成的条目（续传：链上已有前 start_from-1 条的问答）
            if i < start_from:
                continue
            prompt = preheat_prompts[key]
            _auto_log(f"[预热] [{i}/{len(sorted_keys)}] 执行: {prompt[:50]}{'...' if len(prompt) > 50 else ''}")
        
            try:
                if use_incremental:
                    messages = [{"role": "user", "content": prompt}]
                    _auto_log(f"[信息] ✓ 预热第 {i} 轮：发送增量消息（复用 KV cache）")
                else:
                    messages = [
                        {"role": "system", "content": self.pm.build_system_prompt()},
                        {"role": "user", "content": prompt}
                    ]
            
                response = self.llm.chat(messages, TEMPERATURE_PREHEAT,
                                         stage=f"预热 Step {i}",
                                         tool_outputs=pending_tool_outputs or None)

                # 【修复】LLM 层错误不得进 _consume_response：否则错误文本会被当成
                # assistant 内容写进缓存缓冲区，本步还打 ✓；服务不可用/上下文超限时
                # 后续步骤必然同样失败，立即中止，不必逐条空等超时
                if is_llm_error(response):
                    all_ok = False
                    self.last_failed_step = i
                    _auto_log(f"[预热]   ✗ Step {i} 失败: {str(response)[:80]}",
                              level=logging.WARNING)
                    break

                pending_tool_outputs = self._consume_response(
                    response, prompt, stage="preheat", step=i, tag="[预热]"
                )
            except Exception as e:
                all_ok = False
                self.last_failed_step = i
                _auto_log(f"[预热]   ✗ 执行失败: {e}", level=logging.WARNING)
    
        if all_ok:
            _auto_log("[预热] ✓ 预热完成")
        else:
            _auto_log("[预热] ⚠ 预热未全部完成（详见上方告警）", level=logging.WARNING)
        if pending_tool_outputs:
            _auto_log(f"[警告] 最后一步的 {len(pending_tool_outputs)} 个工具回执未回传",
                      level=logging.WARNING)
        return all_ok

    # ── 单步应答处理（冷启动/预热共用）─────────────────────────
    def _consume_response(self, response: str, prompt: str, *, stage: str, step: int,
                          tag: str, with_failure_message: bool = False) -> list:
        """解析单步应答：落 debug → 执行其余指令 → 写入缓存缓冲区

        Args:
            response: LLM 原始响应
            prompt: 本步提示词（与应答构成写入缓存的消息对）
            stage: "coldstart" / "preheat"（debug 归档名 + 执行上下文 + 缓冲区归属）
            step: 步骤号（1 基）
            tag: 日志前缀（"[冷启动]" / "[预热]"），保证两条路径日志逐字一致
            with_failure_message: 指令失败时是否附带 result.message（冷启动记录、预热不记录；
                属既有差异，保留以免改变线上日志文本）

        Returns:
            本步工具调用产生的 function_call_output 列表（由调用方在下一步随请求回传）。
            工具化后模型可能整步只调工具、不写正文，动作全部走这一路。
        """
        # 保存 debug log
        self.debug_log.save(response, round_num=-1, stage=stage, step=step,
                            tool_calls=self.llm.last_tool_calls,
                            reasoning=self.llm.last_reasoning)

        # 解析指令（文本标签通道）
        instructions = parse_instructions(response)

        # 【原生工具】工具通道：模型走 function_call 时正文为空，动作只在 last_tool_calls 里。
        # 合并到同一套执行流程，否则这一步的动作会被静默丢弃
        tool_calls = list(self.llm.last_tool_calls or [])
        if tool_calls:
            _auto_log(f"{tag}   本步原生工具调用 {len(tool_calls)} 个: "
                      f"{', '.join(c.get('name', '?') for c in tool_calls)}")
            instructions = merge_tool_calls(instructions, tool_calls)

        # 【修复】提取 SAY 内容用于历史记录，而非保存原始响应
        history_content = response
        for instr in instructions:
            # 【注册表驱动】输出指令（SAY，注册表 output 属性）的 payload 作为历史内容
            _out_spec = get_instruction(instr.kind)
            if _out_spec is not None and _out_spec.output:
                # 【D3】payload 只剥离、不执行：文本标签执行路径已移除，对 payload 再解析一遍
                # 只可能得到 SAY / CONTINUE / THINK（executable 均为 False），原来的嵌套执行
                # 分支恒不可达，已删。剥离这一步必须保留——否则旧标签字面量会写进缓存历史，
                # 反过来向模型示范已废弃的写法。
                history_content = strip_instructions(instr.payload).strip()
                break
        else:
            # 没有 SAY 指令时，使用 strip 后的内容
            history_content = strip_instructions(response).strip()

        # 【调整】冷启动/预热内容只写 coldstart_cache.json，不写 history.json
        # 【原生工具】本步只调了工具、没写正文时，记一句可读摘要：空内容会让续传历史上的
        # 消息对失真（模型无从知道当时做过什么）
        if tool_calls and not history_content:
            history_content = "（工具调用：" + "、".join(
                c.get("name", "?") for c in tool_calls) + "）"
        self.cache.append_step(stage, prompt, history_content)

        # 执行非 SAY 指令（空载荷指令整条跳过）
        pending_outputs = []
        for instr in filter_empty_payload(instructions):
            # 【P4】"不需要执行"与"不认识"必须分开：
            # - 非执行型（SAY/THINK/CONTINUE）：无 call_id，跳过即可；
            # - 未注册（spec is None，即 tool_call_to_instruction 对非法工具名造的
            #   TOOL:<name>）：若也在这里 continue，该 call_id 就永远没有
            #   function_call_output，会话链上留下未匹配的调用（LM Studio 容忍，
            #   换后端直接报错）。交给 execute 返回"未知指令"失败并回执。
            spec = get_instruction(instr.kind)
            if spec is not None and not spec.executable:
                continue

            self.executor.set_context({"stage": stage, "step": step})

            result = self.executor.execute(instr)
            # 【原生工具】每个 call_id 恰好一条回执（成功/失败/阶段跳过都登记），
            # 否则会话链里会留下未匹配的调用
            output_item = tool_output_item(instr, result)
            if output_item is not None:
                pending_outputs.append(output_item)
                _auto_log(f"{tag}   → 工具回执已登记: {instr.kind}")
            if result.skipped:
                continue  # 阶段门控：检索类指令本阶段不执行，静默跳过
            if result.success:
                _auto_log(f"{tag}   ✓ 执行指令: {instr.kind}")
            else:
                detail = f" - {result.message}" if with_failure_message else ""
                _auto_log(f"{tag}   ✗ 指令执行失败: {instr.kind}{detail}", level=logging.WARNING)

        return pending_outputs
