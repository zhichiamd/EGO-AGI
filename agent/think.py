"""
自对话（Think）子系统（Mixin 文件级解耦）

从 think_reflection.py 拆出，分 3 区块：
A 定时自对话调度（注册 / 启停 / 间隔 / 状态）；B 手动执行入口（/think）；
C Think 执行周期。
与 reflection.py 的边界：本文件只做「按 Think 提示词逐条跑一轮 EGO 循环」，
不碰 L2 认知库的审查与增删。方法体通过 self 鸭子类型访问 EGOAgent 实例
属性，行为零变化。
"""

from __future__ import annotations

import logging
import time
import traceback
from datetime import datetime, timedelta

from agent.llm import is_llm_error
from agent.executor import PRIORITY_P2
from config import (
    TEMPERATURE_THINK,
    LOCK_ACQUIRE_TIMEOUT,  # 用户命令/自对话一次性等锁最大秒数
    AUTO_THINK_ENABLED,  # 是否启用定时自对话
    AUTO_THINK_INTERVAL_MINUTES,  # 定时自对话间隔（分钟）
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


def _safe_int_key(key):
    """sys.json 步骤键排序键：无法解析为数字的键排最后（防止用户编辑文件导致任务崩溃）"""
    try:
        return int(key)
    except (ValueError, TypeError):
        return float("inf")


class ThinkMixin:
    """EGO 智能体的自对话子系统（由 EGOAgent 继承混入）"""

    # 【新增】定时自对话任务（统一调度器任务：auto_think）

    def _register_think_task(self):
        """在统一调度器中注册自对话任务（由 EGOAgent.__init__ 调用）"""
        # 自对话任务：间隔型（上次触发 + 间隔）
        self._auto_think_enabled = AUTO_THINK_ENABLED
        self._auto_think_interval = AUTO_THINK_INTERVAL_MINUTES * 60  # 转换为秒
        self.scheduler.register(
            "auto_think",
            enabled=self._auto_think_enabled,
            next_run_fn=self._auto_think_next_run,
            execute_fn=self._execute_auto_think_task,
            priority=PRIORITY_P2,
        )
        if self._auto_think_enabled:
            _auto_log(f"[信息] ✓ 定时自对话已启用，间隔: {AUTO_THINK_INTERVAL_MINUTES} 分钟")
        else:
            _auto_log("[信息] ℹ 定时自对话未启用（可通过 EGO_AUTO_THINK_ENABLED=true 启用）")

    def _auto_think_next_run(self, task):
        """自对话下次执行：上次触发时刻 + 间隔（首次启动为当前 + 间隔；触发即更新，与旧语义一致）"""
        if task.last_run is not None:
            return task.last_run + timedelta(seconds=self._auto_think_interval)
        if task.next_run is not None:
            # 【修复】已排期未到期：保持原计划。否则每次重排（如备忘录 60s 轮询）
            # 都会把未执行过的间隔型任务推迟到 now+interval，导致永远无法触发
            return task.next_run
        return datetime.now() + timedelta(seconds=self._auto_think_interval)

    def _execute_auto_think_task(self):
        """执行自对话任务（业务回调；由执行通道 worker 持锁执行）"""
        _auto_log(f"\n{'='*60}")
        _auto_log(f"[定时任务] ⏰ 触发自对话任务（{datetime.now().strftime('%Y年%m月%d日 %H:%M')}）")
        _auto_log(f"{'='*60}\n")
        self._execute_think_cycle()
        _auto_log("\n[定时任务] ✓ 自对话任务完成\n")

    def stop_auto_think(self):
        """停止自对话任务（统一调度器停用）"""
        # 【修复】同步置位禁用标志：防止运行中任务结束后复活，且允许 start_auto_think 重新启用
        self._auto_think_enabled = False
        self.scheduler.stop("auto_think")
        _auto_log("[系统] 已停止定时自对话任务")

    def start_auto_think(self):
        """启动自对话任务"""
        if self._auto_think_enabled:
            _auto_log("[系统] 定时自对话已在运行中")
            return
        
        self._auto_think_enabled = True
        _auto_log(f"[系统] 启动定时自对话任务，间隔: {self._auto_think_interval}秒")
        self.scheduler.start("auto_think")

    def set_auto_think_interval(self, minutes: int):
        """设置自对话间隔（分钟）"""
        if minutes <= 0:
            _auto_log("[错误] 间隔时间必须大于 0", level=logging.ERROR)
            return
        
        old_interval = self._auto_think_interval
        self._auto_think_interval = minutes * 60
        
        self._auto_think_enabled = True
        
        _auto_log(f"[系统] 自对话间隔已更新: {old_interval}秒 → {self._auto_think_interval}秒 ({minutes}分钟)")
        
        # 重新调度（next_run_fn 读取新间隔，调度器重排最近事件）
        self.scheduler.start("auto_think")

    def get_auto_think_status(self) -> str:
        """获取定时自对话状态文本（/auto-think status 的统一实现，CLI 与 GUI 共用）"""
        enabled = self._auto_think_enabled
        interval_min = self._auto_think_interval // 60
        timer_active = self.scheduler.is_enabled("auto_think")
        
        lines = [
            "[定时任务状态]",
            f"  启用状态: {'✓ 已启用' if enabled else '✗ 已禁用'}",
            f"  定时器运行: {'✓ 运行中' if timer_active else '✗ 未运行'}",
            f"  间隔时间: {interval_min} 分钟",
        ]
        if enabled and timer_active:
            next_run = self.scheduler.get_next_run("auto_think")
            if next_run is not None and next_run > datetime.now():
                next_run_str = next_run.strftime("%Y年%m月%d日 %H:%M:%S")
                lines.append(f"  下次执行: {next_run_str}")
            else:
                lines.append("  下次执行: 正在执行中（或等待锁）")
        return "\n".join(lines)

    def run_think_cycle(self, timeout: float = LOCK_ACQUIRE_TIMEOUT) -> bool:
        """
        /think 命令的统一实现：手动触发一次自对话任务
        
        Args:
            timeout: 锁等待超时（秒）；默认 LOCK_ACQUIRE_TIMEOUT（env 可覆盖）
        
        Returns:
            True 执行成功；False 超时未获取到锁
        """
        if not self._agent_lock.acquire(timeout=timeout):
            return False
        try:
            self._execute_think_cycle()
            return True
        finally:
            self._agent_lock.release()

    def _execute_think_cycle(self):
        """
        执行定时自对话（Think 阶段）

        在与用户进行 N 轮对话后触发

        【重构】每个 Think 步骤改为一次完整 EGO 循环（复用 EgoLoopRunner.run），与用户
        对话同构：所有指令正常执行（含 MEMO_RD/NOTE_RD/WEB_SRCH 检索类、CONTINUE、
        COG_ADD/COG_DEL/NOTE_ADD），检索结果经事件通道回注下一轮继续推理；
        步骤产生的 SAY 输出定稿后经 on_think_output 推送 GUI/CLI 显示。
        """
        think_prompts = self.sys_prompts.get("Think", {})
        if not think_prompts:
            _auto_log("[Think]  无 Think 提示词，跳过")
            return
        
        _auto_log(f"[Think] 触发定时自对话（第 {self.conversation_counter} 轮）\n")
        _auto_log(f"[Think] 开始执行 {len(think_prompts)} 条 Think 提示...")
        
        # 按序号排序执行
        sorted_keys = sorted(think_prompts.keys(), key=_safe_int_key)
        
        for i, key in enumerate(sorted_keys, 1):
            prompt = think_prompts[key]
            _auto_log(f"[Think] [{i}/{len(sorted_keys)}] 执行: {prompt[:50]}{'...' if len(prompt) > 50 else ''}")
            
            try:
                # 【重构】复用完整 EGO 循环：检索类放行 + 结果回注 + 多轮 CONTINUE；
                # 显式传入 TEMPERATURE_THINK，避免被 EgoLoopRunner.run 的 self.llm.temperature
                # （EGO_TEMPERATURE）覆盖，确保 EGO_TEMPERATURE_THINK 配置持续生效
                state = self.loop.run(
                    user_input=prompt,
                    images=None,
                    start_time=time.time(),
                    stage="think",
                    base_temperature_override=TEMPERATURE_THINK,
                    step=i,
                )

                # 【新增】仅展示 SAY 产出的有效输出（与用户对话输出同构）；
                # 无 SAY 时（纯思考/仅执行指令）保持静默，不写历史
                # 【修复】先过滤 LLM 错误串：EgoLoopRunner.run 遇错会覆写 output_content 但
                # 不重置 has_output，若某轮已产出 SAY 后再报错，错误串会被误当有效输出
                # 写入 history（stage=think）并推送界面，故与 note 路径对齐做前置校验
                if is_llm_error(state.output_content):
                    _auto_log("[Think]   ✗ LLM 调用失败或返回错误，跳过本步", level=logging.WARNING)
                    continue
                if not (state.has_output and state.output_content and state.output_content.strip()):
                    _auto_log("[Think]   ℹ 本步未产生 SAY 输出")
                    continue

                output = state.output_content.strip()

                # 【新增】写入历史（stage=think：仅供追溯；会话重建/初始化只注入用户对话
                # （chat）阶段，本条目不再进入模型上下文；客观记忆层按 stage 过滤，
                # 不污染 ChromaDB，也不参与对话计数与自省统计）
                self._add_to_history_with_stage("user", prompt, stage="think")
                self._add_to_history_with_stage("assistant", output, stage="think")

                # 【新增】推送 GUI/CLI：与备忘录到期输出同机制（回调由界面挂接）
                cb = getattr(self, "on_think_output", None)
                if cb:
                    try:
                        cb(output)
                    except Exception as e:
                        _auto_log(f"[Think]   ⚠ 输出推送回调失败: {e}", level=logging.WARNING)

            except Exception as e:
                _auto_log(f"[Think]   ✗ 执行失败: {e}", level=logging.WARNING)
                _auto_log(traceback.format_exc())
                # 继续执行下一条，不中断整个流程
        
        _auto_log("[Think] ✓ 定时自对话完成\n")
