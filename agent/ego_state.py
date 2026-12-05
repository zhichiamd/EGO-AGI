"""
EGO 自我对话循环的跨轮运行状态

纯数据结构：只描述状态字段，不含任何业务逻辑，也不依赖 agent 包内其它模块
（供 core.py 与后续拆分出的循环模块共用）。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class _EgoLoopState:
    """
    【重构】EGO 自我对话循环运行状态（跨轮累积）
    """
    output_content: str = ""
    has_output: bool = False
    recall_count: int = 0
    continue_count: int = 0
    consecutive_similar_count: int = 0
    round_num: int = 0
    ego_log: list = field(default_factory=list)
    recent_responses: list = field(default_factory=list)
    # 【原生工具】待下一轮回传的 function_call_output 列表。
    # 每个 call_id 必须恰好回传一次：漏传会在会话链里留下未匹配的 function_call
    pending_tool_outputs: list = field(default_factory=list)
    # 【检索预算】预算已用尽：置位后拒绝任何新的检索指令（只回一条“预算用尽”结果），
    # 但已产生的工具回执仍会正常回传——否则一轮内发起的十几个检索会在会话链里
    # 留下同等数量的悬空 function_call
    recall_budget_exhausted: bool = False


@dataclass
class _RoundControl:
    """
    【重构】单轮指令执行后产出的控制信号
    """
    should_continue: bool = False
    round_recall_count: int = 0
