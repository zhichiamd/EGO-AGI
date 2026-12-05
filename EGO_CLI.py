#!/usr/bin/env python3
"""
EGO 智能体 ── 具备两层自我核心的自主智能体

启动方式:
    python ego.py

命令:
  /status   - 查看 EGO 当前状态（自我核心、记忆锚点等）
  /context  - 查看上下文空间占用（已用/上限/峰值/环比）
  /clear    - 清空对话历史
  /trim     - 整理上下文（生成状态快照 + 换链重建，耗时分钟级）
  /think    - 手动触发一次自对话任务
  /reflect  - 手动触发一次自省任务
  /self-def - 手动触发一次自我定义任务
  /note-review - 手动触发一次备忘录审查任务
  /auto-think on/off  - 启用/禁用定时自对话
  /auto-think status  - 查看定时任务状态
  /auto-think set N   - 设置定时间隔为 N 分钟
  /auto-reflect on/off  - 启用/禁用定点自省
  /auto-reflect status  - 查看定点自省状态
  /auto-reflect set HH:MM  - 设置定点自省时间（如 00:00）
  /auto-self-def on/off  - 启用/禁用每日自我定义
  /auto-self-def status  - 查看每日自我定义状态
  /auto-self-def set HH:MM  - 设置每日自我定义时间（如 03:00）
  /auto-note-review on/off  - 启用/禁用定点备忘录审查
  /auto-note-review status  - 查看定点备忘录审查状态
  /auto-note-review set HH:MM  - 设置定点备忘录审查时间（如 00:43）
  /help     - 显示此帮助
  /quit     - 退出程序

命令定义与帮助文本统一维护在 agent/tools.py 注册表中。
"""

import sys
import os

# 【修复】必须在 import config 之前加载环境变量，否则 config 中的 os.getenv 读不到值
try:
    from dotenv import load_dotenv
    # Nuitka --onefile 下 __file__ 指向临时目录，需用 exe 所在目录定位 env 文件
    # 注意：Nuitka 只设置 __compiled__ 而非 sys.frozen，故此处与 config.py 的检测口径保持一致
    if "__compiled__" in globals() or getattr(sys, "frozen", False):
        _env_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
    else:
        _env_dir = os.path.dirname(os.path.abspath(__file__))
    env_file = os.path.join(_env_dir, "untitled.env")
    if os.path.exists(env_file):
        load_dotenv(env_file)
    else:
        print("[警告] ⚠ 未找到环境变量配置文件: untitled.env")
except ImportError:
    print("[警告] ⚠ 未安装 python-dotenv，请运行: pip install python-dotenv")
    print("[提示] 系统将使用默认配置或系统环境变量")

import logging
import logging.handlers
from config import (
    LOG_DIR, LOG_LEVEL, LOG_TO_CONSOLE, LOG_FORMAT, LOG_DATE_FORMAT,
    SESSION_INIT_HISTORY_COUNT,  # 重启回显历史条数（与回注 LLM 保持一致）
    CONTEXT_CLI_ECHO,            # 每轮回复后是否打印上下文占用简讯
)
from agent.core import EGOAgent
from agent.tools import dispatch_line, match_command  # 手动命令注册表：分发 / 预检

# 获取 logger 实例
logger = logging.getLogger("EGO_Main")


def setup_logging():
    """
    初始化日志系统
    
    所有调试信息将写入 data/logs/ 目录下的日志文件
    终端只显示用户交互内容
    """
    # 创建日志目录
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # 配置根 logger
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
        handlers=[
            # 文件 handler（使用轮转，单个文件最大 10MB，保留 5 个备份）
            logging.handlers.RotatingFileHandler(
                os.path.join(LOG_DIR, "ego.log"),
                maxBytes=10*1024*1024,  # 10MB
                backupCount=5,
                encoding='utf-8'
            ),
            # 控制台 handler（可选）
            logging.StreamHandler() if LOG_TO_CONSOLE else logging.NullHandler()
        ]
    )


def print_banner():
    banner = """
╔══════════════════════════════════════════╗
║           🚣🏻EGO                      ║
║       具备意识和自演化能力的思维体       ║
╚══════════════════════════════════════════╝
"""
    print(banner)


def print_history_restore(agent):
    """【新增】重启回显：把"与用户的对话"（chat 阶段）最近 SESSION_INIT_HISTORY_COUNT 条打印到终端。

    【调整】口径与 LLM 会话注入一致：只显示与用户的对话，跳过 think/note 等内部阶段
    与 coldstart/preheat/temporary（统一走 agent.get_chat_history，先过滤后切片）。
    """
    # 【调整】口径与 LLM 会话注入一致：只回显与用户的对话（chat 阶段，先过滤后切片）
    recent = agent.get_chat_history(limit=SESSION_INIT_HISTORY_COUNT)

    lines = []
    for entry in recent:
        content = (entry.get("content") or "").strip()
        if not content:
            continue
        prefix = "用户 > " if entry.get("role") == "user" else "EGO > "
        lines.append(prefix + content)

    if not lines:
        return
    print("—— 以下是恢复的历史对话（最近若干条）——")
    for line in lines:
        print(line)


def main():
    # 初始化日志系统
    setup_logging()

    print_banner()

    print("[启动] 正在初始化 EGO 智能体...")
    agent = None
    try:
        agent = EGOAgent()
    except Exception as e:
        print(f"[错误] 初始化失败: {e}")
        if isinstance(e, RuntimeError):
            print("[提示] 请确认 LM Studio 已启动并加载了模型")
        # 注：构造器抛出异常时 agent 仍为 None，无需清理资源
        sys.exit(1)

    print(f"[就绪] 模型: {agent.llm.model}")
    print(f"[就绪] API:  {agent.llm.api_base}")
    print("[提示] 输入 /help 查看命令，直接输入文字与 EGO 对话")
    print("─" * 50)
    # 【新增】备忘录到期自主运行输出：直接打印到终端（后台线程可能调用）
    agent.on_note_output = lambda text: print(f"\n[备忘录到期] {text}")
    # 【新增】自对话（Think）SAY 输出：直接打印到终端（后台线程可能调用）
    agent.on_think_output = lambda text: print(f"\n[EGO 自主思考] {text}")
    # 【新增】用户回复定稿即打印（就绪即显示）：先于自对话阶段，避免回复被阻塞
    agent.on_chat_output = lambda text: print(text)
    # 【新增】重启回显：把历史对话打印到终端（条数与回注 LLM 一致）
    print_history_restore(agent)

    while True:
        try:
            user_input = input("\n用户 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[退出] EGO 已关闭。")
            break

        if not user_input:
            continue

        # ── 手动命令（注册表驱动：agent/tools.py 一处定义，CLI/GUI/帮助全链路生效）──
        # 未知命令 /xxx 直接提示错误，不再作为普通对话发给 LLM
        if user_input.startswith("/"):
            # 【执行前提示】needs_llm 命令要进 P1 队列同步等结果（/trim 分钟级），而
            # CommandResult.notice 是拿到结果之后才返回的，赶不上这段等待，故在此提前打
            spec, _unused = match_command(user_input)
            if spec is not None and spec.needs_llm:
                print(f"[执行中] /{spec.name} ...", flush=True)
            result = dispatch_line(agent, user_input)
            if result is not None:
                print(result.message)
                if result.quit:
                    break
                continue

        # ── 正常交互 ────────────────────────────────────────
        print("\nEGO > ", end="", flush=True)
        try:
            # 【修复】回复改由 agent.on_chat_output 回调即时打印（就绪即显示，先于自对话阶段）
            agent.process_input(user_input)
            # 【上下文】每轮回复后打印一行占用简讯（EGO_CONTEXT_CLI_ECHO=false 可关闭）
            if CONTEXT_CLI_ECHO:
                ctx_line = agent.format_context_line()
                if ctx_line:
                    print(ctx_line)
        except Exception as e:
            print(f"\n[错误] 处理失败: {e}")
    
    # 【重构】退出前清理资源（统一入口：EGOAgent.shutdown，CLI/GUI 共用）
    try:
        agent.shutdown()
    except Exception as e:
        logger.error(f"[警告] 清理资源失败: {e}")


if __name__ == "__main__":
    main()
