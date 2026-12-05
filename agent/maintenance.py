"""
后台内务（Maintenance）子系统（Mixin 文件级解耦）

从 core.py 迁出的 9 个方法，两块职责：
1) 服务端保活探测（server_keepalive）：空闲窗口到期时发一次无状态请求，
   让服务端 KV cache 不因 TTL 被卸载；
2) 执行类备忘录到期触发（note_due）：到期条目注入完整 EGO 循环执行，
   成功才标记 triggered，失败保留给下轮轮询重试。

两块都不是「用户可感知的子系统」：没有命令入口、没有状态查询、不产生回复，
只有调度器注册 + 出队复查 + 持锁执行三件套，故合在同一文件。

【外部状态依赖】本 Mixin 只读、不拥有下列状态（改动这些状态的一方需保持语义）：
  · self._startup_done      —— 生命周期闸门，由 core.__init__ 初始化、启动流程末尾置 True；
                               为 False 时不探测（冷启动/预热会与之并发打同一 slot）
  · self._rebuilding        —— 上下文整理中（context_trim.py），整理途中不探测、不跑备忘录
  · self._last_user_input_ts —— 用户最后发言时刻（context_trim.py 初始化、core 写入）
  · self.session.idle_seconds() / last_activity_ts() / warmup_server() —— session.py
  · self.exec_q.has_pending(P0,P1,P2) —— executor.py，P3 保活让路判定
方法体通过 self 鸭子类型访问 EGOAgent 实例属性，行为零变化。
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta

from agent.llm import is_llm_error
from agent.executor import (PRIORITY_P0, PRIORITY_P1, PRIORITY_P2, PRIORITY_P3)
from config import (
    NOTE_CHECK_INTERVAL,  # 备忘录到期检查轮询间隔（秒）
    SERVER_KEEPALIVE_ENABLED,  # 服务端保活探测总开关
    SERVER_KEEPALIVE_MINUTES,  # 保活窗口（距上次成功调用满 N 分钟探测一次）
    KEEPALIVE_USER_GUARD,  # 用户保护窗（秒）：用户说过话后 N 秒内不插队
    KEEPALIVE_RECHECK_SECONDS,  # 窗口已过期时的复查间隔（秒）
    KEEPALIVE_FAIL_BACKOFF,  # 探测失败后的冷却时长（秒）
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


class MaintenanceMixin:
    """EGO 智能体的后台内务子系统（由 EGOAgent 继承混入）"""

    def _register_maintenance_tasks(self):
        """注册全部后台内务任务（由 EGOAgent.__init__ 调用，必须在 scheduler.reschedule() 之前）"""
        self._register_note_task()
        self._register_keepalive_task()

    # ── 执行类备忘录到期触发（统一调度器任务：note_due） ──────────

    def _register_note_task(self):
        """在统一调度器中注册备忘录到期检查任务（由 _register_maintenance_tasks 调用）

        调度策略：事件精确 + 轮询兜底——下次执行取 min(最近到期条目, now+60s)，
        到期时间更近则提前精确触发，进程外手改 notes.json 也能在轮询兜底内发现。
        出队复查：cancel_check 重新查一次到期条目，无待办则丢弃（不必白占一个执行位）。
        【极性】cancel_check 返回 True = 丢弃，而 _note_has_due() 是“有活 → True”，
        必须取反，否则有活时反被丢弃、没活时反去空跑。
        """
        self.scheduler.register(
            "note_due",
            enabled=True,
            next_run_fn=self._note_due_next_run,
            execute_fn=self._check_due_notes,
            priority=PRIORITY_P2,
            cancel_check=lambda: not self._note_has_due(),   # ← 必须取反
        )

    def _note_has_due(self, task=None):
        """出队复查：是否存在到期条目（无则本次丢弃；读存储失败按无待办处理，下轮轮询重试）

        注意：本方法语义是“有活 → True”，作为 cancel_check 使用时必须取反。
        """
        try:
            return bool(self.note.check_due())
        except Exception:
            return False

    def _note_due_next_run(self, task):
        """备忘录下次检查时间：min(最近到期条目, now + NOTE_CHECK_INTERVAL)（执行时 worker 已持锁）

        钳制规则：候选时间已过（上次运行失败保留未触发、待重试）时按 NOTE_CHECK_INTERVAL
        重试，避免 0 延迟忙轮询。
        """
        from datetime import timedelta
        try:
            due = self.note.check_due()
        except Exception:
            return datetime.now() + timedelta(seconds=NOTE_CHECK_INTERVAL)
        times = []
        for n in due:
            # 【修复】统一走 NoteMemory.parse_trigger_time 容错解析：
            # 手动添加的条目若格式宽松（空格+秒等）也能参与精确调度，
            # 不再因 strptime 抛异常被丢弃而退化为纯轮询
            t = self.note.parse_trigger_time(n.get("trigger_time"))
            if t is not None:
                times.append(t)
        if not times:
            return datetime.now() + timedelta(seconds=NOTE_CHECK_INTERVAL)
        now = datetime.now()
        candidate = min(min(times), now + timedelta(seconds=NOTE_CHECK_INTERVAL))
        # 【修复】钳制过去时间：候选时间已过（重试场景）时按间隔重试，避免 0 延迟忙轮询
        return candidate if candidate > now else now + timedelta(seconds=NOTE_CHECK_INTERVAL)

    def _check_due_notes(self):
        """检查到期条目：到期即在本任务内运行完整 EGO 循环（worker 内、已持锁）

        【设计变更】原实现是“调度器取锁 → 起后台线程 → 线程内轮询等锁 → 运行”，
        现改为在执行通道 worker 内直接串行执行（队列本身就是排队，不需要再等锁）：
        - 运行成功 → 标记 triggered（不再重复触发）
        - 运行失败 / 无有效输出 → 保留未触发状态，由下轮轮询重试
        防重入交给队列：dedup_key="note_due" 保证同名任务不会同时排入两份。
        异常只记日志、不向上抛：抛出去会被 worker 记为任务失败，而下轮轮询本就会重试。
        """
        try:
            due = self.note.check_due()
            if not due:
                return
            _auto_log(f"[备忘录] ⏰ 检测到 {len(due)} 个到期执行类条目: {[n.get('id') for n in due]}")
            if self._run_note_due_cycle(due):
                for n in due:
                    self.note.mark_triggered(n["id"])
                _auto_log(f"[备忘录] ✓ 已标记触发: {[n.get('id') for n in due]}")
            else:
                _auto_log("[备忘录] ⚠ 到期条目 LLM 运行未产出有效输出，保留未触发状态，等待重试",
                          level=logging.WARNING)
        except Exception as e:
            _auto_log(f"[备忘录] ✗ 到期条目运行失败: {e}", level=logging.WARNING)
            logger.debug("备忘录到期运行异常堆栈", exc_info=True)

    def _run_note_due_cycle(self, due_notes: list) -> bool:
        """将到期条目作为 round 0 输入注入，运行完整 EGO 循环（指令可执行、可多轮）

        与用户对话共用 EgoLoopRunner.run：LLM 输出中的 MEMO_RD / NOTE_ADD / NOTE_RD /
        CONTINUE 等指令照常解析执行并按指令语义调度下一轮（含空检索结果回传）。
        """
        prompt = "\n".join(
            f"执行类条目 {n['id']} 已到触发时间："
            f"标题:{n.get('title')} 内容:{n.get('content')}。"
            f"请主动向用户提及并确认执行情况。" for n in due_notes
        )
        _auto_log(f"[备忘录] 🔄 调度 LLM 处理到期条目（共 {len(due_notes)} 条）...")
        state = self.loop.run(user_input=prompt, images=None, start_time=time.time(), stage="note")
        # 前置校验：LLM 调用失败/返回错误直接判定失败，不进入输出定稿（避免污染历史）
        output = state.output_content
        if not output or is_llm_error(output):
            _auto_log(f"[备忘录] ✗ LLM 调用失败或返回错误: {str(output)[:80]}", level=logging.WARNING)
            return False
        output = self.loop.finalize_output(output)
        if output is None:
            _auto_log("[备忘录] ✗ LLM 未产出有效输出", level=logging.WARNING)
            return False
        # 【新增】输出可见性：到期运行结果写入 history（stage=note 标记，
        # 不参与对话计数器/自省统计/会话重建，仅作持久记录）
        self._add_to_history_with_stage("user", prompt, stage="note")
        self._add_to_history_with_stage("assistant", output, stage="note")
        # 【新增】推送 GUI：后台自主运行输出实时显示（回调由 GUI/CLI 挂接，后台线程调用）
        cb = getattr(self, "on_note_output", None)
        if cb:
            try:
                cb(output)
            except Exception as e:
                _auto_log(f"[备忘录] ⚠ 输出推送回调失败: {e}", level=logging.WARNING)
        _auto_log(f"[备忘录] ✓ 到期条目处理完成，输出预览: {output[:100]}")
        return True

    # ── 服务端保活探测（统一调度器任务：server_keepalive） ──────────

    def _register_keepalive_task(self):
        """注册服务端保活探测（滑动窗口：距上次任意成功 LLM 调用满 N 分钟探测一次）

        调度策略：P3 + opportunistic（走 try_post）——保活是纯后台收益，绝不与真实任务
        争位：队列里只要有任务、或 worker 正在执行，就当场丢弃，本次不跑。
        入队前挡一次（try_post），出队时再挡一次（_keepalive_cancel_）。
        """
        # 注：self._startup_done 由 core.__init__ 初始化——它是生命周期闸门，
        # 不属于内务私有状态；本模块只读（见 _keepalive_cancel_）
        self._keepalive_cooldown_until = 0.0   # 失败冷却截止（time.time() 口径）
        self.scheduler.register(
            "server_keepalive",
            enabled=SERVER_KEEPALIVE_ENABLED,
            next_run_fn=self._keepalive_next_run,
            execute_fn=self._execute_keepalive_task,
            priority=PRIORITY_P3,
            opportunistic=True,                    # 队列非空 / worker 忙就丢弃，不占队列位
            dedup=False,                           # try_post 已保证队列里最多一条
            cancel_check=self._keepalive_cancel_,  # 出队复查（True = 丢弃）
        )
        if SERVER_KEEPALIVE_ENABLED:
            _auto_log(f"[信息] ✓ 服务端保活已启用，窗口: {SERVER_KEEPALIVE_MINUTES:g} 分钟")
        else:
            _auto_log("[信息] ℹ 服务端保活未启用（可通过 EGO_SERVER_KEEPALIVE_ENABLED=true 启用）")

    def _keepalive_next_run(self, task):
        """下次探测 = max(上次成功调用 + N, 失败冷却截止)

        基准必须是 session.last_activity_ts()（活动发生的时刻），不能用 task.last_run：
        hook 在探测请求返回后才触发，比任务触发时刻晚一次探测的耗时，用 last_run
        作基准会让到点判定永远差几秒 → 每次保活都要多等一个探测时长。
        窗口已过期则 KEEPALIVE_RECHECK_SECONDS 后复查（失败/被跳过时不忙轮询）。
        """
        now = datetime.now()
        sess = getattr(self, "session", None)        # 注册期 session 尚未创建
        if sess is None:
            return now + timedelta(seconds=SERVER_KEEPALIVE_MINUTES * 60)
        base = max(sess.last_activity_ts() + SERVER_KEEPALIVE_MINUTES * 60,
                   self._keepalive_cooldown_until or 0.0)
        if base > now.timestamp():
            return datetime.fromtimestamp(base)
        return now + timedelta(seconds=KEEPALIVE_RECHECK_SECONDS)

    def _keepalive_cancel_(self) -> bool:
        """出队复查：返回 True 表示本次保活不执行（方法名带下划线后缀，避免与 next_run_fn 混淆）

        五项判定全部是“现在不适合探测”：启动未完成（冷启动/预热仍在跑，探测会并发打
        同一 slot）、正在整理上下文、没有可保的链头、服务端刚活动过、用户刚说过话。
        最后再加一条队列让路：P0~P2 有任何待执行任务就不插队（P3 等到队列排空再探测
        已无意义——窗口会被真实调用刷新，或者服务端已经冷了）。
        本方法抛异常时由 executor._run_job 记 WARNING 并按丢弃处理，与旧 precheck_fn
        的 except → False 行为等价（旧实现静默，新实现留日志）。
        """
        if not self._startup_done:
            return True
        if self._rebuilding:
            return True
        if not self.llm.get_session_id():
            return True         # 无链 = 没有前缀可保，无状态探测只会顶掉 slot
        if self.session.idle_seconds() < SERVER_KEEPALIVE_MINUTES * 60:
            return True
        if time.time() - self._last_user_input_ts < KEEPALIVE_USER_GUARD:
            return True
        return self.exec_q.has_pending(PRIORITY_P0, PRIORITY_P1, PRIORITY_P2)

    def _execute_keepalive_task(self):
        """执行保活探测（已持锁）；失败后冷却 KEEPALIVE_FAIL_BACKOFF 秒，避免服务端故障时反复占锁"""
        if self._rebuilding:
            return
        if time.time() - self._last_user_input_ts < KEEPALIVE_USER_GUARD:
            return          # 排队期间用户已发消息：放弃本次，让位
        if not self.session.warmup_server():
            self._keepalive_cooldown_until = time.time() + KEEPALIVE_FAIL_BACKOFF
