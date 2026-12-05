"""
统一后台定时调度器（EGO 三层架构：调度层）

以单个 Timer 驱动全部后台定时任务（自对话 / 自省 / 自我定义 / 备忘录到期 / 服务端保活）。
本类只负责“算下次何时”与“到点投递”，**不再执行、不再取锁** —— 执行统一交给
agent.executor.EgoExecutor（单 worker + 四级优先级队列）。

任务注册模型：
- next_run_fn(task): () -> datetime | None   每次重排时重新计算（支持动态事件，如备忘录到期）
- execute_fn:       () -> None               业务回调（在 worker 内、持锁执行）
- priority:         PRIORITY_P2（后台定时）/ PRIORITY_P3（保活）
- dedup:            True = 同名任务已在队列中时不再重复入队（定时任务应当去重）
- cancel_check:     () -> bool               出队复查：返回 True 则丢弃本次执行。
                                             取代旧的 precheck_fn —— 注意语义相反：
                                             precheck_fn 返回 True 表示“要执行”，
                                             cancel_check 返回 True 表示“要丢弃”。
- opportunistic:    True = 走 try_post（队列非空 / worker 忙就当场丢弃，保活用）

执行模型：_tick（Timer 线程）取出所有到期任务 → 逐个投递 → 重排最近事件设定下一个 Timer。
投递逐个 try/except；_schedule_next() 无论如何都会执行 —— 删掉旧的 _run_task 之后，
它是 Timer 链的唯一续接点，一旦跳过，全部定时任务永久停摆且只在日志里留一条堆栈。

停止模型：stop 置禁用标志（防运行中任务结束后复活，沿用既有模式）。
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime

from agent.executor import PRIORITY_P2


def _auto_log(message: str, level: int = logging.INFO):
    logger = logging.getLogger("EgoScheduler")
    logger.log(level, message)


@dataclass
class _Task:
    name: str
    enabled: bool
    next_run_fn: callable  # (task) -> datetime | None
    execute_fn: callable   # () -> None（在 worker 内执行）
    priority: int = PRIORITY_P2
    dedup: bool = True                       # 同名任务在队列里等待时不再入队
    cancel_check: callable = None            # () -> bool；True = 出队时丢弃
    opportunistic: bool = False              # True = try_post（不占队列位）
    last_run: datetime = None  # 最近一次触发时刻（间隔型任务据此计算下次时间）
    next_run: datetime = None  # 最近一次重排计算出的下次执行时间


class EgoScheduler:
    """单 Timer 驱动的统一后台调度器（只排期，不执行）"""

    def __init__(self):
        self._tasks: dict[str, _Task] = {}
        self._timer = None
        self._timer_lock = threading.Lock()
        self._executor = None

    def set_executor(self, executor):
        """注入执行通道（必须在 reschedule() 之前调用，否则首次 _tick 投递找不到它）"""
        self._executor = executor

    # ── 注册与查询 ────────────────────────────────────────────

    def register(self, name: str, enabled: bool, next_run_fn, execute_fn,
                 priority: int = PRIORITY_P2, dedup: bool = True,
                 cancel_check=None, opportunistic: bool = False) -> "_Task":
        """注册一个定时任务（next_run_fn 接收 task 参数）

        cancel_check 是出队复查（True = 丢弃），与旧 precheck_fn 的极性相反；
        若沿用“有活返回 True”的判定函数（如 _note_has_due），必须在外层取反。
        """
        task = _Task(name, enabled, next_run_fn, execute_fn, priority,
                     dedup, cancel_check, opportunistic)
        self._tasks[name] = task
        return task

    def is_enabled(self, name: str) -> bool:
        task = self._tasks.get(name)
        return task is not None and task.enabled

    def get_next_run(self, name: str):
        """下次执行时间（datetime | None），供状态查询"""
        task = self._tasks.get(name)
        return task.next_run if task else None

    # ── 启停与重排 ────────────────────────────────────────────

    def start(self, name: str):
        task = self._tasks.get(name)
        if task is not None:
            task.enabled = True
        self.reschedule()

    def stop(self, name: str):
        task = self._tasks.get(name)
        if task is not None:
            task.enabled = False
        self.reschedule()

    def stop_all(self):
        """统一停用全部任务并取消待触发 Timer（退出/整体停用场景使用）。

        原子地 disable 全部任务 + cancel 待触发 Timer：与逐个 stop() 相比，
        避免因任务名拼写不一致残留启用任务，也不会在退出瞬间由残留 _tick 重排出新 Timer。
        """
        with self._timer_lock:
            for task in self._tasks.values():
                task.enabled = False
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

    def reschedule(self):
        """重算并重排最近事件（配置热更新 / 任务启停后调用）"""
        with self._timer_lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
        self._schedule_next()

    # ── 核心循环 ──────────────────────────────────────────────

    def _schedule_next(self):
        """计算所有启用任务的下次执行时间，取最近者设定单个 Timer

        【修复】无论是否算得下次时间都必须回写 next_run（包括 None）：原实现遇到
        next_run_fn 返回 None（如定点时间被热更新为非法值）或抛异常时直接 continue，
        把上一次的旧 next_run 留在任务上。_tick 的到期判定只看 next_run <= now，
        于是一个已经“没有下次”的任务会被当成永远到期——其余任务每次轮询（如
        备忘录 60s）都会重复执行它一遍，且 get_next_run 对外显示的是过期时间。
        """
        now = datetime.now()
        best = None
        for task in self._tasks.values():
            if not task.enabled:
                # 停用任务同样清空计划时间（否则对外查询仍显示旧时间）
                task.next_run = None
                continue
            try:
                nxt = task.next_run_fn(task)
            except Exception as e:
                _auto_log(f"[定时任务] ✗ 任务 {task.name} 计算下次执行时间失败: {e}",
                          level=logging.WARNING)
                task.next_run = None
                continue
            task.next_run = nxt
            if nxt is None:
                continue
            if best is None or nxt < best:
                best = nxt
        if best is None:
            return
        delay = max(0.0, (best - now).total_seconds())
        with self._timer_lock:
            # 【修复】创建新 Timer 前先取消旧 Timer：否则在并发场景下（主线程 reschedule
            # 与运行中的 _tick 同时调用本方法）旧 Timer 引用被覆盖但未被 cancel，
            # 残留 Timer 到期后仍会触发 _tick，导致任务被重复执行
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(delay, self._tick)
            self._timer.daemon = True
            self._timer.start()

    def _tick(self):
        """Timer 到期：把到期任务逐个投递给执行通道，随后重排

        【必须】每个任务单独 try/except，且 _schedule_next() 无论如何都要执行：
        删掉旧的 _run_task 后，它是 Timer 链的唯一续接点。一次投递异常
        （executor 未注入 / 优先级越界）若让函数提前退出，全部定时任务
        （含保活与 note_due）会永久停摆。
        """
        now = datetime.now()
        due = [t for t in self._tasks.values()
               if t.enabled and t.next_run is not None and t.next_run <= now]
        for task in due:
            task.last_run = now  # 触发时刻记录（间隔型任务从触发时刻起算，与旧语义一致）
            try:
                deliver = self._executor.try_post if task.opportunistic else self._executor.post
                deliver(task.name, task.priority, task.execute_fn,
                        dedup_key=task.name if task.dedup else None,
                        cancel_check=task.cancel_check)
            except Exception as e:             # 投递失败只丢这一条，不影响其它到期任务
                _auto_log(f"[定时任务] ✗ 任务 {task.name} 投递失败: {e}", level=logging.WARNING)
        try:
            self._schedule_next()              # Timer 链的唯一续接点
        except Exception as e:
            _auto_log(f"[定时任务] ✗ 重排失败（调度器将停止）: {e}", level=logging.ERROR)
