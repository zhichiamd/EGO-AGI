"""
统一 LLM 执行通道：单 worker + 四级优先级队列

入队边界约定：只有三类允许入队——
  1. 用户可见入口（process_input / tools.execute）；
  2. 定时任务到期（scheduler._tick）；
  3. 在任务内部触发、但必须等本任务结束后才跑的后台任务
     （对话收尾的 think_after_chat、阈值触发的 reflection_l2）。
实现方法与 llm.chat 一律不入队，否则 worker 会自己等自己（必然死锁）。

优先级：
  P0 用户消息 → P1 用户手动命令 → P2 后台定时 → P3 保活
  级号由触发源决定，不由任务身份决定；同级按入队序号 FIFO。
  P3 走 try_post：队列非空或 worker 忙就当场丢弃，不占队列位。

任务原子性：一个任务 = 1~N 次链式 llm.chat，共用单一链头
（llm._previous_response_id）。worker 单线程串行，任务之间不交错 ——
这不是性能取舍，而是正确性要求（插入会让链头被接管、待回传的 call_id 落到错误链）。
"""

from __future__ import annotations

import logging
import queue
import threading
from concurrent.futures import Future

PRIORITY_P0, PRIORITY_P1, PRIORITY_P2, PRIORITY_P3 = 0, 1, 2, 3

_CANCELLED = object()          # 出队复查判定丢弃时的结果哨兵


def _log(message: str, level: int = logging.INFO) -> None:
    logging.getLogger("EgoExecutor").log(level, message)


class _Job:
    """队列任务。用普通类而非 dataclass：字段少，且 cancelled 需要可变。"""

    def __init__(self, name, priority, seq, fn, future, cancel_check):
        self.name = name
        self.priority = priority
        self.seq = seq
        self.fn = fn
        self.future = future
        self.queued = threading.Event()   # 出队处理时 set（含被丢弃）：run() 等它的第一段
        self.cancel_check = cancel_check
        self.cancelled = False            # 排队超时 / 退出清队列时置位
        self.dedup_key = None             # 仅后台定时任务（P2），由 _enqueue 回填


class EgoExecutor:
    """单 worker 串行执行器（实例名统一叫 `exec_q`，避免与 InstructionExecutor 的
    `self.executor` 冲突）"""

    def __init__(self, agent, lock):
        self._agent = agent
        self._lock = lock                      # 与 EGOAgent._agent_lock 同一个 RLock
        self._q = queue.PriorityQueue()
        self._seq = 0
        self._seq_lock = threading.Lock()
        self._pending = {}                     # dedup_key -> _Job（仅去重类型的定时任务）
        # RLock：try_post 需在持锁状态下调 _enqueue，否则「查空 → 入队」之间会被插队
        self._pending_lock = threading.RLock()
        self._queued_count = [0, 0, 0, 0]      # 各级待执行数（has_pending / try_post 的唯一数据源）
        self._stopping = False
        self._worker = None
        self._current = None                   # (name, priority)：供 /status 展示，且被 try_post 用作“worker 忙”判定

    def start(self):
        self._worker = threading.Thread(target=self._loop, name="EgoExecutor", daemon=True)
        self._worker.start()

    # ── 提交 ──────────────────────────────────────────────

    def post(self, name, priority, fn, *, dedup_key=None, cancel_check=None):
        """只入队不等待（P2 定时任务用）。去重命中 / 已停止则返回 False。"""
        return self._enqueue(name, priority, fn, dedup_key, cancel_check) is not None

    def try_post(self, name, priority, fn, *, dedup_key=None, cancel_check=None):
        """机会性投递（P3 保活用）：队列非空或 worker 忙就**当场丢弃**，不排队。

        保活没有产出，等到队列排空再执行已无意义（窗口会被真实调用刷新，或服务端
        已经冷了）。所以它不占队列位。判定与入队同持 _pending_lock：_loop 在同一把
        锁内置/清 _current，避免「刚查完是空的、worker 正好换手」导致 P3 被排进队列。
        """
        with self._pending_lock:
            if self._current is not None or any(self._queued_count):
                return False
            return self._enqueue(name, priority, fn, dedup_key, cancel_check) is not None

    def _enqueue(self, name, priority, fn, dedup_key, cancel_check):
        """构造并入队；返回 _Job（去重命中 / 已停止 返回 None）

        dedup 检查、_pending 登记、_queued_count 自增必须同处一把锁内：
        否则两个定时器同时投递同名任务会双双通过检查，队列里堆出两份。
        """
        if not 0 <= priority <= PRIORITY_P3:
            # 越级号会直接 IndexError 在 _queued_count 上，而且发生在持锁区内（难排查）
            raise ValueError(f"[队列] 非法优先级: {priority}")
        with self._seq_lock:
            self._seq += 1
            seq = self._seq
        job = _Job(name, priority, seq, fn, Future(), cancel_check)
        job.dedup_key = dedup_key
        with self._pending_lock:
            if self._stopping:                 # stop() 之后不再接受新任务
                return None
            if dedup_key is not None:
                if dedup_key in self._pending:
                    return None                # 同名任务已在排队
                self._pending[dedup_key] = job
            self._queued_count[priority] += 1
            # put 也放在锁内：与 stop() 的“置 _stopping + 清计数 + 清队列”互斥，
            # 否则会留下“任务在队列里、计数已归零”的残留项
            self._q.put((priority, seq, job))
        return job

    def run(self, name, priority, fn, *, dedup_key=None, cancel_check=None,
            queue_timeout=None):
        """入队并等待。Returns (started, result)。

        queue_timeout 只约束“出队前”的排队时间，None 表示无限等。
        排队超时、去重命中、退出清队列（future 为 _CANCELLED）三种情况统一归一化为
        (False, None)——否则 _CANCELLED 哨兵对象会顺着返回值漏到界面上。
        """
        job = self._enqueue(name, priority, fn, dedup_key, cancel_check)
        if job is None:                        # 去重命中 / 已停止
            return False, None
        try:
            if not job.queued.wait(queue_timeout):
                self._withdraw(job)            # 排队超时：标记 cancelled，由 worker 跳过
                return False, None
            result = job.future.result()
        except BaseException:
            # Ctrl+C / SystemExit 落在提交方线程：worker 并不知道，必须显式撤销，
            # 否则“用户按了中断”与“后台又跑一遍”同时成立
            self._withdraw(job)
            raise
        return (False, None) if result is _CANCELLED else (True, result)

    def _withdraw(self, job):
        """排队超时：只打标记，不摘队列（worker 取出时跳过并回收计数）"""
        job.cancelled = True

    def _forget(self, job):
        """出队即释放 dedup 键

        必须在 cancel 判定之前调：否则被丢弃的定时任务会永久占着键，
        同名任务此后再也入不了队。
        """
        if job.dedup_key is None:
            return
        with self._pending_lock:
            if self._pending.get(job.dedup_key) is job:
                del self._pending[job.dedup_key]

    def join(self, timeout=None):
        """等 worker 退出（带 timeout：长任务可能要等满）"""
        if self._worker is not None:
            self._worker.join(timeout)

    # ── 执行 ──────────────────────────────────────────────

    def _loop(self):
        """worker 主循环：取任务 → 执行 → 循环

        【兜底】任务侧抛 BaseException（SystemExit / KeyboardInterrupt 从内部冒出）
        也不许带走 worker：worker 一死，队列再无人消费，`run(queue_timeout=None)` 的
        调用方（P0 用户消息）会永久挂起且没有任何日志。捕获后回填、继续下一条。
        """
        while True:
            try:
                priority, seq, job = self._q.get()
            except Exception as e:             # 队列本身不应抛：记一次继续
                _log(f"[队列] 取任务异常: {e}", level=logging.ERROR)
                continue
            if job is None:                    # 哨兵
                return
            try:
                self._run_job(job)
            except BaseException as e:
                _log(f"[队列] 任务 {job.name} 抛出 BaseException，worker 继续: {e}",
                     level=logging.ERROR)
                # 【必须先 set queued】调用方可能还阻塞在 queued.wait()（run() 第一段），
                # 只 set_exception 的话它永远走不到 future.result()，P0 照样永久挂起
                job.queued.set()
                if not job.future.done():
                    job.future.set_exception(e)

    def _run_job(self, job):
        self._forget(job)
        with self._pending_lock:
            if self._queued_count[job.priority] > 0:   # stop() 可能已清零
                self._queued_count[job.priority] -= 1
            # 在本锁内置位：与 try_post 的「空闲」判定互斥，否则「计数已减、
            # _current 还没置」的空档会被 P3 钻进来，排到本任务后面等着
            self._current = (job.name, job.priority)
        try:
            if job.cancelled:                  # 排队超时 / 退出清队列：不执行
                job.queued.set()
                job.future.set_result(_CANCELLED)
                return
            if job.cancel_check is not None:
                try:
                    if job.cancel_check():
                        job.queued.set()
                        job.future.set_result(_CANCELLED)
                        return
                except Exception as e:
                    _log(f"[队列] 任务 {job.name} 出队复查失败，按丢弃处理: {e}",
                         level=logging.WARNING)
                    job.queued.set()
                    job.future.set_result(_CANCELLED)
                    return
            # 【二次确认】cancel_check 可能耗时数百 ms（note_due 会真去读存储），
            # 这期间调用方可能已排队超时并置 cancelled。紧贴执行前再查一次，
            # 把「报超时却照常执行」的窗口压到最小（不能消除）
            if job.cancelled:
                job.queued.set()
                job.future.set_result(_CANCELLED)
                return
            job.queued.set()
            with self._lock:                   # RLock：内部 acquire 重入为 no-op
                result = job.fn()
            job.future.set_result(result)
        except Exception as e:
            if not job.future.done():
                job.future.set_exception(e)
        finally:
            with self._pending_lock:           # 任何 return / 异常都走这里，_current 必清空
                self._current = None

    def has_pending(self, *priorities):
        """队列中是否存在任一指定级的待执行任务（保活让路判定用）

        调用形式：has_pending(PRIORITY_P0, PRIORITY_P1, PRIORITY_P2)；不传参表示任一级。
        必须用计数器判定，不能查 _pending：_pending 只登记去重的后台任务，
        P0/P1 不入 _pending，查它会永远读不到“用户消息在排队”。
        """
        with self._pending_lock:
            if not priorities:
                return any(self._queued_count)
            return any(self._queued_count[p] > 0 for p in priorities)

    def stop(self, purge=True):
        # _stopping 必须在锁内置位：与 _enqueue 的检查互斥，避免“判定未停 → 放完任务 →
        # 队列已被 purge 清空”的残留；清计数也同锁，保证 has_pending 立即归零
        with self._pending_lock:
            if self._stopping:                 # 幂等：重复调用不再放第二枚哨兵
                return                         # （PriorityQueue 比较同键元组会撞上 None<None）
            self._stopping = True
            if purge:
                self._pending.clear()
                self._queued_count = [0, 0, 0, 0]
        if purge:
            while True:
                try:
                    _, _, job = self._q.get_nowait()
                except queue.Empty:
                    break
                if job is not None:
                    job.queued.set()
                    job.future.set_result(_CANCELLED)
        self._q.put((99, 1 << 62, None))   # 哨兵：优先级必须劣于任何真实任务，仅用于唤醒 worker
