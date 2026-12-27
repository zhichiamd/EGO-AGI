"""
ChromaDB 记忆管理模块

使用 ChromaDB 作为向量数据库，OpenAI 兼容接口（默认 LM Studio）的 BGE-M3 做向量化，FLM 做摘要。

记忆类型：
- 会话记录：用户与系统的全部对话记录

MEMO_RD 检索时查询会话记录，返回结果。

依赖：
    pip install chromadb requests
"""

import math
import re
import threading
import time
import uuid
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests
from datetime import datetime

import chromadb
from chromadb import Documents, Embeddings
from chromadb.api.types import EmbeddingFunction

from config import (
    CHROMA_PERSIST_DIR,
    EMBED_API_BASE,
    EMBED_MODEL,
    SUMMARY_API_BASE,
    SUMMARY_MODEL,
    SUMMARY_TEMPERATURE,
    SUMMARY_MAX_TOKENS,
    SUMMARY_TIMEOUT,
    CHROMA_OBJECTIVE_COLLECTION,
    CHROMA_RECALL_TOP_K,
    MEMORY_CITATION_CYCLE_LENGTH,
    MEMORY_CITATION_AMPLITUDE,
    MEMORY_CITATION_DECAY_RATE,
    MEMORY_CITATION_MIN_BOOST,
    MEMORY_CITATION_MAX_BOOST,
    MEMORY_SIMILARITY_THRESHOLD,  # MEMO_RD 相似度过滤阈值
    MEMORY_TIME_DECAY_SCALE_DAYS,  # 时间衰减半衰期（天）
    MEMORY_TIME_DECAY_FLOOR,  # 时间衰减权重下限
    SUMMARY_TRIGGER_LENGTH,  # 超过该字符数触发 FLM 摘要
    SUMMARY_TARGET_LENGTH,  # FLM 摘要目标字符数
    EMBED_DETECT_TIMEOUT,  # 嵌入模型检测超时（秒）
    EMBED_TIMEOUT,  # 嵌入生成超时（秒）
    MEMORY_MAX_PENDING_STORES,  # 会话入库待执行任务上限（防单 worker 队列无限积压）
    MEMORY_HYBRID_ENABLED,  # 混合检索开关（dense + BM25）
    MEMORY_RRF_K,  # RRF 平滑常数
    MEMORY_BM25_KEEP_RANK,  # BM25 前列无视 dense 阈值
    MEMORY_MIN_STORE_LEN,  # 入库最小长度
)

logger = logging.getLogger("ChromaMemory")

# 【复用】FLM 摘要用长连接 Session：避免每次请求新建 TCP 连接（单 worker 串行，无并发）。
_flm_session = requests.Session()


def _auto_log(message: str, level: int = logging.INFO):
    # 记录日志（级别由调用方显式指定，默认 INFO；不再靠关键词猜测）
    logger.log(level, message)


# ═══════════════════════════════════════════════════════════════
#  OpenAI 兼容 Embedding Function（ChromaDB 兼容接口）
# ═══════════════════════════════════════════════════════════════

class OpenAIEmbeddingFunction(EmbeddingFunction):
    """
    基于 OpenAI 兼容 /v1/embeddings 接口的 ChromaDB 嵌入函数。

    默认对接 LM Studio（http://127.0.0.1:1234/v1，模型 text-embedding-bge-m3）；
    也可回退 Ollama（http://127.0.0.1:11434/v1，模型 bge-m3）。
    使用 BGE-M3 模型，向量维度 1024（与既有 Chroma collection 兼容）。
    """

    def __init__(self, base_url: str = EMBED_API_BASE, model: str = EMBED_MODEL):
        self.base_url = base_url.rstrip("/")
        # 两种服务都走 OpenAI 兼容 /v1 路由，配置里漏写 /v1 时自动补齐
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.model = model
        self._session = requests.Session()
        self._verify_model()

    def _verify_model(self):
        """启动时验证嵌入服务中是否有目标模型"""
        try:
            resp = self._session.get(f"{self.base_url}/models", timeout=EMBED_DETECT_TIMEOUT)
            resp.raise_for_status()
            models = [m.get("id", "") for m in resp.json().get("data", [])]
            # 支持模糊匹配（如 "bge-m3" 匹配 "text-embedding-bge-m3"）
            matched = [m for m in models if self.model in m]
            if matched:
                _auto_log(f"[配置] ✓ 嵌入模型可用: {matched[0]}（{self.base_url}）")
            else:
                _auto_log(f"[警告] ⚠ 未找到模型 '{self.model}'，已下载: {models}", level=logging.WARNING)
        except Exception as e:
            _auto_log(f"[警告] ⚠ 无法连接嵌入服务 {self.base_url}: {e}", level=logging.WARNING)

    def __call__(self, input: Documents) -> Embeddings:
        """ChromaDB 调用此方法获取嵌入向量（OpenAI 协议，按 index 排序）"""
        payload = {"model": self.model, "input": list(input)}
        resp = self._session.post(
            f"{self.base_url}/embeddings",
            json=payload,
            timeout=EMBED_TIMEOUT,
        )
        # LM Studio JIT 模型在 TTL 轮换窗口内可能返回 400 "Model is unloaded."
        # （上一请求返回后模型恰被卸载），重试一次触发 JIT 重新加载即可恢复
        if resp.status_code == 400 and "unloaded" in resp.text.lower():
            _auto_log("[警告] 嵌入模型刚被卸载，重试一次（JIT 重新加载）", level=logging.WARNING)
            time.sleep(1.0)
            resp = self._session.post(
                f"{self.base_url}/embeddings",
                json=payload,
                timeout=EMBED_TIMEOUT,
            )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d.get("index", 0))
        return [d["embedding"] for d in data]


# ══════════════════════════════════════════════════════════════
#  FLM 摘要工具
# ═══════════════════════════════════════════════════════════════

def _flm_summarize(text: str, max_length: int = SUMMARY_TARGET_LENGTH) -> str:
    """
    使用 FLM 小模型对长文本做摘要。

    Args:
        text: 原始文本
        max_length: 摘要最大字符数

    Returns:
        摘要文本（如果摘要失败则返回原文前 max_length 字符）
    """
    if len(text) <= max_length:
        return text

    try:
        resp = _flm_session.post(
            f"{SUMMARY_API_BASE}/chat/completions",
            json={
                "model": SUMMARY_MODEL,
                "messages": [
                    {"role": "system", "content": "你是信息摘要助手。任务是将输入文本压缩成高度凝练的信息，严格遵循以下规则：\n\n  1. 高密度信息保持原文：如诗歌、数学公式、精确数据等。\n  2. 低密度信息极限压缩：如寒暄、重复、解释性、情感抒发等内容，用最凝练的语言提取其核心意图、结论或关键动作。\n  3. 忠于原文：只允许使用对话原文已经出现的信息，禁止推断、润色添加原文不存在的观点。\n  4、输出格式：按时间顺序叙述；保留的高密度原文置于引号内，尽量醒目；整个摘要内容用一个段落表示，不要分段，不加多余标题。"},
                    {"role": "user", "content": f"请摘要（{max_length}字以内）：\n{text}"}
                ],
                "temperature": SUMMARY_TEMPERATURE,
                "max_tokens": SUMMARY_MAX_TOKENS,
            },
            timeout=SUMMARY_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        summary = data["choices"][0]["message"]["content"].strip()
        if summary:
            return summary
    except Exception as e:
        _auto_log(f"[警告] ⚠ FLM 摘要失败: {e}，使用截断", level=logging.WARNING)

    # 降级：直接截断
    return text[:max_length] + "..."


# ══════════════════════════════════════════════════════════════
#  BM25 词面索引（中文 2-gram + 拉丁/数字整串，零依赖）
# ══════════════════════════════════════════════════════════════

# 拉丁/数字串整体保留（N_147 / L2_492 / bge-m3 不被拆碎，正是向量检索最易失手的一类）
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-.]*")
# 中文按 2-gram 切：不依赖 jieba 词表，Nuitka 打包无需带字典
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

BM25_K1 = 1.5
BM25_B = 0.75
# RRF 值域上限为 2/(K+1) ≈ 0.033，乘上该系数拉齐到 cosine 同量级（只影响展示，不影响排序）
_RRF_SCALE = 30.0
# 增量入库累计多少条后全量重建一次（增量期间 idf 沿用旧语料基数，误差可忽）
_BM25_REBUILD_EVERY = 500
# 构建失败后的冷却重试：60s 起逐次翻倍、封顶 15 分钟。
# 一次瞬时故障（嵌入服务/Chroma 抖动）不该让词面通道在整个进程生命周期内失效
_BM25_RETRY_BASE_SEC = 60.0
_BM25_RETRY_MAX_SEC = 900.0


def _tokenize_mixed(text: str) -> list[str]:
    """混合分词：拉丁串整串保留，中文段切 2-gram（单字段保留单字）"""
    if not text:
        return []
    toks = []
    for m in _LATIN_TOKEN_RE.finditer(text):
        # 【修复】剥掉尾随的 . / -：正则必须允许内部点（v1.2.3、bge-m3 不被拆碎），
        # 但句末的 "N_147." "Python." 会把标点吃进 token，导致精确词面命中失效
        tok = m.group(0).lower().rstrip(".-")
        if tok:
            toks.append(tok)
    for m in _CJK_RUN_RE.finditer(text):
        seg = m.group(0)
        if len(seg) == 1:
            toks.append(seg)
        else:
            toks.extend(seg[i:i + 2] for i in range(len(seg) - 1))
    return toks


class _BM25Index:
    """词面检索索引（内存常驻，与 Chroma collection 一一对应）

    用途：补上向量检索最弱的一环——专有名词/条目 ID/人名等精确词面命中。
    数据来源为 collection 的全量 documents + metadatas（BM25-only 命中时
    无需回查 Chroma 就能直接构造结果）。
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._postings: dict[str, dict[int, int]] = {}
        self._dl: list[int] = []
        self._ids: list[str] = []
        self._docs: list[str] = []
        self._metas: list[dict] = []
        self._avgdl = 1.0
        self._n = 0
        self._dirty = 0
        # 【就绪标志】全量构建完成后才允许增量追加，且必须在锁内变更：入库线程
        # 若在构建进行中进来，会阻塞到构建结束再补入自己那条，避免“构建快照”
        # 与“增量追加”之间的窗口把文档永久漏出索引
        self._ready = False
        # id → 下标：兼作增量去重（构建快照可能已包含该 id）与 metadata 就地回写定位
        self._id_pos: dict[str, int] = {}
        self._total_dl = 0              # 文档长度累计，供 avgdl 随增量更新

    @property
    def n(self) -> int:
        return self._n

    def _rebuild_locked(self):
        """按当前 _docs 重建 postings / dl（调用方需持锁）

        不预计算 idf：增量入库会改变 df 与语料总数，预计算的 idf 会与
        postings 脱节；idf 在 search 时现算（每个查询只几个 term，开销可忽）。
        """
        postings: dict[str, dict[int, int]] = {}
        dl: list[int] = []
        for i, doc in enumerate(self._docs):
            toks = _tokenize_mixed(doc)
            dl.append(len(toks))
            for term, tf in Counter(toks).items():
                postings.setdefault(term, {})[i] = tf
        self._postings = postings
        self._dl = dl
        self._n = len(self._docs)
        total = sum(dl)
        self._total_dl = total
        # avgdl 兜底 1.0：全部文档分词为空时 sum(dl)=0，除零会让整次检索失败
        self._avgdl = max(1.0, total / self._n) if self._n else 1.0
        self._dirty = 0

    def build_from(self, fetch):
        """在索引锁内取快照并构建：取数据到置就绪之间不留窗口

        Chroma 全量读可能耗时百毫秒，这期间进来的 add_doc 会阻塞在锁上，
        构建完再补入，不会出现“快照没这条、增量又被跳过”的永久丢失。
        """
        with self._lock:
            ids, docs, metas = fetch()
            self._apply_snapshot_locked(ids, docs, metas)

    def _apply_snapshot_locked(self, ids, docs, metas):
        """整体替换为全量快照并置就绪（调用方需持锁）"""
        self._ids = list(ids or [])
        self._docs = [(d or "") for d in (docs or [])]
        self._metas = [dict(m or {}) for m in (metas or [])]
        self._id_pos = {did: i for i, did in enumerate(self._ids)}
        self._rebuild_locked()
        self._ready = True

    def add_doc(self, doc_id: str, doc: str, meta: dict):
        """增量追加（入库线程调用）；idf 在检索时现算，所以新词项立即可检索

        未就绪（构建中/构建失败）或该 id 已在索引内时跳过。就绪判定在锁内完成：
        构建进行中的调用会阻塞到构建结束后再补入，调用方无需自己判状态。
        """
        with self._lock:
            if not self._ready or doc_id in self._id_pos:
                return
            i = len(self._docs)
            self._ids.append(doc_id)
            self._docs.append(doc or "")
            self._metas.append(dict(meta or {}))
            toks = _tokenize_mixed(doc)
            self._dl.append(len(toks))
            self._n = len(self._docs)
            self._id_pos[doc_id] = i
            # avgdl 随增量同步：否则新文档一律按旧平均长度归一化，长文档打分偏保守
            self._total_dl += len(toks)
            self._avgdl = max(1.0, self._total_dl / self._n)
            for term, tf in Counter(toks).items():
                self._postings.setdefault(term, {})[i] = tf
            self._dirty += 1
            if self._dirty >= _BM25_REBUILD_EVERY:
                self._rebuild_locked()

    def bump_citation(self, doc_id: str, delta: int = 1) -> bool:
        """索引内的 citation_count 就地 +delta，返回是否命中

        索引持有 metadata 副本，若不回写，BM25-only 命中（直接由索引构造、
        不回查 Chroma）会永远读到入库时的旧值，引用震荡增益对其失效。
        _metas 存的是 dict 副本，原地改不影响 Chroma，也无需重建索引。
        """
        with self._lock:
            i = self._id_pos.get(doc_id)
            if i is None or i >= len(self._metas):
                return False
            meta = self._metas[i]
            meta["citation_count"] = int(meta.get("citation_count", 0) or 0) + delta
            return True

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """返回 [(doc_idx, bm25_score)]，已按分数降序截断"""
        if top_k <= 0:
            return []
        # 【必须全程持锁】postings 的内层 dict 会被 add_doc（入库线程）原地插入新 key，
        # 锁外遍历会抛 "dictionary changed size during iteration"；该异常上抛会让整次
        # MEMO_RD 返回空（连已算好的 dense 结果一起丢掉）。算分是纯 CPU、每查询仅几个
        # term，持锁时间在微秒级，不值得为它引入无锁快照的复杂度。
        with self._lock:
            postings, dl, avgdl, n = self._postings, self._dl, self._avgdl, self._n
            if not postings or n <= 0 or avgdl <= 0:
                return []
            scores: dict[int, float] = {}
            for term in _tokenize_mixed(query):
                post = postings.get(term)
                if not post:
                    continue
                # idf 现算：df 随增量入库变化，预计算会与 postings 脱节
                df = len(post)
                weight = math.log(1 + (n - df + 0.5) / (df + 0.5))
                if weight <= 0:
                    continue
                for i, tf in post.items():
                    denom = tf + BM25_K1 * (1 - BM25_B + BM25_B * dl[i] / avgdl)
                    scores[i] = scores.get(i, 0.0) + weight * tf * (BM25_K1 + 1) / denom
            return sorted(scores.items(), key=lambda x: -x[1])[:top_k]

    def doc_id(self, idx: int) -> str:
        return self._ids[idx] if 0 <= idx < len(self._ids) else ""

    def doc_text(self, idx: int) -> str:
        return self._docs[idx] if 0 <= idx < len(self._docs) else ""

    def doc_meta(self, idx: int) -> dict:
        return self._metas[idx] if 0 <= idx < len(self._metas) else {}


# ═══════════════════════════════════════════════════════════════
#  ChromaMemoryManager
# ═══════════════════════════════════════════════════════════════

class ChromaMemoryManager:
    """
    基于 ChromaDB 的记忆管理器

    历史会话（objective）：用户与系统的完整对话记录

    对外接口：
    - recall()          → 检索历史会话
    - format_anchors()  → 格式化分类结果
    - log_conversation() → 存入会话记录（由 core.py 调用）
    """

    def __init__(self):
        # 初始化 ChromaDB 持久化客户端
        self._client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

        # 初始化嵌入函数（OpenAI 兼容接口，默认 LM Studio）
        self._embed_fn = OpenAIEmbeddingFunction()

        # 创建/获取 collection
        self._objective = self._client.get_or_create_collection(
            name=CHROMA_OBJECTIVE_COLLECTION,
            embedding_function=self._embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

        _auto_log(f"[信息] ✓ 会话记录: {self._objective.count()} 条")

        # 【异步化】待执行入库计数锁（后台入库线程与主线程提交端并发访问）
        self._pending_lock = threading.Lock()
        # 【异步化】会话记录入库走后台单线程队列：FLM 摘要 / embedding 为慢 IO，
        # 不阻塞主对话流程；单 worker 保证 FIFO 入库顺序与限并发
        self._store_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mem-store")
        # 【修复】待执行入库任务计数：服务变慢时单 worker 队列本会无界积压占内存，
        # 超出 MEMORY_MAX_PENDING_STORES 即丢弃新任务（记忆为辅助功能，失败不影响主流程）
        self._pending_stores = 0

        # 【混合检索】BM25 词面索引：懒加载（首次 MEMO_RD 时从 collection 全量构建）；
        # 构建失败进入冷却期，到点自动重试（记忆是辅助功能，不能因索引问题阻断检索）
        self._bm25 = _BM25Index()
        self._bm25_ready = False
        self._bm25_fail_count = 0      # 累计失败次数（决定冷却时长）
        self._bm25_retry_at = 0.0      # time.monotonic() 到点后允许下一次重试
        self._bm25_build_lock = threading.Lock()

    # ─ 会话记录 ──────────────────────────────────

    def log_conversation(self, role: str, content: str, stage: str = None):
        """
        存入对话记录（异步）

        仅存储用户对话阶段（stage=None 或 "chat"），
        内部阶段（coldstart/preheat/think/reflection）不存入。
        长文本会自动通过 FLM 做摘要后存储。

        注意：摘要与入库在后台单线程队列中执行，立即返回，不阻塞主对话流程；
        程序退出时已提交的任务由 close() 等待完成（失败不影响主流程）。

        Args:
            role: "user" 或 "assistant"
            content: 消息内容
            stage: 阶段标识（chat/think/coldstart/preheat 等）
        """
        # 过滤内部阶段，只记录真实用户对话
        if stage and stage not in ("chat",):
            return

        # 过滤空内容
        if not content or not content.strip():
            return

        # 【混合检索】超短消息连队列都不必占（后台入口还会再判一次，作为纵深防御）
        if MEMORY_MIN_STORE_LEN and len(content.strip()) < MEMORY_MIN_STORE_LEN:
            _auto_log(f"[信息] ℹ 跳过超短消息入库（{len(content.strip())} < {MEMORY_MIN_STORE_LEN} 字符）")
            return

        doc_id = f"obj_{uuid.uuid4().hex[:12]}"
        # 【修复】积压防护：待执行任务超过上限则丢弃本任务（保护内存），
        # 记忆为辅助功能，失败不影响主对话流程（与既有设计声明一致）
        with self._pending_lock:
            if self._pending_stores >= MEMORY_MAX_PENDING_STORES:
                _auto_log(f"[警告] 会话入库队列积压 {self._pending_stores} 条（>= {MEMORY_MAX_PENDING_STORES}），丢弃本次写入", level=logging.WARNING)
                return
            self._pending_stores += 1
        self._store_executor.submit(self._store_conversation_async, role, content, stage, doc_id)

    def _store_conversation_async(self, role: str, content: str, stage: str, doc_id: str):
        """后台线程执行：FLM 摘要（长文本）→ 构造文档 → ChromaDB 入库（embedding 自动完成）

        【修复】异常保护：记忆写入是辅助功能，失败（嵌入服务/ChromaDB 不可用）不应击穿主对话流程
        """
        try:
            # 【混合检索】超短消息不入库：“晚上好”“嗯”“？”这类文本对 bge-m3
            # 的相似度虚高（实测可达 0.57+），会挤占向量检索的候选位、把真候选顶掉。
            # 必须在摘要之前判定：摘要会改变长度，放到后面就失去意义。
            if MEMORY_MIN_STORE_LEN and len(content.strip()) < MEMORY_MIN_STORE_LEN:
                _auto_log(f"[信息] ℹ 跳过超短消息入库（{len(content.strip())} < {MEMORY_MIN_STORE_LEN} 字符）")
                return

            # 长文本摘要（超过 SUMMARY_TRIGGER_LENGTH 字符时）
            store_text = content
            original_length = len(content)
            if original_length > SUMMARY_TRIGGER_LENGTH:
                store_text = _flm_summarize(content, max_length=SUMMARY_TARGET_LENGTH)
                _auto_log(f"[信息] 📝 会话记录已摘要: {original_length} → {len(store_text)} 字符")

            role_cn = "用户" if role == "user" else "EGO"
            document = f"[{role_cn}] {store_text}"

            metadata = {
                "memory_type": "objective",
                "role": role,
                "stage": stage or "chat",
                "timestamp": datetime.now().isoformat(),
                "original_length": str(original_length),
            }

            self._objective.add(
                ids=[doc_id],
                documents=[document],
                metadatas=[metadata],
            )

            # 【混合检索】同步追加进 BM25 索引：就绪判定在索引锁内完成，
            # 构建进行中的这次调用会阻塞到构建结束后再补入，不会漏文档
            try:
                self._bm25.add_doc(doc_id, document, metadata)
            except Exception as e:
                _auto_log(f"[警告] BM25 索引追加失败: {e}（下次全量重建会补上）",
                          level=logging.WARNING)

            _auto_log(f"[信息] ✓ 会话记录已存入 [{doc_id}]：[{role_cn}] {store_text[:50]}{'...' if len(store_text) > 50 else ''}")
        except Exception as e:
            _auto_log(f"[警告] 会话记录存入失败（ChromaDB/嵌入服务）: {e}，不影响本轮对话", level=logging.WARNING)
        finally:
            # 【修复】任务结束（含异常）时递减积压计数，与 log_conversation 的 +1 配对
            with self._pending_lock:
                self._pending_stores = max(0, self._pending_stores - 1)

    # ── 记忆检索（MEMO_RD） ────────────────────────────────

    def _ensure_bm25(self) -> bool:
        """懒加载 BM25 索引；返回是否可用

        失败不永久降级：按指数退避冷却后自动重试。Chroma 服务重启、collection
        瞬时不可读这类故障是一次性的，把它当成永久失效会让词面通道直到进程
        退出都静默缺席。
        """
        if self._bm25_ready:
            return True
        # 冷却期内直接跳过（免每轮 MEMO_RD 都拿锁重试）
        if self._bm25_fail_count and time.monotonic() < self._bm25_retry_at:
            return False
        with self._bm25_build_lock:
            # 双检：并发首次检索时只允许一个线程构建
            if self._bm25_ready:
                return True
            if self._bm25_fail_count and time.monotonic() < self._bm25_retry_at:
                return False
            # 重试前复位就绪标志：上一次可能已写入部分 _docs 但未置就绪
            self._bm25._ready = False
            try:
                def _snapshot():
                    data = self._objective.get(include=["documents", "metadatas"])
                    return (data.get("ids") or [],
                            data.get("documents") or [],
                            data.get("metadatas") or [])

                # 取快照与置就绪在同一把索引锁内完成，避免构建窗口内入库的文档
                # 既不在快照里、又因“未就绪”被跳过而永久漏出索引
                self._bm25.build_from(_snapshot)
                self._bm25_ready = True
                self._bm25_fail_count = 0
                self._bm25_retry_at = 0.0
                _auto_log(f"[信息] ✓ BM25 索引就绪: {self._bm25.n} 条")
                return True
            except Exception as e:
                self._bm25_fail_count += 1
                cooldown = min(_BM25_RETRY_MAX_SEC,
                               _BM25_RETRY_BASE_SEC * (2 ** (self._bm25_fail_count - 1)))
                self._bm25_retry_at = time.monotonic() + cooldown
                _auto_log(f"[警告] ⚠ BM25 索引构建失败（第 {self._bm25_fail_count} 次）: {e}，"
                          f"{cooldown:.0f}s 后重试，期间降级为纯向量检索",
                          level=logging.WARNING)
                return False

    def recall(self, keyword: str, max_results: int = None, role: str = None,
               recall_after: float = None) -> list[dict]:
        """
        检索会话记录

        流程：
        1. dense 向量召回（开启混合检索时并行一路 BM25 词面召回，RRF 融合）
        2. 综合评分重排序：similarity（或 RRF）× time_decay × citation_boost
        3. 阈值分流：sim ≥ 阈值 或 BM25 排名进入前列 → 保留，再截断到 max_results

        Args:
            keyword: 检索关键词
            max_results: 最大返回数量
            role: 可选，按角色过滤（"user" 或 "assistant"）
            recall_after: 可选，过滤掉该 Unix 时间戳之后写入的结果
                          （传入 process_input 的 start_time，防止当前问题被检索回来）

        Returns:
            检索结果列表
        """
        if max_results is None:
            max_results = CHROMA_RECALL_TOP_K

        results = self._search_collection(
            self._objective, keyword, max_results, "objective", role=role
        )

        # 过滤掉相关性不足的结果（阈值由 config 提供）
        # 【混合检索】阈值必须分流：BM25 精确命中往往 dense 相似度极低（甚至为 0），
        # 单按 similarity 卡会把最值钱的结果丢掉（实测“称呼用户主人”的命中即属此类）。
        # 同时把原来的“先截断再过滤”改为“先过滤再截断”，避免空出的名额不补。
        SIMILARITY_THRESHOLD = MEMORY_SIMILARITY_THRESHOLD
        before_count = len(results)
        kept = []
        for r in results:
            if r.get("similarity", 0) >= SIMILARITY_THRESHOLD:
                kept.append(r)
            elif r.get("_bm25_rank") and r["_bm25_rank"] <= MEMORY_BM25_KEEP_RANK:
                kept.append(r)
        filtered_count = before_count - len(kept)
        if filtered_count > 0:
            # 混合检索下候选池本就偏宽（20+），过滤掉几条是常态，降到 INFO；
            # 只有“过滤后一条不剩”才升 WARNING，避免每轮 MEMO_RD 都刷告警
            detail = (f"（阈值: {SIMILARITY_THRESHOLD:.0%}，"
                      f"BM25 前 {MEMORY_BM25_KEEP_RANK} 名例外）")
            if kept:
                _auto_log(f"[信息] ℹ MEMO_RD 过滤掉 {filtered_count} 条低相关记忆{detail}")
            else:
                _auto_log(f"[警告] ⚠ MEMO_RD 过滤掉全部 {filtered_count} 条低相关记忆{detail}，本轮无可用结果",
                          level=logging.WARNING)
        results = kept[:max_results]

        # 【修复】过滤本轮对话开始后写入的结果（防止当前问题被检索回来）
        if recall_after and results:
            before_ts_count = len(results)
            filtered_results = []
            for r in results:
                ts = r.get("timestamp", "")
                if ts:
                    try:
                        dt = datetime.fromisoformat(ts)
                        if dt.timestamp() >= recall_after:
                            continue
                    except Exception:
                        pass
                filtered_results.append(r)
            excluded_ts_count = before_ts_count - len(filtered_results)
            if excluded_ts_count > 0:
                _auto_log(f"[警告] ⚠ MEMO_RD 过滤掉 {excluded_ts_count} 条本轮对话写入的记忆（时间戳过滤）", level=logging.WARNING)
            results = filtered_results

        if results:
            _auto_log(f"[信息] ✓ MEMO_RD: 历史会话 {len(results)} 条（查询: {keyword[:50]}）")
        else:
            _auto_log(f"[信息] ℹ MEMO_RD 未找到匹配记忆（查询: {keyword[:50]}）")

        return results

    def increment_citations(self, doc_ids: list) -> None:
        """
        【修复】为指定记忆条目的引用计数 +1（激活引用震荡增益）

        调用时机：MEMO_RD 结果真正注入上下文时（citation_count 此前只读不写，震荡增益从未生效）。
        仅更新 metadata，不重新嵌入；失败静默，不影响主对话流程。
        """
        if not doc_ids:
            return
        try:
            existing = self._objective.get(ids=doc_ids, include=["metadatas"])
            ids = existing.get("ids", [])
            metadatas = existing.get("metadatas", [])
            if not ids:
                return
            updated = []
            for meta in metadatas:
                meta = dict(meta) if meta else {}
                meta["citation_count"] = int(meta.get("citation_count", 0)) + 1
                updated.append(meta)
            self._objective.update(ids=ids, metadatas=updated)
        except Exception as e:
            _auto_log(f"[警告] 更新记忆引用计数失败: {e}，不影响本轮对话", level=logging.WARNING)
            return
        # 【同步】把同一笔 +1 回写到 BM25 索引的 metadata 副本：否则“dense 未召回、
        # 仅由词面命中”的条目会把入库时的旧计数一直用到底，引用震荡增益对它失效。
        # 回写失败不影响 Chroma 侧的权威值，下次全量重建自愈
        for doc_id in ids:
            try:
                self._bm25.bump_citation(doc_id)
            except Exception:
                pass

    # ── 综合评分（向量相似度 × 时间衰减 × 引用震荡） ────────────

    @staticmethod
    def _compute_score(similarity: float, timestamp: str, citation_count: int) -> float:
        """
        综合评分 = 向量相似度 × 时间衰减 × 引用震荡增益

        - 向量相似度：BGE-M3 cosine similarity (0~1)
        - 时间衰减：weight = max(FLOOR, 1/(1 + days/SCALE_DAYS))，衰减速度与下限由 config 控制
        - 引用震荡：正弦波周期增益 + 指数衰减包络（模拟"熟视无睹-重新发现"）
        """
        # 时间衰减
        time_weight = 1.0
        try:
            dt = datetime.fromisoformat(timestamp)
            days_diff = (datetime.now() - dt).days
            time_weight = max(MEMORY_TIME_DECAY_FLOOR, 1.0 / (1 + days_diff / MEMORY_TIME_DECAY_SCALE_DAYS))
        except Exception:
            pass

        # 引用震荡增益
        if citation_count <= 0:
            citation_boost = 1.0
        else:
            base_wave = math.sin(math.pi * citation_count / (MEMORY_CITATION_CYCLE_LENGTH / 2.0))
            envelope = math.exp(-citation_count / MEMORY_CITATION_DECAY_RATE)
            oscillation = base_wave * envelope
            citation_boost = 1.0 + MEMORY_CITATION_AMPLITUDE * oscillation
            citation_boost = max(MEMORY_CITATION_MIN_BOOST, min(citation_boost, MEMORY_CITATION_MAX_BOOST))

        return similarity * time_weight * citation_boost

    def _search_collection(self, collection, query: str, n_results: int,
                           memory_type: str, role: str = None) -> list[dict]:
        """搜索单个 collection（dense 初筛 + 可选 BM25 词面召回，RRF 融合后重排）

        混合检索开启时返回「过滤前」的完整候选池，由 recall 统一做阈值分流后再截断；
        关闭时行为与改造前完全一致（返回截断后的 top n_results）。
        """
        try:
            total = collection.count()
            if total == 0:
                return []

            hybrid = MEMORY_HYBRID_ENABLED and self._ensure_bm25()

            # 扩大候选池用于重排序；混合检索后需要“先过滤再截断”，池子太窄会补不回来
            if hybrid:
                fetch_n = min(total, max(n_results * 4, 20))
            else:
                fetch_n = min(total, max(n_results * 3, 10))

            # 构建 where 过滤条件
            where_filter = None
            if role:
                where_filter = {"role": role}

            results = collection.query(
                query_texts=[query],
                n_results=fetch_n,
                where=where_filter,
            )

            candidates = []
            dense_rank = {}
            ids = results.get("ids", [[]])[0]
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]

            for rank, (doc_id, doc, meta, dist) in enumerate(
                    zip(ids, documents, metadatas, distances), 1):
                # 【修复】元数据可能为 None（无 metadata 的历史文档），统一兜底为空字典
                meta = meta or {}
                similarity = max(0.0, 1.0 - dist) if dist is not None else 0.0
                citation_count = int(meta.get("citation_count", 0))
                timestamp = meta.get("timestamp", "")
                dense_rank[doc_id] = rank

                # 综合评分 = 向量相似度 × 时间衰减 × 引用震荡
                score = self._compute_score(similarity, timestamp, citation_count)

                anchor = {
                    "id": doc_id,
                    "content": doc,
                    "memory_type": memory_type,
                    "tags": meta.get("tags", "").split(", ") if meta.get("tags") else [],
                    "timestamp": timestamp,
                    "source_stage": meta.get("stage", ""),
                    "role": meta.get("role", ""),
                    "similarity": round(similarity, 4),
                    "score": round(score, 4),
                    "_citation_count": citation_count,  # 内部字段，用于更新引用计数
                    "_raw_meta": dict(meta),  # 原始 metadata 快照，用于 update 时保留全部字段
                    "_dense_rank": rank,      # 内部字段，RRF 融合用
                    "_bm25_rank": None,       # 内部字段，RRF 融合用
                }
                candidates.append(anchor)

            if not hybrid:
                candidates.sort(key=lambda x: x["score"], reverse=True)
                return candidates[:n_results]

            # ── BM25 词面召回 ──
            # 【兜底】词面通道的任何异常都不能连累 dense：降级为纯向量检索并正常返回
            try:
                by_id = {c["id"]: c for c in candidates}
                bm_rank = {}
                kept = 0
                for idx, _raw in self._bm25.search(query, fetch_n):
                    doc_id = self._bm25.doc_id(idx)
                    if not doc_id:
                        continue
                    meta = self._bm25.doc_meta(idx) or {}
                    if role and meta.get("role") != role:
                        continue
                    # 【修复】名次只对通过角色过滤的候选累加：BM25 名次是全库口径，
                    # 被跳过的文档若继续占名次，@user/@ego 检索时真正的命中会被顶到
                    # MEMORY_BM25_KEEP_RANK 之外而误杀，RRF 名次也会被虚高。
                    kept += 1
                    rank = kept
                    bm_rank[doc_id] = rank
                    hit = by_id.get(doc_id)
                    if hit is not None:
                        hit["_bm25_rank"] = rank
                        continue
                    # dense 未入候选池：直接用索引内的文档副本构造（similarity 记 0）
                    citation_count = int(meta.get("citation_count", 0) or 0)
                    timestamp = meta.get("timestamp", "")
                    anchor = {
                        "id": doc_id,
                        "content": self._bm25.doc_text(idx),
                        "memory_type": memory_type,
                        "tags": meta.get("tags", "").split(", ") if meta.get("tags") else [],
                        "timestamp": timestamp,
                        "source_stage": meta.get("stage", ""),
                        "role": meta.get("role", ""),
                        "similarity": 0.0,
                        "score": 0.0,
                        "_citation_count": citation_count,
                        "_raw_meta": dict(meta),
                        "_dense_rank": None,
                        "_bm25_rank": rank,
                    }
                    candidates.append(anchor)
                    by_id[doc_id] = anchor

                # ── RRF 融合：只看名次，不需要把 BM25 分数和 cosine 强行对齐 ──
                # _RRF_SCALE 仅把 RRF 值域（≤ 2/(K+1) ≈ 0.033）拉伸到与 cosine 同量级，
                # 使 score 在 format_anchors 里可读；常数因子不影响排序。
                for c in candidates:
                    rrf = 0.0
                    if c["_dense_rank"]:
                        rrf += 1.0 / (MEMORY_RRF_K + c["_dense_rank"])
                    if c["_bm25_rank"]:
                        rrf += 1.0 / (MEMORY_RRF_K + c["_bm25_rank"])
                    c["_rrf"] = rrf
                    # 复用现有评分骨架：时间衰减 × 引用震荡 仍在最终排序里生效
                    c["score"] = round(
                        self._compute_score(rrf * _RRF_SCALE, c["timestamp"], c["_citation_count"]), 4
                    )

                candidates.sort(key=lambda x: x["score"], reverse=True)

                top1 = candidates[0] if candidates else {}
                src = ("both" if top1.get("_dense_rank") and top1.get("_bm25_rank")
                       else ("dense" if top1.get("_dense_rank") else "bm25"))
                _auto_log(f"[信息] MEMO_RD 混合检索: dense={len(dense_rank)} "
                          f"bm25={len(bm_rank)} 交集={len(set(dense_rank) & set(bm_rank))} "
                          f"| top1={src}")
            except Exception as e:
                _auto_log(f"[警告] ⚠ {memory_type} BM25 词面召回失败: {e}，本轮降级为纯向量检索",
                          level=logging.WARNING)
                # 丢弃 BM25-only 候选（similarity=0，降级后无意义）并恢复 dense 评分口径
                candidates = [c for c in candidates if c["_dense_rank"]]
                for c in candidates:
                    c["_bm25_rank"] = None
                    c["score"] = round(
                        self._compute_score(c["similarity"], c["timestamp"], c["_citation_count"]), 4
                    )
                candidates.sort(key=lambda x: x["score"], reverse=True)

            # 返回过滤前的完整候选池，由 recall 统一做阈值分流后再截断
            return candidates

        except Exception as e:
            _auto_log(f"[警告] ⚠ {memory_type} 检索失败: {e}", level=logging.WARNING)
            return []

    # ── 格式化输出 ─────────────────────────────────────────

    def format_anchors(self, anchors: list[dict], for_llm: bool = True) -> str:
        """
        格式化检索结果
        """
        if not anchors:
            return "（未找到匹配的记忆）"

        if not for_llm:
            lines = []
            for a in anchors:
                lines.append(f"[{a.get('id', '')}] {a.get('content', '')}")
            return "\n".join(lines)

        lines = [
            f"【系统：记忆检索结果 - 共找到 {len(anchors)} 条历史对话片段】",
            ""
        ]

        if anchors:
            lines.append(f"═══ 根据关键字检索到历史会话片段（{len(anchors)} 条）═══")
            lines.append("提示：综合评分、相似度越高的历史对话片段与查询内容越相关。")
            for idx, a in enumerate(anchors, 1):
                content = a.get("content", "")
                role = a.get("role", "")
                role_cn = "用户" if role == "user" else "EGO"
                role_icon = "👤" if role == "user" else "🤖"
                timestamp = self._format_time(a.get("timestamp", ""))
                similarity = a.get("similarity", 0)
                # 仅“纯 BM25 命中”（dense 未召回，有 _bm25_rank 且 similarity 为 0）
                # 才标“关键词命中”：直显 0% 会让模型误读成不相关。其余情况保持原样
                # （含混合检索关闭时，语义与改造前一致）
                if similarity <= 0 and a.get("_bm25_rank"):
                    sim_text = "关键词命中"
                else:
                    sim_text = f"{similarity:.0%}"

#                lines.append(f"📌 历史会话 #{idx} [{a.get('id', '')}] [{role_cn}] (综合评分: {a.get('score', 0):.2f} | 相似度: {similarity:.0%})")
                lines.append(f"📌 历史会话 #{idx} [{a.get('id', '')}] {role_icon}[{role_cn}] (综合评分: {a.get('score', 0):.2f} | 相似度: {sim_text})")

                lines.append(f"   内容：{content}")
                if timestamp:
                    lines.append(f"   时间：{timestamp}")
                lines.append("")

        return "\n".join(lines)

    @staticmethod
    def _format_time(timestamp: str) -> str:
        try:
            dt = datetime.fromisoformat(timestamp)
            return dt.strftime("%Y-%m-%d %H:%M")
        except Exception:
            return timestamp

    def close(self):
        """关闭连接（ChromaDB 持久化客户端无需特别关闭）"""
        # 【修复】等待已提交任务完成再关闭：原 wait=False + cancel_futures=True 会
        # 静默丢弃排队中的会话入库（已提交的任务应尽力完成）；每个任务内部有异常保护
        # 且有界超时（FLM 摘要 SUMMARY_TIMEOUT / embedding EMBED_TIMEOUT），
        # wait=True 的阻塞时间有界，不会挂死退出流程
        if hasattr(self, "_store_executor"):
            self._store_executor.shutdown(wait=True)
        if hasattr(self._embed_fn, '_session'):
            self._embed_fn._session.close()
        # 【复用】关闭 FLM 摘要长连接 Session（入库线程已 drain，安全）。
        try:
            _flm_session.close()
        except Exception:
            pass
