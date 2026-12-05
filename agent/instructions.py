"""
指令解析与执行系统

从 LLM 输出中提取文本指令与原生工具调用并执行，返回执行结果。

【面向模型的协议是双通道】
- 文本指令：<SAY> 内容 </SAY>（唯一输出给用户的通道）、<CONTINUE> 内容 </CONTINUE>
  （控制流）——提示词里只教导这两个标签；
- 原生工具：cog_add / cog_del / memo_rd / note_add / note_rd / note_del / web_srch，
  以 Responses API function_call 形式调用，参数结构化，结果经 function_call_output
  回执回到同一条会话链。

【注册表驱动】一个 @register_instruction 同时产出两样东西：
- InstructionSpec.tool → build_tools_payload() 派生 tools 数组（标签名 ↔ 工具名由
  _tool_name_map 实时派生）；
- 解析正则、纠错循环、执行优先级、协议注入全部由同一份注册表派生。
新增指令/工具只需写一个注册函数，无需修改其它位置。

【已工具化的标签为何仍在注册表里】
它们已不是提示词协议的一部分（prompts.py 与 sys.json 都不再教导这些写法），只承担一件事：
作为 tool schema 的派生源（工具定义挂在同一条注册项上，不另建清单）。

【文本执行路径已移除】parse_instructions 遇到这些标签（含已废弃的 <TOOL> 容器）直接
丢弃并记一次诊断告警，不再产生指令；标签仍留在剥离名单里，模型退化写出时会被
strip_instructions 剥掉，不会把裸标签漏给用户。实测工具化后的响应快照（100 份）零命中。

内置清单：
- SAY / CONTINUE：文本指令（提示词教导的两个标签）
- THINK：已从协议中取消，注册仅为兜底——模型自行编造 <THINK> 时能被识别、跳过并剥离
- TOOL：容器写法（已废弃、已删除注册），仅保留在剥离名单中
- COG_ADD / COG_DEL / MEMO_RD / NOTE_ADD / NOTE_RD / NOTE_DEL / WEB_SRCH：原生工具
"""

from __future__ import annotations

import copy
import json
import re
import logging
import traceback
from dataclasses import dataclass, field

from agent.note_memory import NoteMemory, TRIGGER_TIME_RE

# 获取 logger 实例
logger = logging.getLogger("InstructionExecutor")


def _auto_log(message: str, level: int = logging.INFO):
    """
    记录日志（级别由调用方显式指定，默认 INFO；不再靠关键词猜测）
    
    Args:
        message: 要记录的消息
        level: 日志级别（logging.INFO / WARNING / ERROR）
    """
    logger.log(level, message)


# ── 已停用文本标签的诊断（命中记录）──────────────────────────────
# 提示词（prompts.py / sys.json）只教导 SAY / CONTINUE 与原生工具调用，这些能力不应
# 再以 <COG_ADD> / <NOTE_RD> / <TOOL> 这类文本标签出现。文本执行路径已移除，命中时
# 指令被丢弃（标签仍会剥离），同时记一次 WARNING 使模型退化可观测，而非靠猜测。
_tag_fallback_hit: set = set()


def _log_tag_fallback_once(tag: str):
    """记录一次已停用文本标签的命中（每标签每进程仅一次）"""
    if tag in _tag_fallback_hit:
        return
    _tag_fallback_hit.add(tag)
    _auto_log(f"[指令] ⚠ 检测到已停用的文本标签 <{tag}>：该能力已工具化，此指令被丢弃"
              f"（标签会被剥离，不会上屏）。提示词未教导该写法，出现即说明模型退化；"
              f"本进程同一标签不再重复提示",
              level=logging.WARNING)


# ── 无效内容检测（统一实现，core 与 instructions 共用）─────────────
# 所有检测点共用的常见占位符/分隔符模式
INVALID_PLACEHOLDER_PATTERNS = ['---', '===', '...', '…', '。。。', '......']

# SAY 输出场景的额外模板残留占位符
_SAY_EXTRA_PLACEHOLDERS = frozenset(INVALID_PLACEHOLDER_PATTERNS) | {
    'Chinese output content', '[The summary/reflection]', '中文输出内容'
}

# 中日韩字符（短文本豁免用）：中文极短回复（"我在。""好。""嗯"）是有效输出，
# 不应被长度阈值误杀；占位符/分隔符仍由下方的模式与正则兜底
_CJK_RE = re.compile(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]')


def is_invalid_content(text: str, say_level: bool = False) -> bool:
    """
    统一的无效内容检测（替代原先多处重复且不一致的内联实现）

    基础检测（所有场景）：
    - 内容为空，或 strip 后过短（<= 3 字符且不含中日韩字符）
    - 命中常见占位符/分隔符（INVALID_PLACEHOLDER_PATTERNS）
    - 纯分隔符（^[-=]{3,}$）或纯点号（^.+$）

    say_level=True 时追加检测（SAY 输出场景）：
    - 命中模板残留占位符（Chinese output content 等）
    - 系统提示语泄漏（照搬系统提示词内容）
    - 短方括号包裹内容（<= 20 字符，典型占位符特征；
      不误伤 "[叹气]我不知道该怎么说[笑]" 等含方括号语气的正常回复）
    """
    if not text:
        return True
    if is_blank_text(text):
        return True
    stripped = text.strip()
    # 长度拦截只针对非中日韩文本：占位符/分隔符几乎都是 ASCII 符号，
    # 而"我在。""好。""收到"这类中文短回复是正常输出，不能按长度丢弃
    if len(stripped) <= 3 and not _CJK_RE.search(stripped):
        return True
    if stripped in INVALID_PLACEHOLDER_PATTERNS:
        return True
    if re.match(r'^[-=]{3,}$', stripped) or re.match(r'^\.+$', stripped):
        return True
    if say_level:
        if stripped in _SAY_EXTRA_PLACEHOLDERS:
            return True
        if "必须在内心进行自我对话思考" in stripped:
            return True
        if "自主决定使用" in stripped and "继续思考" in stripped and "停止思考" in stripped:
            return True
        if stripped.startswith('[') and stripped.endswith(']') and len(stripped) <= 20:
            return True
    return False


@dataclass
class ParsedInstruction:
    kind: str          # 指令类型
    payload: str       # 指令载荷（可能为空）
    raw: str           # 原始
    # 【原生工具通道】由 function_call 转换而来的指令：参数已是结构化 JSON 转出的
    # 标准协议文本，无需再做自然语言归一化；执行结果由 function_call_output 回传，
    # 不再入事件通道（避免同一结果两条通道重复注入）
    from_tool: bool = False
    call_id: str = ""  # 原生调用的 call_id（回传 function_call_output 用）


@dataclass
class InstructionResult:
    """指令执行结果"""
    instruction: ParsedInstruction
    success: bool
    message: str
    data: dict = field(default_factory=dict)
    skipped: bool = False        # 因阶段门控被跳过（既非成功亦非失败；调用方应静默处理，不计入执行）


# ── 指令注册表（单一事实源）──────────────────────────────────────
# 全部标签在此声明；解析正则、纠错循环、执行优先级、工具 schema、协议注入全部由此派生。
# 新增指令/工具：用 @register_instruction 装饰执行函数即可，其它位置零改动。
#
# 【提示词协议现状】面向模型只教导 SAY / CONTINUE 两个文本标签，其余标签对应的能力
# 都已工具化（spec.tool → build_tools_payload）；文本标签执行路径已移除（parse 阶段
# 直接丢弃并告警，仅保留剥离）。
# 注：THINK 已不在提示词协议中（标准思考流是无标签裸文本），保留它仅为兜底 LLM 自行
# 编造 <THINK> 标签的情况——识别后跳过并剥离，避免残标签出现在用户可见输出里。
#
# 【本清单的用途】"内置指令清单"，只服务 prompts.py 的 protocol 注入判定：注册时填了
# protocol 且不在本清单的指令（即运行时新增的扩展指令），才把协议文案追加进系统提示词
# 的 rules 区；内置指令的文案已在 LAYER1_DEFAULT.rules 里，不再重复注入。
# 【注意】与 tool schema 无关——tools 数组由 build_tools_payload() 从 _REGISTRY 派生，
# 本元组不参与。新增带 protocol 的内置指令时须同步加进来，否则会重复注入。
INSTRUCTION_TAGS = ("THINK", "SAY", "CONTINUE", "MEMO_RD", "COG_ADD", "COG_DEL",
                    "NOTE_ADD", "NOTE_RD", "NOTE_DEL", "WEB_SRCH")

# 【已废弃】原设计的 <TOOL> [名称] 内容 </TOOL> 容器已随文本执行路径一起移除：
# 它不再是注册项，只作为字面量保留在 _tag_names() 里供剥离使用。


@dataclass
class InstructionSpec:
    """指令规格：声明式描述一条指令的全部行为（借鉴 PI-Agent 注册表设计）"""
    tag: str                     # 指令标签名
    description: str = ""        # 用途说明（日志 / 帮助）
    handler: callable = None     # 执行函数 fn(self, instr) -> InstructionResult
    executable: bool = False     # 是否真正执行（嵌套提取/冷启动循环只执行 executable 指令）
    skip_execute: bool = False   # 纯标记，执行循环中直接跳过（THINK）
    output: bool = False         # 输出指令：payload 作为给用户的内容（SAY）
    route_back: bool = False     # 执行后转回 STEP_1 回路（CONTINUE / MEMO_RD）
    inject_result: bool = False  # 执行结果注入下一轮上下文（MEMO_RD）
    on_failure_feedback: bool = False  # 失败原因回注下一轮供 LLM 修正（COG_ADD / COG_DEL）
    priority: int = 99           # 执行优先级（小者先执行，替代原硬编码优先级表）
    protocol: str = ""           # 注入系统提示词的协议说明（新增指令时填写）
    allowed_stages: tuple = None  # 【阶段门控】仅在这些阶段执行（None=不限）；
                                  # 检索类结果须回注下一轮，故限可回注阶段（chat/think/note）
    # 【原生工具】声明后该指令以 function calling 方式暴露给模型（文本标签通道保留为兜底）：
    #   tool      —— Responses API 的 tools 数组元素（纯数据，逐字段原样注入请求体）
    #   tool_args —— function_call 参数 dict → 标准协议 payload 文本（复用既有 handler 校验）
    tool: dict = None
    tool_args: callable = None


_REGISTRY: dict[str, InstructionSpec] = {}


def register_instruction(tag: str, **kw) -> callable:
    """装饰器：注册一条 LLM 自主指令。挂载 = 装饰，卸载 = 删除装饰。"""
    def deco(fn):
        _REGISTRY[tag] = InstructionSpec(tag=tag, handler=fn, **kw)
        return fn
    return deco


def get_instruction(tag: str):
    """按标签名查指令规格（未知标签返回 None）"""
    return _REGISTRY.get(tag)


def all_instructions() -> list:
    """返回全部指令规格（按注册顺序）"""
    return list(_REGISTRY.values())


# ── 原生工具（function calling）─────────────────────────────────
# 工具定义从注册表派生：InstructionSpec.tool / tool_args。
# 【关键】tools 数组必须在整条会话链上保持恒定（定义不变、顺序不变）：tools 是渲染后
# 前缀的一部分，定义或顺序一变，该位置之后整段失配（OpenAI 侧对应的未命中原因是
# tools_changed）。tool_choice 同样影响前缀：服务端按它决定**是否把工具段渲染进提示**，
# none 下整段不出现（实测同一组 tools 时 input 与不带 tools 逐 token 相同）。故这里按
# 注册顺序稳定输出（dict 保插入序）、调用方只设置一次，且全链统一用 auto 而非 none。

def build_tools_payload() -> list:
    """按注册顺序生成 Responses API 的 tools 数组（深拷贝，防止调用方篡改注册表）"""
    return [copy.deepcopy(spec.tool) for spec in _REGISTRY.values() if spec.tool]


def _tool_name_map() -> dict:
    """工具名（小写）→ 指令标签（每次实时派生，支持运行时注册）"""
    return {spec.tool["name"].strip().lower(): spec.tag
            for spec in _REGISTRY.values()
            if spec.tool and spec.tool.get("name")}


def _pick(args: dict, *keys) -> str:
    """从参数 dict 中取首个非空字符串值（兼容模型自造的参数名）"""
    for k in keys:
        v = args.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _args_cog_add(a: dict) -> str:
    return _pick(a, "content", "payload", "text")


def _args_cog_del(a: dict) -> str:
    return _pick(a, "id", "content", "target")


def _args_memo_rd(a: dict) -> str:
    """query + scope → 协议 payload（scope=user/ego 时转 @user/@ego 前缀）"""
    q = _pick(a, "query", "keyword", "content")
    scope = _pick(a, "scope", "role").lower()
    if q and scope in ("user", "ego"):
        return f"@{scope} {q}"
    return q


def _args_note_add(a: dict) -> str:
    """结构化字段 → [性质：][触发时间：][标题:][内容:]（复用 NoteMemory.parse_payload 协议）

    备忘类不写触发时间（与原有协议一致：备忘类不自动触发）。
    """
    nature = _pick(a, "nature", "type") or "备忘"
    title = _pick(a, "title", "name")
    content = _pick(a, "content", "body")
    trigger = _pick(a, "trigger_time", "trigger", "time")
    if not (title or content):
        return ""  # 必填缺失：交 handler 返回失败回执
    parts = [f"[性质：{nature}]"]
    if trigger and nature != "备忘":
        parts.append(f"[触发时间：{trigger}]")
    if title:
        parts.append(f"[标题:{title}]")
    if content:
        parts.append(f"[内容:{content}]")
    return " ".join(parts)


def _args_note_rd(a: dict) -> str:
    return _pick(a, "query", "keyword", "id", "content")


def _args_note_del(a: dict) -> str:
    return _pick(a, "id", "note_id", "query")


def _args_web_srch(a: dict) -> str:
    return _pick(a, "query", "keyword", "content")


def tool_call_to_instruction(name: str, arguments: str, call_id: str = "") -> ParsedInstruction:
    """原生 function_call → ParsedInstruction（参数 JSON → 标准协议 payload）

    两个不抛异常的设计约束：
    - 未知工具名：返回未注册标签（execute() 会返回“未知指令…”失败信息）；
    - 参数 JSON 非法/缺字段：payload 置空，交由 handler 返回“需要提供…”失败信息。
    两种情况下都必须能产出一条回执，否则会话链里会留下未匹配的 function_call。

    call_id 必须原样带上：function_call_output 靠它配对上一轮的调用，
    丢了 call_id 就等于丢了回执通道（工具执行了但结果回不到模型）。
    """
    tag = _tool_name_map().get((name or "").strip().lower())
    if tag is None:
        return ParsedInstruction(kind=f"TOOL:{name or '?'}", payload="",
                                 raw=arguments or "", from_tool=True, call_id=call_id)
    spec = _REGISTRY.get(tag)
    args = {}
    if arguments:
        try:
            parsed = json.loads(arguments)
            if isinstance(parsed, dict):
                args = parsed
        except Exception:
            args = {}
    payload = ""
    if spec is not None and spec.tool_args is not None:
        try:
            payload = (spec.tool_args(args) or "").strip()
        except Exception as e:
            _auto_log(f"[工具] {tag} 参数转换失败，按空载荷交给 handler 报错: {e}",
                      level=logging.WARNING)
            payload = ""
    return ParsedInstruction(kind=tag, payload=payload, raw=arguments or "",
                             from_tool=True, call_id=call_id)


def merge_tool_calls(instructions: list, tool_calls: list) -> list:
    """把一次响应里的原生工具调用并入文本标签指令列表

    正文与工具调用是两条独立的事件链（output 里平级的 message / function_call 项），
    任一通道都可能为空。所有需要"执行动作"的调用点（EGO 循环 / 备忘录审查 / 自省 /
    冷启动）都必须把两者合到同一套去重 → 排序 → 执行 → 回执流程里；否则模型改用
    工具的那一轮会被当成"没有动作"静默丢弃（正文空、动作只在 last_tool_calls 里）。
    """
    if not tool_calls:
        return instructions
    return list(instructions) + [
        tool_call_to_instruction(c.get("name", ""), c.get("arguments", ""),
                                 c.get("call_id", ""))
        for c in tool_calls
    ]


def tool_output_item(instr, result) -> dict | None:
    """构造一条 function_call_output（回传上一轮工具执行结果）

    成功 / 失败 / 阶段跳过都要回传：漏掉任何一个 call_id，会话链里就会留下未匹配的
    function_call（LM Studio 容忍，换后端会直接报错），且模型永远等不到结果。
    回执文本直接用 result.message：成功时是执行结果（检索类为格式化检索结果），
    失败时是人话失败原因，LLM 据此自行修正重试。
    """
    if not getattr(instr, "from_tool", False) or not getattr(instr, "call_id", ""):
        return None
    text = (result.message or "").strip()
    if not text:
        text = f"{instr.kind} 已执行（无返回内容）"
    return {"type": "function_call_output", "call_id": instr.call_id, "output": text}


def deferred_tool_outputs(instructions: list, executed: dict | None = None) -> list:
    """审查/自省的收口回执：模型在回执轮仍想动手时，不执行但必须回一条

    一个审查周期只做一次代谢：step=0 已把增删交齐，step=1 只用于确认结果。
    模型若在这一轮再发起调用，既不执行、也不再续轮，但 call_id 必须有配对——
    漏掉就与会话链留下未匹配的 function_call，模型也会误以为操作已生效。

    两种情形文案不同（否则会诱发错误行为）：
      - 本周期已执行过同样的 (kind, payload)：告诉它「已执行成功/已失败，不要重试」，
        否则它会把“未执行”理解成“上次没成”，下次审查重复执行；
      - 新操作：告诉它「本轮已结束，下次审查/自省再调用」。

    Args:
        instructions: 回执轮响应合并出的指令（只处理 from_tool 且带 call_id 的）
        executed: 本周期已执行过的 {(kind, payload): 是否成功}
    """
    done = executed or {}
    items = []
    for instr in instructions:
        if not (getattr(instr, "from_tool", False) and getattr(instr, "call_id", "")):
            continue
        key = (instr.kind, instr.payload)
        if key in done:
            outcome = "成功" if done[key] else "但失败"
            text = (f"{instr.kind} 本轮已执行{outcome}（结果见上一条回执），"
                    f"本次不再重复执行")
        else:
            text = (f"{instr.kind} 未执行：本次审查/自省一轮只做一次增删，已结束；"
                    f"该操作请在下次审查/自省时重新调用")
        items.append({"type": "function_call_output", "call_id": instr.call_id,
                      "output": text})
    return items


def close_scope_messages(task_name: str, *, closed: bool = False) -> list[dict]:
    """回执/收口轮的作用域声明（内部审查任务专用）

    【缺陷】回执轮的 input 只有 function_call_output、没有任务说明；模型会回看
    链上历史找“我该做什么”，把链根【系统: 工作上下文重建完成…请检索备忘录】
    当成当前指令执行（2026-11-24 23:20 自省回执 → note_rd(LIST)；23:31 收口
    → 输出 SAY 状态播报）。链式 API 删不掉历史，只能在本轮显式划定作用域。

    【只用于】自省 / 备忘录审查的收尾轮：它们的语义是“一次代谢 + 确认”，提示词
    第五条已写死“拿到结果后不要再调用工具，仍有待办就留到下次”。主对话、Think、
    会话初始化、冷启动的回执轮**不得**使用——那里模型收到回执后必须能继续调工具，
    直到轮次上限（见 ego_loop 的 MAX_EGO_ROUNDS）。

    【不碰 tool_choice】保持调用方原有取值：本函数只往链尾追加文本，
    system + tools 前缀一字不动，KV 缓存照常命中。

    Args:
        task_name: 任务名（“自省” / “备忘录审查”），用于文案
        closed: False=回执轮（只需确认结果）；True=收口轮（本轮已结束）
    """
    if closed:
        body = (
            f"【系统: 本次「{task_name}」已结束，上一轮发起的调用不会执行（原因见上方回执）。"
            f"不要再调用任何工具，也不要用 SAY 等标签做状态播报，直接输出「已收口」三个字即可。】"
        )
    else:
        body = (
            f"【系统: 以上是本次「{task_name}」的工具执行结果，本轮只需据此确认结果，"
            f"不要再调用任何工具。链上更早的内容（如启动时的【工作上下文重建完成】提示、备忘录检索要求、"
            f"此前的对话）都不属于本轮任务，不要执行。】"
        )
    return [{"role": "user", "content": body}]


def _inert_text_tags() -> set:
    """不再从文本解析执行的标签：7 个已工具化能力 + 已废弃的 TOOL 容器

    提示词只教导 SAY / CONTINUE 与原生 function_call，这些标签不应出现在模型输出里。
    它们仍保留在 _tag_names() 里，仅为让 strip_instructions 能剥离（避免裸标签上屏）；
    parse_instructions 在产出指令前丢弃并记一次诊断。
    """
    return {spec.tag for spec in _REGISTRY.values() if spec.tool} | {"TOOL"}


# 【新格式】匹配 <TAG> 内容 </TAG> 的 XML 风格指令
# 【注册表驱动】标签列表从 _REGISTRY 实时派生：运行时注册的新指令立即进入解析正则 /
# 引号保护 / 纠错循环，无需修改本文件任何常量
# （已废弃的 TOOL 已无注册项，在 _tag_names() 中单独补入以支持剥离）
def _tag_names() -> str:
    """当前可识别的顶层标签（注册标签 + 剥离用字面量）

    解析与剥离共用本名单：parse_instructions 会剔除 _inert_text_tags()，
    而 strip_instructions 需要完整名单才能把模型退化写出的旧标签一并剥掉。
    """
    names = list(_REGISTRY)
    if "TOOL" not in names:
        names.append("TOOL")
    return "|".join(names)


def _normalize_tag_case(text: str) -> str:
    """将指令标签统一归一化为大写注册键（兼容 LLM 的大小写变体）。

    LLM 偶发将标签写成小写或混用大小写（如 <think>、</Think>、<Say>），
    导致闭合标签与开标签大小写不一致而解析失败（如 <THINK>...</think>）。
    解析/清理前统一将已注册标签（开/闭）转为注册表对应的大写形式，
    使后续精确匹配的各阶段（纠错/嵌套解析/清理）能正确配对。
    仅匹配 _tag_names()（含已废弃的 TOOL 字面量，用于剥离），
    不触碰载荷中的普通尖括号/引用文本。
    """
    tag_alt = _tag_names()
    return re.sub(
        rf'<(/?)({tag_alt})>',
        lambda m: f"<{m.group(1)}{m.group(2).upper()}>",
        text,
        flags=re.IGNORECASE,
    )


# ── 引号/反引号包裹的指令标记保护（parse_instructions 与 strip_instructions 共用）──
def _protect_backtick_spans(text: str, tag_alt: str, protect) -> str:
    """把「内含指令标签的反引号片段」整体替换为占位符。

    反引号必须按出现顺序两两配对（与 Markdown 行内代码一致）：第 1 个开、第 2 个闭、
    第 3 个开……。不能像引号那样用 `...<TAG>...</TAG>...` 正则去扫：那样会把**前一段
    行内代码的结束反引号**当成后一段的开始反引号，跨过中间的真实指令。实测
    `N_299` … `N_296` 之间的 `</SAY> <SAY>` 被整段吞进占位符，两条 SAY 被并成一条
    脏载荷（GUI 直接把 `</SAY> <SAY>` 显示给用户）。

    仅当片段内含指令标签时才保护，普通行内代码（如 `N_299`）原样保留。
    """
    tag_re = re.compile(rf'</?(?:{tag_alt})>')
    out = []
    last = 0
    open_match = None
    for m in re.finditer(r'`{1,2}', text):
        if open_match is None:
            open_match = m
            continue
        inner = text[open_match.end():m.start()]
        if tag_re.search(inner):
            out.append(text[last:open_match.start()])
            out.append(protect(text[open_match.start():m.end()]))
            last = m.end()
        open_match = None
    out.append(text[last:])
    return "".join(out)


def _build_quote_protection_patterns(tag_alt: str) -> list:
    """构建“被引号包裹的指令标记”保护正则（标签列表实时派生自注册表）。

    反引号不在此列：它由 _protect_backtick_spans 成对扫描处理（见该函数说明）。
    所有引号/括号内的通配符都限制不跨行，防止吞噬其他指令标签；
    配对标签额外限制中间不能出现同类分隔符（避免误匹配）。

    同时保护开标签 `<TAG>` 与闭合标签 `</TAG>` 两类引用态标记：
    LLM 常在正文里用反引号/引号裸写指令标签作为“引用/示例”（如
    “对于 `<SAY>` 和 `</SAY>` 这两个特殊标记”）。若只保护开标签，
    闭合标签 `</TAG>` 会被误当作真实指令闭合，导致该指令载荷被截断。
    """
    return [
        # 英文双引号
        rf'"([^"\u000a\u000d]*<({tag_alt})>[^<"\u000a\u000d]*</\2>[^"\u000a\u000d]*)"',  # 配对
        rf'"([^"\u000a\u000d]*<({tag_alt})>[^"\u000a\u000d]*)"',  # 单开
        rf'"([^"\u000a\u000d]*</({tag_alt})>[^"\u000a\u000d]*)"',  # 闭合引用

        # 中文双引号
        rf'\u201c([^\u201d\u000a\u000d]*<({tag_alt})>[^<\u201c\u201d\u000a\u000d]*</\2>[^\u201d\u000a\u000d]*)\u201d',  # 配对
        rf'\u201c([^\u201d\u000a\u000d]*<({tag_alt})>[^\u201d\u000a\u000d]*)\u201d',  # 单开
        rf'\u201c([^\u201d\u000a\u000d]*</({tag_alt})>[^\u201d\u000a\u000d]*)\u201d',  # 闭合引用

        # 方括号
        rf'\[([^\[\]\u000a\u000d]*<({tag_alt})>[^<\[\]\u000a\u000d]*</\2>[^\[\]\u000a\u000d]*)\]',  # 配对
        rf'\[([^\[\]\u000a\u000d]*<({tag_alt})>[^\[\]\u000a\u000d]*)\]',  # 单开
        rf'\[([^\[\]\u000a\u000d]*</({tag_alt})>[^\[\]\u000a\u000d]*)\]',  # 闭合引用
    ]


def _protect_quoted_tags(text: str, tag_alt: str):
    """保护被引号/反引号包裹的指令标记为占位符，返回 (受保护文本, 占位符映射)。"""
    placeholder_map = {}
    counter = [0]

    def protect(raw: str) -> str:
        placeholder = f"__QUOTED_{counter[0]}__"
        placeholder_map[placeholder] = raw
        counter[0] += 1
        return placeholder

    # 反引号走成对扫描（不能用正则跨引号匹配，见 _protect_backtick_spans）
    text = _protect_backtick_spans(text, tag_alt, protect)
    for pattern in _build_quote_protection_patterns(tag_alt):
        text = re.sub(pattern, lambda m: protect(m.group(0)), text)
    return text, placeholder_map


def _restore_placeholders(text: str, placeholder_map: dict) -> str:
    """将占位符恢复为原始文本。

    需反复替换到稳定：被保护的片段内部可能嵌着更早生成的占位符（如引号区里又
    包含一段被保护的行内代码引用），单次遍历会把内层占位符漏在原文里。
    """
    for _ in range(len(placeholder_map) + 1):
        changed = False
        for placeholder, original in placeholder_map.items():
            if placeholder in text:
                text = text.replace(placeholder, original)
                changed = True
        if not changed:
            break
    return text


def _mask_bare_reference_open_tags(text: str, placeholder_map: dict) -> str:
    """屏蔽正文里裸写的引用态开标签（未被引号/反引号包裹的 `<TAG>` 引用）。

    LLM 常在思考流里裸写指令标签作说明（如“保持格式刚性，同时在 <SAY> 中输出温情”），
    该开标签没有自己的闭合标签；阶段2 的宽松匹配会把它认作指令起点，抢走后一个真实
    指令的闭合标签，导致真实指令与它区间重叠而被阶段3 丢弃，载荷退化为
    “中输出温情。<SAY> 真正的回复……”（GUI 即显示这段脏文本）。

    判定（逐标签栈匹配）：同标签开标签多于闭合标签时，未被任何闭合标签匹配、且其后
    仍存在同标签闭合标签的开标签，只能是被正文引用的示例 → 替换为占位符。
    “忘记写闭合标签”的情形其后没有任何闭合标签，仍交由宽松匹配兜底，行为不变。

    占位符写入调用方的 placeholder_map，由 _restore_placeholders 统一恢复
    （引用态标签应原样留在纯文本中，不该被剥离）。
    """
    counter = len(placeholder_map)
    for tag_name in list(_REGISTRY):
        open_tag = f"<{tag_name}>"
        close_tag = f"</{tag_name}>"
        opens = [m.start() for m in re.finditer(re.escape(open_tag), text)]
        closes = [m.start() for m in re.finditer(re.escape(close_tag), text)]
        if not opens or not closes or len(opens) <= len(closes):
            continue

        # 栈匹配：每个闭合标签占用其前方最近的开标签，剩余者即未闭合的开标签
        unmatched = list(opens)
        for cp in closes:
            candidates = [op for op in unmatched if op < cp]
            if candidates:
                unmatched.remove(candidates[-1])

        # 只屏蔽“后方仍有闭合标签”的未匹配开标签（真正的裸写引用）
        to_mask = [pos for pos in unmatched if any(cp > pos for cp in closes)]
        for pos in sorted(to_mask, reverse=True):
            placeholder = f"__QUOTED_{counter}__"
            counter += 1
            placeholder_map[placeholder] = open_tag
            text = text[:pos] + placeholder + text[pos + len(open_tag):]
    return text


def _is_placeholder_payload(payload: str) -> bool:
    """判断指令载荷是否为"格式示例占位符"（如 <TAG> ... </TAG> 中的 '...'）。

    LLM 偶发在输出中裸写指令标签作为格式清单（如"检查格式：- <COG_ADD> ... </COG_ADD>"），
    此类标签的载荷是纯占位符，应视为格式示例而非真实指令，解析时直接丢弃，
    避免产生伪指令（虚假 COG_ADD/SAY）及由其触发的虚假失败反馈污染下一轮。
    该检测刻意窄于 is_invalid_content：不比较长度，避免误伤正常短查询（如 MEMO_RD 关键词）。
    """
    stripped = payload.strip()
    return (
        stripped in INVALID_PLACEHOLDER_PATTERNS or
        re.match(r'^[-=]{3,}$', stripped) is not None or
        re.match(r'^\.+$', stripped) is not None
    )


def parse_instructions(text: str) -> list[ParsedInstruction]:
    """从文本中提取所有指令（XML标签格式：<TAG> 内容 </TAG>）"""
    results = []
    tag_names = _tag_names()
    # 【修复】标签大小写归一化：LLM 偶发将闭合标签写成小写（如 </think>），
    # 先统一为注册表大写形式，避免开/闭标签大小写不一致导致指令解析失败。
    text = _normalize_tag_case(text)
    
    # 【修复】两阶段预处理 + 嵌套感知解析
    
    # ===== 阶段1：保护被引号/反引号包裹的指令标记 =====
    temp_text, placeholder_map = _protect_quoted_tags(text, tag_names)
    
    # ===== 阶段1.2：屏蔽正文裸写的引用态开标签 =====
    # 须在纠错之前：否则有多个裸写引用（如 3 个开标签 + 1 个闭合标签）时，
    # 阶段1.5 会把“多余开标签”误判为“用开标签代替闭合标签”而改成 </TAG>，造出伪指令
    temp_text = _mask_bare_reference_open_tags(temp_text, placeholder_map)

    # ===== 阶段1.5：自动纠正常见的标签错误 =====
    # 修复 LLM 常见的错误：
    # 1. 用 <TAG> 代替 </TAG> 作为闭合标签（如 <SAY> 内容 <SAY> → <SAY> 内容 </SAY>）
    # 2. THINK 内裸引用指令标签导致计数异常（通过栈匹配精确识别多余标签）
    for tag_name in list(_REGISTRY):
        open_tag = f"<{tag_name}>"
        close_tag = f"</{tag_name}>"
        
        # 使用栈匹配法找出所有未匹配的开标签位置
        open_positions = [m.start() for m in re.finditer(re.escape(open_tag), temp_text)]
        close_positions = [m.start() for m in re.finditer(re.escape(close_tag), temp_text)]
        
        if not open_positions:
            continue
        
        # 栈匹配：模拟标签配对过程
        # 未匹配的开标签 = 要么是 THINK 内的裸引用（应被忽略），要么是误用的闭标签（应替换为 </TAG>）
        stack = list(open_positions)  # 复制一份，从前往后处理
        for cp in close_positions:
            # 找到栈中在 cp 之前的最后一个开标签（它被这个闭标签匹配）
            candidates = [op for op in stack if op < cp]
            if candidates:
                stack.remove(candidates[-1])  # 移除已匹配的开标签
        
        # stack 中剩余的就是未匹配的开标签
        if not stack:
            continue
        
        if len(open_positions) > len(close_positions):
            excess = len(open_positions) - len(close_positions)
            
            # 关键判断：
            # - 如果 len(stack) > excess：说明有 THINK 内裸引用（如“使用 <SAY> 表达”），
            #   裸引用不影响解析，无需纠错
            # - 如果 len(stack) == excess：说明所有未匹配开标签都是多余的，
            #   即 LLM 用开标签代替了闭标签（如 <SAY> 内容 <SAY>）
            #   此时保留第一个开标签（真正的开标签），将其余替换为闭标签
            if len(stack) == excess and len(stack) >= 2:
                to_replace = stack[1:]  # 保留第一个，替换其余
                for pos in sorted(to_replace, reverse=True):
                    temp_text = temp_text[:pos] + close_tag + temp_text[pos + len(open_tag):]

    # ===== 阶段1.6：修复闭合标签张冠李戴 =====
    # 处理 <COG_DEL> xxx </COG_ADD> 这类闭合标签写错的情况
    # 策略：对于每个开标签 <TAG>，如果其后最近的闭合标签是 </OTHER_TAG> 而非 </TAG>，
    #       且该 </OTHER_TAG> 没有对应的 <OTHER_TAG> 开标签，则将其替换为 </TAG>
    TAG_LIST = list(_REGISTRY)
    for tag_name in TAG_LIST:
        open_tag = f"<{tag_name}>"
        close_tag = f"</{tag_name}>"
        
        found_mismatch = True
        while found_mismatch:
            found_mismatch = False
            for open_match in re.finditer(re.escape(open_tag), temp_text):
                nearest_close = None
                nearest_close_name = None
                for other_tag in TAG_LIST:
                    other_close = f"</{other_tag}>"
                    m = re.search(re.escape(other_close), temp_text[open_match.end():])
                    if m:
                        abs_pos = open_match.end() + m.start()
                        if nearest_close is None or abs_pos < nearest_close:
                            nearest_close = abs_pos
                            nearest_close_name = other_tag
                
                if nearest_close_name and nearest_close_name != tag_name:
                    other_opens = len(re.findall(rf'<{nearest_close_name}>', temp_text))
                    other_closes = len(re.findall(rf'</{nearest_close_name}>', temp_text))
                    if other_closes > other_opens:
                        wrong_close = f"</{nearest_close_name}>"
                        temp_text = temp_text[:nearest_close] + close_tag + temp_text[nearest_close + len(wrong_close):]
                        found_mismatch = True
                        break
    
    # ===== 阶段2：基于嵌套层级的指令解析 =====
    instructions_found = []
    
    # 查找所有可能的指令起始位置（标签列表实时派生自注册表）
    instruction_start_pattern = re.compile(rf'<({tag_names})>')
    
    for start_match in instruction_start_pattern.finditer(temp_text):
        instr_kind = start_match.group(1)
        start_pos = start_match.start()
        content_start = start_match.end()
        
        # 查找对应的闭合标签 </TAG>
        close_tag = f"</{instr_kind}>"
        end_pos = None
        
        # 【修复】两阶段查找：先严格匹配（内部指令全部闭合），再宽松匹配（引用模式）
        for pass_mode in ('strict', 'lenient'):
            search_from = content_start
            while search_from < len(temp_text):
                end_marker = temp_text.find(close_tag, search_from)
                if end_marker == -1:
                    break
                
                candidate_end = end_marker + len(close_tag)
                
                if pass_mode == 'strict':
                    # 严格模式：检查内部指令是否全部闭合
                    content_between = temp_text[content_start:end_marker]
                    has_unclosed_inner = False
                    for tag_name in list(_REGISTRY):
                        if tag_name == instr_kind:
                            continue
                        if content_between.count(f'<{tag_name}>') > content_between.count(f'</{tag_name}>'):
                            has_unclosed_inner = True
                            break
                    
                    if has_unclosed_inner:
                        search_from = candidate_end
                    else:
                        end_pos = candidate_end
                        break
                else:
                    end_pos = candidate_end
                    break
            
            if end_pos is not None:
                break  # 严格模式已找到，不再尝试宽松模式
        
        if end_pos is not None:
            # 成功找到完整的指令
            raw_instruction = temp_text[start_pos:end_pos]
            # 提取 payload（开标签和闭标签之间的内容）
            payload = temp_text[content_start:end_pos - len(close_tag)].strip()
            
            instructions_found.append({
                'start': start_pos,
                'end': end_pos,
                'kind': instr_kind,
                'payload': payload,
                'raw': raw_instruction
            })
    
    # ===== 阶段3：去重和过滤重叠指令 =====
    instructions_found.sort(key=lambda x: x['start'])
    
    filtered_instructions = []
    last_end = -1
    
    for instr in instructions_found:
        if instr['start'] >= last_end:
            filtered_instructions.append(instr)
            last_end = instr['end']
    
    # ===== 阶段4：恢复占位符并构建结果 =====
    for instr in filtered_instructions:
        # 恢复 payload 中的占位符
        payload = instr['payload']
        for placeholder, original in placeholder_map.items():
            payload = payload.replace(placeholder, original)
        
        # 恢复 raw 中的占位符
        raw = instr['raw']
        for placeholder, original in placeholder_map.items():
            raw = raw.replace(placeholder, original)
        
        # 【修复】丢弃"格式示例占位符"指令：LLM 有时在输出中裸写指令标签作为格式清单
        # （如"检查格式：- <COG_ADD> ... </COG_ADD>"），其载荷为纯占位符（.../…/--- 等），
        # 应视为格式示例而非真实指令。若不丢弃，会解析出伪 COG_ADD/SAY：
        # 伪 COG_ADD 因 on_failure_feedback 注入虚假"执行失败"反馈，污染下一轮上下文。
        if _is_placeholder_payload(payload):
            _auto_log(f"[指令] 丢弃格式示例占位符指令: <{instr['kind']}> 载荷={payload!r}", level=logging.DEBUG)
            continue

        # 【文本执行路径已移除】已工具化标签（含废弃的 TOOL 容器）不再产生指令：
        # 这些能力统一走原生 function_call。放在占位符过滤之后判断，避免把模型写的
        # “格式示例”误报为退化；标签本身仍会被 strip_instructions 剥掉。
        if instr['kind'] in _inert_text_tags():
            _log_tag_fallback_once(instr['kind'])
            continue
        
        results.append(ParsedInstruction(
            kind=instr['kind'],
            payload=payload,
            raw=raw
        ))
    
    # ===== 阶段5：同内容重复指令去重（保留最后一次） =====
    # LLM 常在思考/回顾段裸写指令清单（如"最终指令生成"/"格式检查"小节）,
    # 随后再在"输出"小节真正输出同一指令；即使未遵守"非真实使用必须用反引号包裹"的
    # 提示词约束（prompts.py 规则六），相同 (kind, payload) 的重复指令也仅应保留末尾一次
    # （真实执行），前面出现的裸写回顾按无效化处理，避免重复副作用及 on_failure_feedback
    # 注入"伪失败反馈"污染下一轮（如重复 COG_DEL 已删 ID 触发失败回注）。
    # 仅当同一 (kind, payload) 在该响应中多次出现时才去重（单次出现不受影响）。
    if len(results) > 1:
        last_occurrence = {}
        for idx, instr in enumerate(results):
            last_occurrence[(instr.kind, instr.payload)] = idx
        deduped = []
        for idx, instr in enumerate(results):
            if last_occurrence[(instr.kind, instr.payload)] == idx:
                deduped.append(instr)
            else:
                _auto_log(
                    f"[指令] 丢弃重复指令(无效化回顾展示): <{instr.kind}> 载荷={instr.payload[:40]!r}",
                    level=logging.DEBUG,
                )
        results = deduped
    
    return results


# 不可见字符（零宽空格/零宽关联符、行/段分隔符、BOM 等）：.strip() 无法去除，需显式视为空
# 例：LLM 偶发输出 <CONTINUE>\u200b</CONTINUE>，payload.strip() 后仍含零宽字符而被误判非空执行
_INVISIBLE_CHARS_RE = re.compile(r'[\s\u200b-\u200f\u2028\u2029\u202f\u205f\ufeff]')


def is_blank_text(text: str) -> bool:
    """文本是否"实质为空"：纯空白或仅含不可见字符（零宽空格/零宽关联符/BOM 等）视为空。

    与 is_invalid_content 的"过短/占位符"判定不同，is_blank_text 只回答"是否存在可见字符"。
    供指令空载荷过滤（filter_empty_payload）与 SAY 内容判空（_handle_say_result）统一使用。
    """
    return not (text and _INVISIBLE_CHARS_RE.sub("", text))


def filter_empty_payload(instructions: list) -> list:
    """过滤空载荷指令：<TAG>  </TAG> 等包裹文本为空、纯空白或仅含不可见字符的指令整条跳过。

    空 CONTINUE 若执行会触发无意义继续轮，空 COG_ADD/COG_DEL 会误报失败反馈。
    所有执行路径（主递归环/冷启动/预热/Think/反思/自省）在解析后统一调用。

    严谨判定：除常规空白（strip）外，还将零宽空格/零宽关联符/BOM 等不可见字符视为空，
    避免带不可见字符的空壳指令被误判为非空而执行。

    【例外】from_tool 指令不得被过滤：它的空载荷是“参数缺失”，必须交给 handler
    返回失败回执——漏掉回执会在会话链里留下未匹配的 function_call。
    """
    return [instr for instr in instructions
            if instr.from_tool or (instr.payload and not is_blank_text(instr.payload))]


# ── 指令批量执行（R1：主循环 / 备忘录审查 / 自省共用）────────────────
# 这三处原先各抄一份“去重 → 排序 → 执行 → 回执”，能力集已经漂移：审查两处没有
# 去重与优先级排序，主循环没有逐条异常隔离，谁也不完整。统一到这里后行为一致，
# 差异只留在调用方（白名单、检索预算、CONTINUE/SAY 等后处理）。
# log_fn 由调用方注入：本模块 logger 是 "InstructionExecutor"，而 GUI 日志透传只挂
# "EGOAgent"，换 logger 会让审查进度从界面上消失。


@dataclass
class BatchOutcome:
    """批处理中单条指令的归宿

    result 为 None 表示未执行，skip_reason 说明原因：
    duplicate（同轮重复）/ empty_payload（空载荷被过滤）/ not_allowed（白名单外）
    / skip_execute（标记型指令）/ error（执行抛异常）。
    output_item 是该条要回传的 function_call_output（无 call_id 时为 None）：
    漏掉任何一个都会在会话链上留下未匹配的 function_call。
    """
    instr: ParsedInstruction
    result: InstructionResult | None = None
    output_item: dict | None = None
    skip_reason: str = ""


def run_instruction_batch(execute_fn, instructions, *, set_context=None, context=None,
                          allow=None, task_name="指令", log_prefix=None,
                          executed=None, log_fn=None) -> list:
    """批量执行一轮指令：去重 → 空载荷过滤 → 优先级排序 → 白名单内执行 → 收集回执

    Args:
        execute_fn: 单条执行函数 instr -> InstructionResult。调用方可传包装函数
            （主循环借此插入检索预算判断），公共函数不认任何上层状态。
        instructions: 本轮指令（已由 merge_tool_calls 合并文本标签与原生工具调用）
        set_context: executor.set_context，每条执行前调用一次并写入 context
        context: 原样交给 set_context 的上下文。**不得在此自造**：主循环的 context
            含 recall_after，是检索过滤“当前问题本身”的唯一依据（见 _cmd_memo_rd）
        allow: 允许执行的指令标签白名单；None 表示不限制。白名单外来自 function_call
            的调用仍回一条“不执行”回执——漏一个 call_id 就在链上留下悬空调用
        task_name: 回执文案里的任务名（“备忘录审查” / “自省” / “指令”）
        log_prefix: 日志前缀，默认 "[{task_name}]"
        executed: 可选字典，写回 {(kind, payload): 是否成功}，供回执轮判断“已执行过”
        log_fn: 日志函数 (message, level=logging.INFO)，由调用方注入以保持日志归属

    Returns:
        按“执行顺序 + 同轮重复项追加在后”排列的 BatchOutcome 列表。不返回汇总：
        主循环要逐条拿 result 做 CONTINUE / SAY / 检索结果 / 失败反馈等后处理。
    """
    log = log_fn or _auto_log
    prefix = log_prefix or f"[{task_name}]"
    executed = executed if executed is not None else {}
    allow_set = set(allow) if allow else None
    deferred = []  # 同轮重复项：不执行，但必须回执

    # 第一步：去重（仅本轮内）。键是 (kind, payload)：同一工具的不同目标载荷不同，
    # 会被全部保留；只有完全相同的重复调用才合并。
    seen = set()
    unique = []
    for instr in instructions:
        key = (instr.kind, instr.payload)
        if key in seen:
            log(f"{prefix} 检测到同轮重复指令并跳过: {instr.kind}")
            item = None
            if getattr(instr, "from_tool", False) and instr.call_id:
                item = {
                    "type": "function_call_output",
                    "call_id": instr.call_id,
                    "output": (f"与同轮另一次 {instr.kind} 调用完全相同"
                               f"（{instr.payload[:60]}），已按重复调用忽略，未重复执行"),
                }
            deferred.append(BatchOutcome(instr=instr, output_item=item,
                                         skip_reason="duplicate"))
        else:
            seen.add(key)
            unique.append(instr)

    if deferred:
        log(f"{prefix} 本轮共跳过 {len(deferred)} 个重复指令")

    # 第二步：空载荷过滤（from_tool 例外：参数缺失要交给 handler 返回失败回执，
    # 不能在这里静默丢弃，否则 call_id 无从配对）
    kept = filter_empty_payload(unique)
    kept_ids = {id(i) for i in kept}
    dropped = [i for i in unique if id(i) not in kept_ids]

    # 结果按“输入顺序”占位（执行顺序由下面的排序决定）：调用方可以逐条对上输入，
    # 不必反推哪些被跳过；同轮重复项统一追加在末尾（它们不在 unique 里）
    slots = {id(i): BatchOutcome(instr=i) for i in unique}
    for instr in dropped:
        slots[id(instr)].skip_reason = "empty_payload"
    if dropped:
        log(f"{prefix} 跳过空载荷指令: {', '.join(i.kind for i in dropped)}"
            f"（包裹文本为空或仅空白字符）")

    # 第三步：按注册表声明的优先级排序（数值小者先执行）
    def _priority(kind: str) -> int:
        spec = get_instruction(kind)
        return spec.priority if spec else 99

    kept.sort(key=lambda x: _priority(x.kind))
    if len(kept) > 1:
        log(f"{prefix} 指令执行优先级排序: " + " → ".join(i.kind for i in kept))

    # 第四步：逐条执行（单条异常不中断整批）
    total = len(kept)
    for idx, instr in enumerate(kept, 1):
        slot = slots[id(instr)]
        spec = get_instruction(instr.kind)

        # 标记型指令（THINK）只做标记：不执行、不回执
        if spec is not None and spec.skip_execute:
            slot.skip_reason = "skip_execute"
            continue

        # 白名单（审查/自省只做一类代谢）；白名单外的工具调用必须回执
        if allow_set is not None and instr.kind not in allow_set:
            item = None
            if getattr(instr, "from_tool", False) and instr.call_id:
                # 文案按 allow 的声明顺序展开（不用 set 遍历：集合无序，同一场景
                # 会打出两种回执文案，排查时无法比对）
                allowed_txt = " / ".join(k.lower() for k in allow)
                item = {
                    "type": "function_call_output",
                    "call_id": instr.call_id,
                    "output": f"{instr.kind} 在本次{task_name}中不执行"
                              f"（只允许 {allowed_txt}）",
                }
            log(f"{prefix} 跳过白名单外指令: {instr.kind}")
            slot.output_item = item
            slot.skip_reason = "not_allowed"
            continue

        if set_context is not None:
            set_context(context or {})

        try:
            result = execute_fn(instr)
        except Exception as e:
            log(f"{prefix} [{idx}/{total}] ✗ 执行 {instr.kind} 指令时出错: {e}",
                logging.WARNING)
            log(traceback.format_exc(), logging.WARNING)
            item = None
            if getattr(instr, "from_tool", False) and instr.call_id:
                item = {
                    "type": "function_call_output", "call_id": instr.call_id,
                    "output": f"{instr.kind} 执行异常：{e}",
                }
            slot.output_item = item
            slot.skip_reason = "error"
            continue

        executed[(instr.kind, instr.payload)] = bool(result.success)
        item = tool_output_item(instr, result)
        if result.success:
            log(f"{prefix} [{idx}/{total}] ✓ {instr.kind}: {instr.payload[:50]}")
        else:
            log(f"{prefix} [{idx}/{total}] ⚠ {instr.kind} 失败: {result.message}",
                logging.WARNING)
        slot.result = result
        slot.output_item = item

    outcomes = [slots[id(i)] for i in unique] + deferred

    if outcomes:
        marks = {"duplicate": "重复", "empty_payload": "空", "not_allowed": "未执行",
                 "skip_execute": "标记", "error": "异常"}

        def _mark(o: "BatchOutcome") -> str:
            if o.skip_reason in marks:
                return marks[o.skip_reason]
            if o.result is None:
                return "?"
            if o.result.skipped:
                return ""
            return "✓" if o.result.success else "✗"

        log(f"{prefix} 执行汇总: " + " → ".join(
            f"{o.instr.kind}({_mark(o)})" for o in outcomes))

    return outcomes


def strip_instructions(text: str) -> str:
    """移除文本中的指令标记，返回纯文本（标签列表实时派生自注册表）。

    与 parse_instructions 一致：先保护被引号/反引号包裹的指令标记（引用态），
    避免剥离用户可见内容里对指令标签的引用/示例（如 SAY 输出里的 `<THINK>...</THINK>`）。
    """
    text = _normalize_tag_case(text)
    # 保护引用态标签（反引号/引号包裹）→ 屏蔽裸写引用开标签 → 剥离真实指令 → 恢复引用
    protected, placeholder_map = _protect_quoted_tags(text, _tag_names())
    # 裸写引用态开标签同样需屏蔽：否则正则会把 `<SAY>` 到真实 `</SAY>` 的整段
    # 当成一条指令剥掉，连思考正文一起吞没（与 parse_instructions 行为对齐）
    protected = _mask_bare_reference_open_tags(protected, placeholder_map)
    instr_re = re.compile(rf"<({_tag_names()})>\s*([\s\S]*?)\s*</\1>")
    protected = instr_re.sub("", protected)
    return _restore_placeholders(protected, placeholder_map).strip()


class InstructionExecutor:
    """指令执行器，依赖 PromptManager 和 ChromaMemoryManager"""

    def __init__(self, prompt_manager, memory_system, note_system=None):
        self.pm = prompt_manager
        self.mem = memory_system
        self.note = note_system        # 备忘录存储（NOTE 指令依赖；None 时 NOTE 指令返回错误）
        # 【新增】存储当前执行的上下文信息
        self._current_context = {}

    def set_context(self, context: dict):
        """
        设置当前执行的上下文信息
        
        Args:
            context: 上下文字典，可包含：
                - stage: 阶段标识（coldstart/preheat/think/chat）
                - round_number: 轮次编号
                - step: 步骤编号
                - user_input: 用户输入
                - conversation_index: 对话索引
        """
        self._current_context = context or {}

    def execute(self, instr: ParsedInstruction) -> InstructionResult:
        """执行单条指令（按注册表分发）"""
        spec = _REGISTRY.get(instr.kind)
        if spec is None or spec.handler is None:
            return InstructionResult(instr, False, f"未知指令: {instr.kind}")
        # 【阶段门控】声明了 allowed_stages 的指令仅在授权阶段执行（如检索类限
        # chat/think/note，因其结果须回注下一轮才能被消费）。非授权阶段（coldstart/
        # preheat 等"没有后续对话去消费检索结果"的阶段）静默跳过：不做无意义 I/O，
        # 也不返回失败——避免堆积"指令执行失败"告警噪音。
        # 【边界】skipped 只表示"本阶段不该做"，不等于"结果可以丢掉"：来自
        # function_call 的指令带 call_id，调用方必须照常登记回执。未注册指令不走
        # 这里，而是上面那条返回"未知指令"失败（否则 call_id 悬空，见 P4）。
        if spec.allowed_stages is not None:
            stage = (self._current_context or {}).get("stage")
            if stage not in spec.allowed_stages:
                return InstructionResult(
                    instr, True,
                    f"{instr.kind} 在「{stage or '未知'}」阶段不执行"
                    f"（仅限 {'/'.join(spec.allowed_stages)}）：结果无处回注",
                    {"stage_gated": True}, skipped=True)
        # 注：原归一化层（agent/normalize.py + EGO_NORM_*）已删除——文本标签执行路径移除后
        # 无任何调用方，原生工具参数本身就是结构化字段，不存在需要转译的文本。
        # 【修复】执行异常兜底：handler 抛异常时转失败结果（而非向上传播导致整轮输出丢失），
        # 失败消息经 on_failure_feedback / inject_result 机制注入下一轮，LLM 可感知并自愈
        try:
            return spec.handler(self, instr)
        except Exception as e:
            _auto_log(f"[指令] ✗ {instr.kind} 执行异常: {e}", level=logging.WARNING)
            _auto_log(traceback.format_exc())
            return InstructionResult(instr, False, f"{instr.kind} 执行异常: {e}")

    # ── 自我控制指令 ────────────────────────────────────────────

    # 【兜底保留】THINK 已从提示词协议取消（思考流=无标签裸文本），此注册只为兜底 LLM
    # 自行编造的 <THINK>...</THINK>：识别后跳过执行并把标签剥掉，不让残标签流到可见输出。
    @register_instruction("THINK", description="思考流标记（不执行）",
                          skip_execute=True, priority=5)
    def _cmd_think(self, instr: ParsedInstruction) -> InstructionResult:
        return InstructionResult(instr, True, "思考流标记，不执行")

    @register_instruction("CONTINUE", description="继续自我对话",
                          route_back=True, priority=4)
    def _cmd_continue(self, instr: ParsedInstruction) -> InstructionResult:
        return InstructionResult(instr, True, "继续自我对话", {"action": "continue", "content": instr.payload})


    @register_instruction("COG_ADD", description="向第二层自我核心添加认知",
                          executable=True, on_failure_feedback=True, priority=1,
                          tool={"type": "function", "name": "cog_add",
                                "description": "向自演化层（L2）添加一条新认知（模式）条目。仅在发现元认知、"
                                               "重要新模式、多旧认知合并、或打破统计概率的重要洞察时调用。",
                                "parameters": {"type": "object",
                                               "properties": {"content": {
                                                   "type": "string",
                                                   "description": "新认知（模式）内容，不要带条目ID，系统会自动分配"}},
                                               "required": ["content"]}},
                          tool_args=_args_cog_add)
    def _cmd_update_l2_add(self, instr: ParsedInstruction) -> InstructionResult:
        """进行内容有效性检测，防止占位符被添加"""
        if not instr.payload:
            return InstructionResult(instr, False, "COG_ADD 需要提供添加内容")
        
        # 检测内容是否为无效占位符或分隔符
        # 统一 is_invalid_content 基础检测 + COG_ADD 特有的首尾省略号检查
        _payload_invalid = (
            is_invalid_content(instr.payload) or
            instr.payload.startswith('...') or
            instr.payload.endswith('...')
        )
        
        if _payload_invalid:
            _auto_log(f"[警告] ✗ COG_ADD 内容为无效占位符: '{instr.payload}'", level=logging.WARNING)
            return InstructionResult(instr, False, f"COG_ADD 内容无效（占位符）: {instr.payload}")
        
        self.pm.add_layer2(instr.payload)
        return InstructionResult(instr, True, f"已向第二层自我核心添加：{instr.payload[:80]}")

    @register_instruction("COG_DEL", description="从第二层自我核心删除认知",
                          executable=True, on_failure_feedback=True, priority=2,
                          tool={"type": "function", "name": "cog_del",
                                "description": "从自演化层（L2）软删除失效的认知条目（条目错误/失效/被合并时调用）。",
                                "parameters": {"type": "object",
                                               "properties": {"id": {
                                                   "type": "string",
                                                   "description": "要删除的条目ID（如 L2_001），只允许ID，不要附加任何说明文本"}},
                                               "required": ["id"]}},
                          tool_args=_args_cog_del)
    def _cmd_update_l2_del(self, instr: ParsedInstruction) -> InstructionResult:
        if not instr.payload:
            return InstructionResult(instr, False, "COG_DEL 需要提供删除关键词")

        # 【防静默漏删】del_layer2 只按首个 ID 精确删除：payload 里塞多个 ID（如
        # "L2_001, L2_002"）时只会删掉第一个却报成功。批量删除应由模型并行发起多条
        # cog_del 调用（同一轮可多次调用同一工具），这里明确拒绝并给出改法。
        _ids = re.findall(r'L2_\d+', instr.payload, re.IGNORECASE)
        if len(_ids) > 1:
            return InstructionResult(
                instr, False,
                f"一次只删除一条，检测到 {len(_ids)} 个条目ID（{', '.join(_ids)}）："
                f"请对每个 ID 分别调用 cog_del（同一轮可以发起多条调用）")
        
        # 【修复】检查删除操作是否真正成功，失败时将具体原因（含拒删时的候选 ID）透传给 LLM
        deleted, reason = self.pm.del_layer2(instr.payload)
        
        if deleted:
            return InstructionResult(instr, True, f"已从第二层自我核心删除匹配项：{instr.payload[:80]}")
        else:
            return InstructionResult(instr, False, reason)

    # ── 信息操作指令 ────────────────────────────────────────────
    @register_instruction("MEMO_RD", description="检索历史会话",
                          executable=True, route_back=True, inject_result=True, priority=0,
                          allowed_stages=("chat", "think", "note"),
                          tool={"type": "function", "name": "memo_rd",
                                "description": "检索历史对话（长效记忆）。用户提到“上次/之前/我们聊过/你记得吗”，"
                                               "或需要以往信息才能准确回答、而工作上下文里没有时调用。结果在下一轮以工具回执返回。",
                                "parameters": {"type": "object",
                                               "properties": {
                                                   "query": {"type": "string", "description": "检索关键词或自然语句"},
                                                   "scope": {"type": "string",
                                                             "enum": ["all", "user", "ego"],
                                                             "description": "检索范围：all=用户输入与自我输出（默认）；user=仅用户输入；ego=仅自我输出"}},
                                               "required": ["query"]}},
                          tool_args=_args_memo_rd)
    def _cmd_recall(self, instr: ParsedInstruction) -> InstructionResult:
        if not instr.payload:
            return InstructionResult(instr, False, "MEMO_RD 需要提供检索关键词")
        # 【修复】与 NOTE 系列一致：记忆系统未初始化（Chroma 故障）时返回明确错误而非异常
        if self.mem is None:
            return InstructionResult(instr, False, "记忆系统未初始化")
        
        # 解析角色过滤：@user 或 @ego 前缀
        payload = instr.payload.strip()
        role_filter = None
        m = re.match(r'^@(user|ego)\s+(.+)$', payload, re.DOTALL)
        if m:
            role_filter = "user" if m.group(1) == "user" else "assistant"
            payload = m.group(2).strip()
        
        if not payload:
            return InstructionResult(instr, False, "MEMO_RD 需要提供检索关键词")
        
        # 【修复】传入本轮对话开始时间，过滤掉当前问题本身（刚写入就被检索回来）
        recall_after = self._current_context.get("recall_after")
        results = self.mem.recall(payload, role=role_filter, recall_after=recall_after)
        formatted = self.mem.format_anchors(results, for_llm=True)
        return InstructionResult(instr, True, formatted, {"results": results})      

    @register_instruction("SAY", description="输出内容给用户",
                          output=True, priority=3)
    def _cmd_output(self, instr: ParsedInstruction) -> InstructionResult:
        return InstructionResult(instr, True, instr.payload, {"action": "output", "content": instr.payload})


    # ── 备忘录指令 ────────────────────────────────────────────
    # 协议文案见 prompts.py LAYER1_DEFAULT.rules「（三）备忘录」，已在系统提示词中，
    # 注册时 protocol 留空避免重复注入；加入 INSTRUCTION_TAGS 保持内置清单语义完整。
    # 优先级：NOTE_RD=0（检索优先，与 MEMO_RD 同级）/ NOTE_ADD=1 / NOTE_DEL=2

    # 【降级自愈】payload 格式不合规时 handler 直接报错，失败消息携带完整协议格式，
    # 供 LLM 下一轮按正确结构重新调用（文本标签执行路径已移除，仅工具路径会带结构化参数）
    _NOTE_ADD_FORMAT_HINT = "正确格式：[性质：执行] [触发时间：YYYY-MM-DD-HH:MM] [标题:xxx] [内容:xxx]（备忘类省略触发时间）"

    @register_instruction("NOTE_ADD", description="添加备忘录条目",
                          executable=True, on_failure_feedback=True, priority=1,
                          tool={"type": "function", "name": "note_add",
                                "description": "添加备忘录条目。nature=执行 会在指定时间触发；nature=备忘 不触发，需主动读取。",
                                "parameters": {"type": "object",
                                               "properties": {
                                                   "nature": {"type": "string", "enum": ["执行", "备忘"],
                                                              "description": "执行=定时触发；备忘=仅记录"},
                                                   "title": {"type": "string", "description": "标题（重要事项可在标题注明“重要”）"},
                                                   "content": {"type": "string", "description": "具体内容"},
                                                   "trigger_time": {"type": "string",
                                                                    "description": "触发时间，格式 YYYY-MM-DD-HH:MM。执行类必填且必须晚于最近一条消息的时间戳（建议+30分钟以上）；备忘类留空"}},
                                               "required": ["nature", "title", "content"]}},
                          tool_args=_args_note_add)
    def _cmd_note_add(self, instr: ParsedInstruction) -> InstructionResult:
        """解析 [性质：执行/备忘] [触发时间：] [标题:] [内容:] 并存储"""
        if self.note is None:
            return InstructionResult(instr, False, "备忘录系统未初始化")
        if not instr.payload:
            return InstructionResult(instr, False, f"NOTE_ADD 需要提供 [性质] [标题] [内容] 等字段；{self._NOTE_ADD_FORMAT_HINT}")
        fields = NoteMemory.parse_payload(instr.payload)
        nature = fields["nature"] or "备忘"
        if nature not in ("执行", "备忘"):
            return InstructionResult(instr, False, f"NOTE_ADD 性质无效: {nature}（应为 执行/备忘）")
        if not fields["title"] or not fields["content"]:
            return InstructionResult(instr, False, f"NOTE_ADD 需要提供 [标题] 和 [内容]；{self._NOTE_ADD_FORMAT_HINT}")
        trigger_time = fields["trigger_time"]
        if nature == "执行":
            if not trigger_time:
                return InstructionResult(instr, False, "执行类备忘录需要提供 [触发时间]（格式 YYYY-MM-DD-HH:MM）")
            if not TRIGGER_TIME_RE.match(trigger_time):
                return InstructionResult(instr, False, f"触发时间格式无效: {trigger_time}（应为 YYYY-MM-DD-HH:MM）")
            # 【新增】拒绝过去时间：LLM 误填已过期时间会造成立即意外触发（补录场景不存在，
            # NOTE_ADD 唯一来源是 LLM 自主创建）；失败消息携带实时时间供 LLM 下一轮修正
            from datetime import datetime
            now_str = datetime.now().strftime("%Y-%m-%d-%H:%M")
            if trigger_time <= now_str:
                return InstructionResult(instr, False,
                    f"触发时间 {trigger_time} 早于当前时间 {now_str}，请填写之后的时间")
        # 备忘类不自动触发：LLM 误填 [触发时间]（含格式错误）时置空存储，
        # 避免 NOTE_RD 显示误导性的“触发时间”字段，也杜绝任何触发可能
        ignored_time = trigger_time if nature == "备忘" else ""
        if nature == "备忘":
            trigger_time = ""
        note = self.note.add(nature, fields["title"], fields["content"], trigger_time)
        msg = f"已添加备忘录 {note['id']}（{nature}类）"
        if ignored_time:
            msg += f"；已忽略触发时间 {ignored_time}（备忘类不自动触发）"
        return InstructionResult(instr, True, msg)

    @register_instruction("NOTE_RD", description="读取备忘录条目",
                          executable=True, route_back=True, inject_result=True, priority=0,
                          allowed_stages=("chat", "think", "note"),
                          tool={"type": "function", "name": "note_rd",
                                "description": "读取备忘录条目。query 可为条目ID（如 N_001，返回全部字段）、关键词（返回部分字段）或 LIST（列出全部条目）。",
                                "parameters": {"type": "object",
                                               "properties": {"query": {
                                                   "type": "string",
                                                   "description": "条目ID / 检索关键词 / LIST"}},
                                               "required": ["query"]}},
                          tool_args=_args_note_rd)
    def _cmd_note_rd(self, instr: ParsedInstruction) -> InstructionResult:
        """ID → 完整内容；关键词 → 部分字段；LIST → 全部部分字段"""
        if self.note is None:
            return InstructionResult(instr, False, "备忘录系统未初始化")
        if not instr.payload:
            return InstructionResult(instr, False, "NOTE_RD 需要提供 备忘录ID / 关键词 / LIST")
        keyword = instr.payload.strip()
        if keyword.upper() == "LIST":
            notes = self.note.list_all()
            return InstructionResult(instr, True, self.note.format(notes), {"results": notes})
        if re.match(r"^N_\d+$", keyword, re.IGNORECASE):
            note = self.note.get(keyword)
            if note is None:
                # 【设计】查无此 ID：视为"空检索结果"而非失败（success=True），
                # 由核心循环将"未找到"提示注入下一轮，告知 LLM 检索结果为空
                return InstructionResult(instr, True, f"未找到备忘录条目: {keyword}", {"results": []})
            return InstructionResult(instr, True, self.note.format([note], full=True), {"results": [note]})
        notes = self.note.search(keyword)
        if not notes:
            # 【设计】检索执行成功但结果为空：success=True + "未找到"消息 + 空 results，
            # 核心循环据此将空结果提示注入下一轮——LLM 发起 NOTE_RD 时可能正处于
            # 等待检索结果的挂起状态（未输出 SAY），必须被告知检索结果为空
            return InstructionResult(instr, True, f"未找到与「{keyword}」匹配的备忘录", {"results": []})
        return InstructionResult(instr, True, self.note.format(notes), {"results": notes})

    @register_instruction("NOTE_DEL", description="删除备忘录条目",
                          executable=True, on_failure_feedback=True, priority=2,
                          tool={"type": "function", "name": "note_del",
                                "description": "删除备忘录条目（软删除）。条目失效或被更新、合并时调用。",
                                "parameters": {"type": "object",
                                               "properties": {"id": {
                                                   "type": "string",
                                                   "description": "要删除的条目ID（如 N_001），只允许ID，不要附加任何说明文本"}},
                                               "required": ["id"]}},
                          tool_args=_args_note_del)
    def _cmd_note_del(self, instr: ParsedInstruction) -> InstructionResult:
        """仅允许纯 ID（协议约束：不携带注解文本）"""
        if self.note is None:
            return InstructionResult(instr, False, "备忘录系统未初始化")
        if not instr.payload:
            return InstructionResult(instr, False, "NOTE_DEL 需要提供备忘录 ID")
        note_id = instr.payload.strip()
        if not re.match(r"^N_\d+$", note_id, re.IGNORECASE):
            return InstructionResult(instr, False, "NOTE_DEL 只允许使用条目 ID（如 N_001），不要添加注解文本")
        deleted, reason = self.note.delete(note_id)
        return InstructionResult(instr, deleted, reason)

    # ── 联网检索指令 ────────────────────────────────────────────
    # 协议文案见 prompts.py LAYER1_DEFAULT.rules「（四）联网检索」，注册时 protocol 留空避免重复注入。
    # 【共享预算】与 MEMO_RD / NOTE_RD 共用轮次限额（循环兜底防检索空转），不单独计数。
    # 【失败自愈】on_failure_feedback 将人话失败原因（未配 Key / 超时 / 配额）回注下一轮。
    # 【无转译】payload 由工具参数直接拼出（结构化字段），不经过自然语言归一化层。
    # 【阶段门控】allowed_stages=("chat", "think", "note")：检索结果须回注下一轮方能被消费。
    # chat/think/note 均走 EgoLoopRunner.run 事件通道回注；冷启动/预热为直 execute() 后丢弃
    # 结果，故这些阶段由 execute() 统一静默跳过（不做无谓网络请求/配额消耗，也不产生告警噪音）。
    @register_instruction("WEB_SRCH", description="联网检索（Tavily）",
                          executable=True, route_back=True, inject_result=True,
                          on_failure_feedback=True, priority=0,
                          allowed_stages=("chat", "think", "note"),
                          tool={"type": "function", "name": "web_srch",
                                "description": "联网检索外部信息（新闻、天气、价格、最新版本、公开资料等）。"
                                               "结果在下一轮以工具回执返回，同一轮不得重复发起相同检索。",
                                "parameters": {"type": "object",
                                               "properties": {"query": {
                                                   "type": "string",
                                                   "description": "精炼的检索关键词，不要附加口语化赘述或其它指令"}},
                                               "required": ["query"]}},
                          tool_args=_args_web_srch)
    def _cmd_web_search(self, instr: ParsedInstruction) -> InstructionResult:
        if not instr.payload or not instr.payload.strip():
            return InstructionResult(instr, False, "WEB_SRCH 需要提供检索关键词")
        # 【降级】导入/执行异常由 execute() 的兜底逻辑转失败结果，不向上传播
        from agent.web_search import search
        ok, message, results = search(instr.payload.strip())
        if not ok:
            return InstructionResult(instr, False, message)
        return InstructionResult(instr, True, message, {"results": results})