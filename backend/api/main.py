"""
UniPath 多 Agent 留学申请系统 — FastAPI 入口

启动时打印小熊饼干图案。
所有核心组件在 lifespan 中初始化，通过环境变量配置。
"""
import asyncio
import json
import logging
import os
import pathlib
import sys
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse


_ROOT = str(pathlib.Path(__file__).parent.parent.resolve())
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response, UploadFile, File, Form, Query
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

load_dotenv()

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BANNER = r"""
    ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ
   ╔══════════════════════╗
   ║   UniPath  V1        ║
   ║   留学申请 AI 系统    ║
   ╚══════════════════════╝
    ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ
"""

# ── 全局组件（lifespan 中初始化）─────────────────────────────────────────────
_orchestrator = None
_memory       = None
_tool_manager = None
_monitor      = None
_evaluator    = None
_skill_manager = None
_admission_knowledge = None
_rag_enabled = False
_rag_min_similarity = 0.30
_rag_query_rewrite_enabled = True
_rag_llm_rerank_enabled = True
_demo_rag_policy = None

def _anthropic_cfg() -> Dict[str, Any]:
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if not key:
        raise RuntimeError("未设置 ANTHROPIC_API_KEY")
    cfg: Dict[str, Any] = {
        "api_key":  key,
        "model":    os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022").strip(),
    }
    base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip()
    if base_url:
        cfg["base_url"] = base_url
    return cfg


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _orchestrator, _memory, _tool_manager, _monitor, _evaluator, _skill_manager
    global _admission_knowledge, _rag_enabled, _rag_min_similarity, _demo_rag_policy
    global _rag_query_rewrite_enabled, _rag_llm_rerank_enabled

    print(BANNER, flush=True)

    from agents.agent_orchestrator import AgentOrchestrator, Request
    from core.intent_recognizer import IntentRecognizer
    from evaluation.evaluator import EndToEndEvaluator
    from mcp.admission_knowledge import AdmissionKnowledgeBase
    from mcp.tool_manager import MCPToolManager, Tool
    from memory.conversation_memory import MemoryManager
    from monitor.performance_monitor import PerformanceMonitor
    from core.skill_loader import SkillManager
    from core.demo_rag import DemoRagPolicy

    cfg = _anthropic_cfg()
    logger.info(f"模型: {cfg['model']}  base_url: {cfg.get('base_url', '(官方)')}")

    # 意图识别器（Orchestrator 内部也会创建，这里单独暴露给 Evaluator）
    recognizer = IntentRecognizer(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    # Skills：启动时从目录加载业务能力说明，并在 Agent 调用 LLM 时动态注入。
    skills_dir = os.getenv("UNIPATH_SKILLS_DIR", str(pathlib.Path(_ROOT) / "skills"))
    _skill_manager = SkillManager(
        root_dir=skills_dir,
        max_prompt_chars=int(os.getenv("UNIPATH_SKILLS_MAX_PROMPT_CHARS", "5000")),
    )
    _skill_manager.load()

    # Agent 编排器
    _orchestrator = AgentOrchestrator(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        skill_manager=_skill_manager,
    )

    # 记忆管理器（Redis 工作记忆 + ChromaDB 情景记忆/用户画像）
    _memory = MemoryManager(
        redis_url=os.getenv("REDIS_URL", "redis://redis:6379/0"),
        chroma_host=os.getenv("CHROMA_HOST", "chromadb"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/app/data/chroma"),
        chroma_storage_mode=os.getenv("MEMORY_STORAGE_MODE", "local"),
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    # MCP 工具管理器 + RAG 知识库（基于 ChromaDB 的真实检索）
    _tool_manager = MCPToolManager(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )
    _rag_enabled = os.getenv("RAG_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
    _rag_min_similarity = max(0.0, min(1.0, float(os.getenv("RAG_MIN_SIMILARITY", "0.30"))))
    _rag_query_rewrite_enabled = os.getenv("RAG_QUERY_REWRITE_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
    _rag_llm_rerank_enabled = os.getenv("RAG_LLM_RERANK_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
    _demo_rag_policy = DemoRagPolicy()
    kb = AdmissionKnowledgeBase(
        chroma_host=os.getenv("CHROMA_HOST", "chromadb"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/app/data/chroma"),
        collection_name=os.getenv("RAG_COLLECTION", "admission_knowledge"),
        storage_mode=os.getenv("RAG_STORAGE_MODE", "server"),
        load_default_docs=False,
        chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "100")),
    )
    _admission_knowledge = kb
    logger.info(
        "RAG status: enabled=%s available=%s storage_mode=%s collection=%s total_chunks=%s",
        _rag_enabled,
        kb.available,
        kb.storage_mode,
        kb.collection_name,
        await kb.doc_count_async(),
    )

    def knowledge_fallback(params: Dict[str, Any], context: Optional[Dict[str, Any]], error: str):
        # P0 安全隔离：降级文本不能伪装成真实知识，也不能计入 knowledge_used。
        return []

    _tool_manager.register(Tool(
        name="knowledge_search",
        description="搜索知识库（基于 ChromaDB 向量检索）",
        handler=kb.search_handler,
        schema={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer"},
                "filters": {"type": "object"},
                "requested_intake": {"type": "string"},
                "threshold_version": {"type": "string"},
            },
            "required": ["query"],
        },
        cache_ttl=300.0,
        supports_rerank=True,
        fallback=knowledge_fallback,
    ))

    # 性能监控（可选启动 Prometheus）
    prom_port = int(os.getenv("PROMETHEUS_PORT", "0")) or None
    _monitor = PerformanceMonitor(
        orchestrator=_orchestrator,
        tool_manager=_tool_manager,
        interval_s=float(os.getenv("MONITOR_INTERVAL", "10")),
        webhook_url=os.getenv("ALERT_WEBHOOK_URL") or None,
        prometheus_port=prom_port,
    )
    await _monitor.start()

    # 评测器
    _evaluator = EndToEndEvaluator(
        orchestrator=_orchestrator,
        recognizer=recognizer,
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        baseline_path=os.getenv("EVAL_BASELINE_PATH", "/app/data/eval/unipath_v1_baseline.json"),
    )

    logger.info("UniPath 已就绪")
    yield

    await _monitor.stop()
    if _memory is not None:
        await _memory.close()
    logger.info("UniPath 已关闭")


# ── FastAPI ───────────────────────────────────────────────────────────────────
app = FastAPI(
    title="UniPath 多 Agent 留学申请系统",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 请求/响应模型 ─────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message:     str
    user_id:     str = "anonymous"
    conv_id:     Optional[str] = None


class ChatResponse(BaseModel):
    conv_id:     str
    response:    str
    intent:      str
    intent_group: str = "other"
    agent_type:  str
    agent_types: List[str] = Field(default_factory=list)
    primary_agent: str = ""
    supporting_agents: List[str] = Field(default_factory=list)
    routing_reason: str = ""
    routing_confidence: float = 0.0
    escalated:   bool
    latency_ms:  float
    knowledge_used: bool = False
    rag_status: str = "disabled"
    knowledge_warning: str = ""
    knowledge_sources: List[Dict[str, Any]] = Field(default_factory=list)
    supported_scope: Dict[str, Any] = Field(default_factory=dict)
    entities: Dict[str, List[str]] = Field(default_factory=dict)
    intent_confidence: float = 0.0
    intent_source_scores: Dict[str, float] = Field(default_factory=dict)


# ── 路由 ──────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    return {"status": "ok", "agents": _orchestrator.get_stats()}


@app.get("/skills", tags=["Skills"])
async def skills_summary():
    """查看当前已加载的 Skills，便于确认热加载结果和排查解析错误。"""
    if _skill_manager is None:
        raise HTTPException(503, "Skills 未初始化")
    return _skill_manager.summary()


@app.post("/skills/reload", tags=["Skills"])
async def reload_skills():
    """运行时重新扫描 Skill 目录，不需要重启服务。"""
    if _skill_manager is None:
        raise HTTPException(503, "Skills 未初始化")
    _skill_manager.reload()
    if _orchestrator is not None:
        _orchestrator.set_skill_manager(_skill_manager)
    return _skill_manager.summary()


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    主对话接口。完整流程：
      记忆读取 → 意图识别 → Agent 路由 → 执行 → 记忆写入
    """
    if _orchestrator is None or _memory is None:
        raise HTTPException(503, "服务未就绪")

    from agents.agent_orchestrator import Request as OrcReq
    from memory.conversation_memory import MsgRole

    conv_id = req.conv_id or str(uuid.uuid4())

    # 1. 读取记忆上下文
    mem_ctx = await _memory.get_context(req.user_id, conv_id, query=req.message)

    # 2. 构建编排请求（含对话历史，用于意图识别上下文）
    history = [
        {"role": m.role.value, "content": m.content}
        for m in mem_ctx.recent_messages[-5:]
    ] if mem_ctx.recent_messages else None

    intent_result = await _orchestrator.recognize_intent(req.message, history=history)
    knowledge = await _build_knowledge_context(req.message, intent=intent_result.intent)
    knowledge_text = knowledge["text"]
    context_parts = [mem_ctx.to_prompt_text()]
    if knowledge_text:
        context_parts.append(knowledge_text)
    full_context = "\n\n".join(part for part in context_parts if part)

    orch_req = OrcReq(
        message=req.message,
        user_id=req.user_id,
        conv_id=conv_id,
        context=full_context,
        history=history,
        entities=intent_result.entities,
        intent=intent_result.intent,
        intent_group=intent_result.intent_group,
        urgency=intent_result.urgency,
        intent_confidence=intent_result.confidence,
    )

    # 3. 执行
    result = await _orchestrator.run(orch_req)

    # 4. 写入记忆
    final_response = knowledge.get("response_override") or result.response
    await _memory.add_message(req.user_id, conv_id, MsgRole.USER, req.message)
    await _memory.add_message(req.user_id, conv_id, MsgRole.ASSISTANT, final_response)

    # 5. 异步更新用户画像（不阻塞响应）
    asyncio.create_task(_memory.update_profile(req.user_id, conv_id))

    return ChatResponse(
        conv_id=conv_id,
        response=final_response,
        intent=result.intent.value if result.intent else "other",
        intent_group=intent_result.intent_group,
        agent_type=result.agent_type.value,
        agent_types=[agent_type.value for agent_type in result.agent_types],
        primary_agent=result.primary_agent.value if result.primary_agent else result.agent_type.value,
        supporting_agents=[agent_type.value for agent_type in result.supporting_agents],
        routing_reason=result.routing_reason,
        routing_confidence=result.routing_confidence,
        escalated=result.escalated,
        latency_ms=round(result.latency_ms, 1),
        knowledge_used=knowledge["used"],
        rag_status=knowledge["status"],
        knowledge_warning=knowledge["warning"],
        knowledge_sources=knowledge["sources"],
        supported_scope=knowledge["scope"],
        entities=intent_result.entities,
        intent_confidence=round(intent_result.confidence, 4),
        intent_source_scores=intent_result.source_scores,
    )


async def _build_knowledge_context(message: str, intent=None, top_k: int = 3) -> Dict[str, Any]:
    """按 Demo 白名单做确定性检索；学校、年份和主题均通过后才访问 Chroma。"""
    empty = {"text": "", "used": False, "status": "disabled", "warning": "",
             "sources": [], "scope": _supported_scope(), "response_override": ""}
    if _demo_rag_policy is None or _admission_knowledge is None:
        return empty
    plan = _demo_rag_policy.plan(message, intent, _rag_enabled)
    plan["scope"] = _supported_scope()
    empty.update({"status": plan["reason"], "warning": plan["warning"], "scope": plan["scope"]})
    if not plan["allowed"]:
        if plan["reason"] in {
            "out_of_domain", "out_of_scope_school", "out_of_scope_intake", "out_of_scope_topic",
        }:
            empty["response_override"] = plan["warning"]
        return empty

    try:
        governed_by_school = []
        for school, query in zip(plan["schools"], plan["queries"]):
            filters = {"university": school, "intake": plan["intake"],
                       "document_type": plan["document_type"]}
            candidates = await _admission_knowledge.search_async(query, top_k=8, filters=filters)
            governed = _admission_knowledge.build_search_response(
                query=query, candidates=candidates, top_k=top_k,
                requested_intake=plan["intake"], min_similarity=_rag_min_similarity,
            )
            governed_by_school.append((school, governed))

        missing = [school for school, result in governed_by_school if not result["results"]]
        if missing:
            empty.update({"status": "insufficient",
                          "warning": f"当前知识库暂未收录 {', '.join(missing)} 的该主题，不能用另一所学校资料代替。",
                          "response_override": f"当前知识库暂未收录 {', '.join(missing)} 的该主题，暂时无法进行可靠比较。"})
            return empty

        parts = ["[UniPath Demo 已核验知识资料]"]
        sources_by_id: Dict[str, Dict[str, Any]] = {}
        for school, result in governed_by_school:
            parts.append(f"学校: {school}；适用入学年份: {plan['intake']}；资料类型: {plan['document_type']}")
            for item in result["results"]:
                parts.append(f"标题: {item['title']}\n内容: {item['content'][:800]}")
            for source in result["sources"]:
                sources_by_id[source["document_id"]] = {
                    **{key: source.get(key, "") for key in (
                        "document_id", "title", "university", "programme", "intake",
                        "document_type", "source_url", "source_type", "retrieved_at",
                    )},
                    "score": source.get("highest_score", 0.0),
                }
        parts.append(
            "回答规则：具体事实只能依据上述资料；不得把2026资料写成其他年份要求；"
            "不得编造学费、截止日期、奖学金、文书要求或录取概率；未提供的事实明确说知识库未收录；"
            "注明适用intake；回答末尾只列来源标题，不输出或编造URL，URL由前端来源卡片展示。"
        )
        return {"text": "\n\n".join(parts), "used": True, "status": "grounded",
                "warning": plan["warning"], "sources": list(sources_by_id.values()),
                "scope": plan["scope"], "response_override": ""}
    except Exception as ex:
        logger.warning("Demo RAG context unavailable: %s", type(ex).__name__)
        empty.update({"status": "unavailable", "warning": "Demo知识库暂时不可用，本次未引用院校资料。"})
        return empty


def _should_use_knowledge(message: str, intent=None) -> bool:
    """兼容检查函数；真实范围决策由 DemoRagPolicy 完成。"""
    return bool(_demo_rag_policy and _demo_rag_policy.plan(message, intent, _rag_enabled)["allowed"])


def _supported_scope() -> Dict[str, Any]:
    if _demo_rag_policy is None:
        return {}
    programmes = []
    if _admission_knowledge is not None and _admission_knowledge.available:
        try:
            programmes = sorted({item["metadata"].get("programme", "")
                                 for item in _admission_knowledge.list_documents(limit=100)["items"]
                                 if item["metadata"].get("programme")})
        except Exception:
            programmes = []
    return _demo_rag_policy.public_scope(programmes)


@app.get("/demo/scope", tags=["Demo"])
async def demo_scope():
    return _supported_scope()


@app.get("/monitor")
async def monitor_summary():
    """实时监控摘要：Agent 成功率、工具统计、告警、优化建议。"""
    if _monitor is None:
        raise HTTPException(503, "服务未就绪")
    return _monitor.summary()


@app.get("/metrics")
async def prometheus_metrics():
    """Prometheus 指标入口。"""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


class SourceType(str, Enum):
    OFFICIAL = "official"
    GOVERNMENT = "government"
    UNIVERSITY_PDF = "university_pdf"
    USER_PROVIDED = "user_provided"
    MANUAL = "manual"


class DocumentType(str, Enum):
    ENTRY_REQUIREMENTS = "entry_requirements"
    PROGRAMME_OVERVIEW = "programme_overview"
    DEADLINE = "deadline"
    TUITION = "tuition"
    SCHOLARSHIP = "scholarship"
    LANGUAGE_REQUIREMENTS = "language_requirements"
    CURRICULUM = "curriculum"
    VISA = "visa"
    WRITING_REQUIREMENT = "writing_requirement"
    GENERAL_GUIDANCE = "general_guidance"
    OTHER = "other"


class KnowledgeDocumentInput(BaseModel):
    """外部可提交的留学知识文档；ID、哈希和时间字段只能由服务端生成。"""
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=300)
    content: str = Field(min_length=1, max_length=1_000_000)
    university: str = Field(default="", max_length=300)
    programme: str = Field(default="", max_length=300)
    country: str = Field(default="", max_length=120)
    degree: str = Field(default="", max_length=120)
    intake: str = Field(default="", max_length=50)
    document_type: DocumentType = DocumentType.OTHER
    source_url: str = Field(default="", max_length=2000)
    source_type: SourceType = SourceType.MANUAL
    retrieved_at: str = Field(default="", max_length=40)
    language: str = Field(default="", max_length=30)

    @field_validator(
        "title", "content", "university", "programme", "country", "degree",
        "intake", "source_url", "retrieved_at", "language", mode="before",
    )
    @classmethod
    def strip_text(cls, value):
        return "" if value is None else str(value).strip()

    @field_validator("title", "content")
    @classmethod
    def required_not_blank(cls, value: str):
        if not value:
            raise ValueError("不能为空")
        return value

    @field_validator("retrieved_at")
    @classmethod
    def validate_retrieved_at(cls, value: str):
        if not value:
            return ""
        try:
            datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            try:
                date.fromisoformat(value)
            except ValueError as ex:
                raise ValueError("必须是 ISO 日期或时间格式") from ex
        return value

    @model_validator(mode="after")
    def validate_source(self):
        trusted = {SourceType.OFFICIAL, SourceType.GOVERNMENT, SourceType.UNIVERSITY_PDF}
        if self.source_type in trusted:
            parsed = urlparse(self.source_url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError("official、government 或 university_pdf 必须提供合法的 http/https source_url")
        elif self.source_url:
            parsed = urlparse(self.source_url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError("source_url 必须是合法的 http/https URL")
        return self


class BatchDocInput(BaseModel):
    documents: List[KnowledgeDocumentInput] = Field(min_length=1, max_length=100)


class KnowledgeSearchFilters(BaseModel):
    """只允许业务元数据精确筛选；客户端不能指定 collection。"""
    model_config = ConfigDict(extra="forbid")
    university: str = Field(default="", max_length=300)
    programme: str = Field(default="", max_length=300)
    country: str = Field(default="", max_length=120)
    degree: str = Field(default="", max_length=120)
    intake: str = Field(default="", max_length=50)
    document_type: str = Field(default="", max_length=80)
    source_type: str = Field(default="", max_length=80)
    language: str = Field(default="", max_length=30)


class KnowledgeSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    filters: KnowledgeSearchFilters = Field(default_factory=KnowledgeSearchFilters)
    requested_intake: str = Field(default="", max_length=50)

    @field_validator("query", "requested_intake", mode="before")
    @classmethod
    def strip_search_text(cls, value):
        return "" if value is None else str(value).strip()


class EvalIntentInput(BaseModel):
    """意图识别评测用例。"""
    message: str
    expected_intent: str
    context: Optional[Dict[str, Any]] = None


class EvalDialogInput(BaseModel):
    """对话质量评测用例。question 单轮，turns 多轮。"""
    question: Optional[str] = None
    turns: Optional[List[str]] = None
    user_id: Optional[str] = None
    conv_id: Optional[str] = None


class EvalRunInput(BaseModel):
    """评测请求。为空时使用内置默认用例。"""
    intent_cases: Optional[List[EvalIntentInput]] = None
    dialog_cases: Optional[List[EvalDialogInput]] = None


def _kb_or_503():
    if _admission_knowledge is None or not _admission_knowledge.available:
        raise HTTPException(503, "留学知识库暂时不可用")
    return _admission_knowledge


def _document_payload(document: KnowledgeDocumentInput) -> Dict[str, Any]:
    return document.model_dump(mode="json")


def _invalidate_knowledge_cache() -> None:
    if _tool_manager is not None:
        _tool_manager.invalidate_cache("knowledge_search")


def _knowledge_error(ex: Exception):
    from mcp.admission_knowledge import DocumentConflictError, DocumentNotFoundError, KnowledgeUnavailableError
    if isinstance(ex, DocumentConflictError):
        raise HTTPException(409, detail={
            "message": str(ex),
            "reason": ex.reason,
            "existing_document_id": ex.document_id,
        })
    if isinstance(ex, DocumentNotFoundError):
        raise HTTPException(404, str(ex))
    if isinstance(ex, KnowledgeUnavailableError):
        raise HTTPException(503, "留学知识库暂时不可用")
    logger.exception("知识库操作失败")
    raise HTTPException(500, "知识库操作失败，请稍后重试")


async def _run_knowledge_search(body: KnowledgeSearchRequest) -> Dict[str, Any]:
    if _admission_knowledge is None or _tool_manager is None:
        return _admission_knowledge.unavailable_search_response(body.query) if _admission_knowledge else {
            "query": body.query, "rag_status": "unavailable",
            "knowledge_warning": "留学知识库暂时不可用，请稍后重试。",
            "results": [], "sources": [], "total_candidates": 0, "returned_count": 0,
        }
    if not _admission_knowledge.available:
        return _admission_knowledge.unavailable_search_response(body.query)

    filters = {key: value for key, value in body.filters.model_dump().items() if value}
    recall_k = min(80, max(body.top_k * 4, 20))
    result = await _tool_manager.search_with_rewrite(
        "knowledge_search",
        body.query,
        top_k=recall_k,
        extra_params={
            "filters": filters,
            "requested_intake": body.requested_intake,
            "threshold_version": f"cosine-v1:{_rag_min_similarity:.4f}",
        },
        enable_rewrite=_rag_query_rewrite_enabled,
        enable_rerank=_rag_llm_rerank_enabled,
    )
    if result.error and not result.data:
        return _admission_knowledge.unavailable_search_response(body.query)
    return _admission_knowledge.build_search_response(
        query=body.query,
        candidates=result.data if isinstance(result.data, list) else [],
        top_k=body.top_k,
        requested_intake=body.requested_intake,
        min_similarity=_rag_min_similarity,
    )


@app.post("/knowledge/search", tags=["知识库"])
async def search_admission_knowledge(body: KnowledgeSearchRequest):
    """只检索 admission_knowledge，并返回可信度、时效和去重来源。"""
    return await _run_knowledge_search(body)


@app.post("/search", tags=["知识库"])
async def legacy_search(
    query: str = Query(..., min_length=1, max_length=1000),
    top_k: int = Query(5, ge=1, le=20),
    topK: Optional[int] = Query(None, ge=1, le=20),
):
    """兼容旧调用；topK 与 top_k 都可用，返回与新检索接口相同的治理结构。"""
    return await _run_knowledge_search(KnowledgeSearchRequest(query=query, top_k=topK or top_k))


@app.post("/knowledge/documents", status_code=201, tags=["知识库"])
async def create_knowledge_document(body: KnowledgeDocumentInput):
    """新增一篇留学知识文档。collection、ID、哈希和时间均由服务端控制。"""
    try:
        result = await _kb_or_503().create_document_async(_document_payload(body))
        _invalidate_knowledge_cache()
        return {"status": "created", **result}
    except HTTPException:
        raise
    except Exception as ex:
        _knowledge_error(ex)


@app.post("/knowledge/add", tags=["知识库"])
async def add_knowledge(body: BatchDocInput):
    """兼容批量新增；每篇分别返回 created、conflict 或 failed。"""
    results = await _kb_or_503().create_documents([_document_payload(item) for item in body.documents])
    if any(item["status"] == "created" for item in results):
        _invalidate_knowledge_cache()
    return {
        "results": results,
        "created": sum(item["status"] == "created" for item in results),
        "conflicts": sum(item["status"] == "conflict" for item in results),
        "failed": sum(item["status"] == "failed" for item in results),
    }


@app.get("/knowledge/documents", tags=["知识库"])
async def list_knowledge_documents(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    university: str = "",
    programme: str = "",
    country: str = "",
    intake: str = "",
    document_type: str = "",
    source_type: str = "",
):
    filters = {
        "university": university, "programme": programme, "country": country,
        "intake": intake, "document_type": document_type, "source_type": source_type,
    }
    try:
        return await _kb_or_503().list_documents_async(limit=limit, offset=offset, filters=filters)
    except HTTPException:
        raise
    except Exception as ex:
        _knowledge_error(ex)


@app.get("/knowledge/documents/{document_id}", tags=["知识库"])
async def get_knowledge_document(document_id: str):
    try:
        return await _kb_or_503().get_document_async(document_id)
    except HTTPException:
        raise
    except Exception as ex:
        _knowledge_error(ex)


@app.put("/knowledge/documents/{document_id}", tags=["知识库"])
async def update_knowledge_document(document_id: str, body: KnowledgeDocumentInput):
    try:
        result = await _kb_or_503().update_document_async(document_id, _document_payload(body))
        _invalidate_knowledge_cache()
        return {"status": "updated", **result}
    except HTTPException:
        raise
    except Exception as ex:
        _knowledge_error(ex)


@app.delete("/knowledge/documents/{document_id}", tags=["知识库"])
async def delete_knowledge_document(document_id: str):
    try:
        count = await _kb_or_503().delete_document_async(document_id)
        _invalidate_knowledge_cache()
        return {"status": "deleted", "document_id": document_id, "deleted_chunks": count}
    except HTTPException:
        raise
    except Exception as ex:
        _knowledge_error(ex)


@app.post("/knowledge/upload", tags=["知识库"])
async def upload_knowledge(
    file: UploadFile = File(...),
    title: str = Form(""), university: str = Form(""), programme: str = Form(""),
    country: str = Form(""), degree: str = Form(""), intake: str = Form(""),
    document_type: str = Form("other"), source_url: str = Form(""),
    source_type: str = Form("manual"), retrieved_at: str = Form(""), language: str = Form(""),
):
    """上传 JSON、Markdown 或 TXT；文件内容只作为文本解析，不会执行。"""
    filename = pathlib.Path(file.filename or "upload").name
    suffix = pathlib.Path(filename).suffix.lower()
    allowed_mimes = {
        ".json": {"application/json", "text/json"},
        ".md": {"text/markdown", "text/plain"},
        ".txt": {"text/plain"},
    }
    if suffix not in allowed_mimes:
        raise HTTPException(415, "仅支持 .json、.md 和 .txt 文件")
    if (file.content_type or "").split(";", 1)[0].lower() not in allowed_mimes[suffix]:
        raise HTTPException(415, f"文件 MIME 类型与 {suffix} 不匹配")

    raw = await file.read()
    if not raw:
        raise HTTPException(422, "上传文件不能为空")
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(413, "文件大小超过 10MB 限制")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(422, "文件必须使用 UTF-8 编码")
    if not text.strip():
        raise HTTPException(422, "上传文件没有有效文本内容")

    try:
        if suffix == ".json":
            parsed = json.loads(text)
            values = parsed if isinstance(parsed, list) else [parsed]
            if not all(isinstance(value, dict) for value in values):
                raise HTTPException(422, "JSON 必须是文档对象或文档对象数组")
            documents = [KnowledgeDocumentInput.model_validate(value) for value in values]
        else:
            safe_title = title.strip() or pathlib.Path(filename).stem[:300]
            documents = [KnowledgeDocumentInput.model_validate({
                "title": safe_title, "content": text, "university": university,
                "programme": programme, "country": country, "degree": degree,
                "intake": intake, "document_type": document_type, "source_url": source_url,
                "source_type": source_type, "retrieved_at": retrieved_at, "language": language,
            })]
    except json.JSONDecodeError:
        raise HTTPException(422, "JSON 文件格式无效")
    except ValidationError as ex:
        raise HTTPException(422, detail=ex.errors(include_url=False))

    results = await _kb_or_503().create_documents([_document_payload(item) for item in documents])
    if any(item["status"] == "created" for item in results):
        _invalidate_knowledge_cache()
    return {
        "filename": filename,
        "results": results,
        "created": sum(item["status"] == "created" for item in results),
        "conflicts": sum(item["status"] == "conflict" for item in results),
        "failed": sum(item["status"] == "failed" for item in results),
    }


@app.get("/knowledge/stats", tags=["知识库"])
async def knowledge_stats():
    """查看 admission_knowledge 的安全状态，不返回内容、密钥或本地路径。"""
    if _admission_knowledge is None:
        raise HTTPException(503, "知识库未初始化")
    status = _admission_knowledge.status()
    return {
        "rag_enabled": _rag_enabled,
        **status,
        # 保留 V1 前端读取的兼容字段。
        "total_chunks": status["chunk_count"],
    }


@app.post("/eval/run")
async def run_eval(body: Optional[EvalRunInput] = None):
    """运行内置评测用例，返回评测报告。"""
    if _evaluator is None:
        raise HTTPException(503, "服务未就绪")
    from evaluation.evaluator import DEFAULT_DIALOG_CASES, DEFAULT_INTENT_CASES, IntentTestCase

    if body and body.intent_cases is not None:
        intent_cases = [
            IntentTestCase(
                message=c.message,
                expected_intent=c.expected_intent,
                context=c.context,
            )
            for c in body.intent_cases
        ]
    else:
        intent_cases = DEFAULT_INTENT_CASES

    if body and body.dialog_cases is not None:
        dialog_cases = [
            c.model_dump(exclude_none=True)
            for c in body.dialog_cases
        ]
    else:
        dialog_cases = DEFAULT_DIALOG_CASES

    report = await _evaluator.run(
        intent_cases=intent_cases,
        dialog_cases=dialog_cases,
    )
    return {
        "pass_rate":       report.pass_rate,
        "total":           report.total,
        "passed":          report.passed,
        "avg_scores":      report.avg_scores,
        "regressions":     report.regressions,
        "recommendations": report.recommendations,
        "results": [
            {
                "test_id": r.test_id,
                "passed": r.passed,
                "scores": r.scores,
                "detail": r.detail,
                "metadata": r.metadata,
            }
            for r in report.results
        ],
    }


# ── 交互式 CLI ────────────────────────────────────────────────────────────────
async def _cli():
    print(BANNER)
    print("UniPath CLI — 输入 quit 退出\n")

    from agents.agent_orchestrator import AgentOrchestrator, Request
    from memory.conversation_memory import MemoryManager, MsgRole
    from core.skill_loader import SkillManager

    cfg = _anthropic_cfg()
    skill_manager = SkillManager(
        root_dir=os.getenv("UNIPATH_SKILLS_DIR", str(pathlib.Path(_ROOT) / "skills")),
        max_prompt_chars=int(os.getenv("UNIPATH_SKILLS_MAX_PROMPT_CHARS", "5000")),
    )
    skill_manager.load()
    orch = AgentOrchestrator(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        skill_manager=skill_manager,
    )
    mem  = MemoryManager(
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        chroma_host=os.getenv("CHROMA_HOST", "localhost"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/tmp/chroma"),
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    user_id, conv_id = "cli_user", str(uuid.uuid4())

    while True:
        try:
            msg = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见 ʕ•ᴥ•ʔ")
            break
        if not msg or msg.lower() in ("quit", "exit", "退出"):
            print("再见 ʕ•ᴥ•ʔ")
            break

        ctx = await mem.get_context(user_id, conv_id, query=msg)
        history = [
            {"role": m.role.value, "content": m.content}
            for m in ctx.recent_messages[-5:]
        ] if ctx.recent_messages else None
        req = Request(message=msg, user_id=user_id, conv_id=conv_id, context=ctx.to_prompt_text(), history=history)
        result = await orch.run(req)

        await mem.add_message(user_id, conv_id, MsgRole.USER, msg)
        await mem.add_message(user_id, conv_id, MsgRole.ASSISTANT, result.response)

        print(f"\nUniPath [{result.agent_type.value}]: {result.response}\n")

    await mem.close()


if __name__ == "__main__":
    if "--cli" in sys.argv:
        asyncio.run(_cli())
    else:
        uvicorn.run(
            "api.main:app",
            host=os.getenv("API_HOST", "0.0.0.0"),
            port=int(os.getenv("API_PORT", "8000")),
            reload=os.getenv("APP_ENV") == "development",
        )
