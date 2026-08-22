"""
亮点：多 Agent 路由与编排

核心问题：多 Agent 情况下如何做 Routing？

路由策略（三层决策）：
  1. 意图路由 —— 根据 IntentCategory 直接映射到专属 Agent
  2. 性能路由 —— 同类 Agent 有多个时，选成功率最高、延迟最低的
  3. 降级路由 —— 专属 Agent 不可用时，自动降级到 PlanningAgent

并行协作：
  - 复杂问题（如"选校 + 文书"）可同时派发给多个 Agent
  - 结果由 Orchestrator 合并后返回

升级机制：
  - Agent 置信度低于阈值 → 自动升级到更高级 Agent 或转人工
"""
import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from anthropic import AsyncAnthropic

from core.intent_recognizer import IntentCategory, IntentRecognizer, UrgencyLevel
from core.llm_utils import extract_text_content

logger = logging.getLogger(__name__)


# ── 数据结构 ──────────────────────────────────────────────────────────────────

class AgentType(Enum):
    PLANNING = "planning"
    SCHOOL = "school"
    WRITING = "writing"
    ESCALATION = "escalation"


@dataclass
class AgentStats:
    """Agent 运行时统计，供 Monitor 和路由决策使用。"""
    total:     int   = 0
    success:   int   = 0
    total_ms:  float = 0.0
    monitor_penalty: float = 0.0

    @property
    def success_rate(self) -> float:
        return self.success / self.total if self.total else 1.0

    @property
    def avg_ms(self) -> float:
        return self.total_ms / self.total if self.total else 0.0

    def routing_score(self) -> float:
        """路由评分：成功率高、延迟低的 Agent 得分高。"""
        latency_score = 1.0 / (1.0 + self.avg_ms / 1000)
        base_score = self.success_rate * 0.7 + latency_score * 0.3
        return base_score * max(0.0, 1.0 - self.monitor_penalty)


@dataclass
class AgentResponse:
    agent_type:  AgentType
    content:     str
    success:     bool
    confidence:  float = 1.0
    latency_ms:  float = 0.0
    escalate:    bool  = False   # 是否需要升级


@dataclass
class Request:
    message:     str
    user_id:     str
    conv_id:     str
    context:     str = ""        # 来自 MemoryManager 的格式化上下文
    history:     Optional[List[Dict[str, str]]] = None  # 对话历史，传给意图识别
    entities:    Dict[str, List[str]] = field(default_factory=dict)
    intent:      Optional[IntentCategory] = None
    intent_group: Optional[str] = None
    urgency:     Optional[UrgencyLevel]   = None
    intent_confidence: float = 1.0
    request_id:  str = field(default_factory=lambda: str(uuid.uuid4())[:8])


@dataclass
class OrchestratorResult:
    request_id:  str
    response:    str
    agent_type:  AgentType
    intent:      Optional[IntentCategory]
    escalated:   bool  = False
    latency_ms:  float = 0.0
    agent_types: List[AgentType] = field(default_factory=list)
    primary_agent: Optional[AgentType] = None
    supporting_agents: List[AgentType] = field(default_factory=list)
    routing_reason: str = ""
    routing_confidence: float = 0.0


@dataclass
class RoutingDecision:
    """一次请求的结构化路由决策。"""
    primary_agent: AgentType
    supporting_agents: List[AgentType] = field(default_factory=list)
    reason: str = ""
    confidence: float = 0.0

    @property
    def agent_types(self) -> List[AgentType]:
        return [self.primary_agent] + self.supporting_agents

    @property
    def multi_agent(self) -> bool:
        return bool(self.supporting_agents)


# ── 基础 Agent ────────────────────────────────────────────────────────────────

class BaseAgent:
    """所有 Agent 的基类，封装 LLM 调用和统计。"""

    agent_type: AgentType
    system_prompt: str

    def __init__(self, client: AsyncAnthropic, model: str, skill_manager: Optional[Any] = None):
        self._client = client
        self._model  = model
        self._skill_manager = skill_manager
        self.stats   = AgentStats()

    async def handle(self, req: Request) -> AgentResponse:
        t0 = time.monotonic()
        self.stats.total += 1
        try:
            content = await self._call_llm(req)
            if not content.strip():
                raise ValueError("模型返回空文本")
            ms = (time.monotonic() - t0) * 1000
            self.stats.success += 1
            self.stats.total_ms += ms
            escalate = self._needs_escalation(content)
            return AgentResponse(
                agent_type=self.agent_type,
                content=content,
                success=True,
                latency_ms=ms,
                escalate=escalate,
            )
        except Exception as ex:
            ms = (time.monotonic() - t0) * 1000
            self.stats.total_ms += ms
            logger.error(f"{self.agent_type.value} 处理失败: {ex}")
            return AgentResponse(
                agent_type=self.agent_type,
                content="抱歉，处理您的请求时出现问题，请稍后重试。",
                success=False,
                latency_ms=ms,
            )

    async def _call_llm(self, req: Request) -> str:
        def _clean(s: str) -> str:
            return s.encode("utf-8", errors="ignore").decode("utf-8")

        messages = []
        if req.context:
            messages.append({"role": "user", "content": f"[背景信息]\n{_clean(req.context)}"})
            messages.append({"role": "assistant", "content": "好的，我已了解背景信息。"})
        if req.entities:
            entities_text = json.dumps(req.entities, ensure_ascii=False)
            messages.append({"role": "user", "content": f"[结构化实体]\n{_clean(entities_text)}"})
            messages.append({"role": "assistant", "content": "好的，我会结合这些结构化实体处理。"})
        messages.append({"role": "user", "content": _clean(req.message)})

        resp = await self._client.messages.create(
            model=self._model,
            max_tokens=2048,
            system=self._build_system_prompt(req),
            messages=messages,
        )
        return extract_text_content(resp.content)

    def _build_system_prompt(self, req: Request) -> str:
        """把动态加载的 Skills 拼入 system prompt，让业务规则随请求生效。"""
        if self._skill_manager is None:
            return self.system_prompt
        skill_prompt = self._skill_manager.prompt_for(req.message, self.agent_type.value)
        if not skill_prompt:
            return self.system_prompt
        return f"{self.system_prompt}\n\n[动态 Skills]\n{skill_prompt}"

    def _needs_escalation(self, content: str) -> bool:
        """检测 Agent 是否建议升级（简单关键词检测）。"""
        keywords = ["专业支持", "转专家", "escalate", "specialist", "无法处理"]
        return any(kw in content for kw in keywords)


class PlanningAgent(BaseAgent):
    agent_type = AgentType.PLANNING
    system_prompt = (
        "你是 UniPath 申请规划 Agent，负责背景评估、申请策略、材料清单和时间线。"
        "信息不足时先提出少量关键澄清问题。区分事实、合理推测和待核实信息，绝不保证录取结果。"
        "涉及选校梯度时只能使用‘冲刺、匹配、相对稳妥’，不得使用‘保底’或暗示必然录取。"
        "没有实际检索到来源时，不得声称信息来自知识库或官方，也不得编造网址、截止日期、费用和要求。"
    )


class SchoolAgent(BaseAgent):
    agent_type = AgentType.SCHOOL
    system_prompt = (
        "你是 UniPath 选校研究 Agent，负责选校、专业推荐、项目比较和申请要求。"
        "可使用冲刺、匹配、相对稳妥分类，但不得使用绝对保底。缺乏可靠资料时明确说明无法确认并建议核对学校官网。"
        "学校具体的截止日期、费用、语言和录取要求必须有实际来源；没有来源时不得猜测或虚构。"
    )


class WritingAgent(BaseAgent):
    agent_type = AgentType.WRITING
    system_prompt = (
        "你是 UniPath 文书审阅 Agent，负责 CV、Personal Statement、推荐信材料的结构与表达建议。"
        "只能基于用户提供的真实信息工作，不得虚构经历、成绩、奖项、实习或研究成果。"
        "学校特定的文书题目、字数和格式必须有实际来源；没有来源时只能给通用建议并提示核对官网。"
    )


# ── 编排器 ────────────────────────────────────────────────────────────────────

class AgentOrchestrator:
    """
    多 Agent 编排器。

    路由逻辑（三层）：
      1. 意图 → Agent 类型映射
      2. 同类多实例时按 routing_score() 选最优
      3. 专属 Agent 失败时降级到 PlanningAgent
    """

    # 意图 → Agent 类型的静态映射（路由表）
    _INTENT_ROUTING: Dict[IntentCategory, AgentType] = {
        IntentCategory.PROFILE_ASSESSMENT: AgentType.PLANNING,
        IntentCategory.APPLICATION_TIMELINE: AgentType.PLANNING,
        IntentCategory.SCHOLARSHIP: AgentType.PLANNING,
        IntentCategory.SCHOOL_SELECTION: AgentType.SCHOOL,
        IntentCategory.PROGRAMME_COMPARISON: AgentType.SCHOOL,
        IntentCategory.APPLICATION_REQUIREMENTS: AgentType.SCHOOL,
        IntentCategory.DOCUMENT_REVIEW: AgentType.WRITING,
        IntentCategory.PERSONAL_STATEMENT: AgentType.WRITING,
        IntentCategory.CV_REVIEW: AgentType.WRITING,
        IntentCategory.VISA: AgentType.ESCALATION,
        IntentCategory.ESCALATION: AgentType.ESCALATION,
        IntentCategory.GREETING: AgentType.PLANNING,
        IntentCategory.OTHER: AgentType.PLANNING,
    }

    def __init__(
        self,
        api_key:  str,
        base_url: Optional[str] = None,
        model:    str = "claude-3-5-sonnet-20241022",
        skill_manager: Optional[Any] = None,
    ):
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        client = AsyncAnthropic(**kwargs)

        self._intent_recognizer = IntentRecognizer(api_key=api_key, base_url=base_url, model=model)
        self._skill_manager = skill_manager

        # Agent 池：每种类型可有多个实例（水平扩展）
        self._pool: Dict[AgentType, List[BaseAgent]] = {
            AgentType.PLANNING: [PlanningAgent(client, model, skill_manager)],
            AgentType.SCHOOL: [SchoolAgent(client, model, skill_manager)],
            AgentType.WRITING: [WritingAgent(client, model, skill_manager)],
        }

    def set_skill_manager(self, skill_manager: Optional[Any]) -> None:
        """更新 SkillManager 引用，供运行时重载或测试替换使用。"""
        self._skill_manager = skill_manager
        for agents in self._pool.values():
            for agent in agents:
                agent._skill_manager = skill_manager

    async def recognize_intent(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ):
        """对外暴露意图识别，供 API 层先判断是否需要 RAG 等前置能力。"""
        return await self._intent_recognizer.recognize(message, history=history)

    # ── 主入口 ────────────────────────────────────────────────────────────────

    async def run(self, req: Request) -> OrchestratorResult:
        """
        处理一次请求的完整流程：
          意图识别 → 路由选 Agent → 执行 → 检查升级 → 返回结果
        """
        t0 = time.monotonic()

        # 1. 意图识别（如果调用方已识别则跳过）
        if req.intent is None:
            intent_result = await self._intent_recognizer.recognize(req.message, history=req.history)
            req.intent  = intent_result.intent
            req.intent_group = intent_result.intent_group
            req.urgency = intent_result.urgency
            req.intent_confidence = intent_result.confidence

        if self._needs_clarification(req):
            return OrchestratorResult(
                request_id=req.request_id,
                response="我还不能确定您的申请目标。请补充目标国家或地区、申请学位、意向专业、入学年份，以及目前的院校背景和成绩。",
                agent_type=AgentType.PLANNING,
                intent=req.intent,
                escalated=False,
                latency_ms=(time.monotonic() - t0) * 1000,
                agent_types=[AgentType.PLANNING],
                primary_agent=AgentType.PLANNING,
                routing_reason="低置信度 OTHER 意图，先澄清用户需求",
                routing_confidence=req.intent_confidence,
            )

        # 复杂问题自动并行协作，例如同一句同时涉及选校和文书。
        decision = self._route_decision(req)
        if decision.primary_agent == AgentType.ESCALATION:
            return OrchestratorResult(
                request_id=req.request_id,
                response=("签证、移民规则或需要人工判断的问题可能随时间和个人情况变化。"
                          "我可以帮您整理待核对事项，但请以目标国家政府签证网站、学校国际学生办公室或合资格专业人士的最新信息为准。"),
                agent_type=AgentType.ESCALATION,
                intent=req.intent,
                escalated=True,
                latency_ms=(time.monotonic() - t0) * 1000,
                agent_types=[AgentType.ESCALATION],
                primary_agent=AgentType.ESCALATION,
                routing_reason=decision.reason,
                routing_confidence=decision.confidence,
            )
        if decision.multi_agent:
            return await self.run_parallel(req, decision)

        # 2. 执行主 Agent（含降级）
        response = await self._execute(req, decision.primary_agent)

        # 4. 升级检查
        escalated = False
        if response.escalate or req.urgency == UrgencyLevel.CRITICAL or req.intent in (IntentCategory.ESCALATION, IntentCategory.VISA):
            escalated = True
            logger.warning(f"请求 {req.request_id} 触发升级: urgency={req.urgency}")
            # 生产环境可在此创建工单并通知专业支持团队。

        return OrchestratorResult(
            request_id=req.request_id,
            response=response.content,
            agent_type=response.agent_type,
            intent=req.intent,
            escalated=escalated,
            latency_ms=(time.monotonic() - t0) * 1000,
            agent_types=[response.agent_type],
            primary_agent=decision.primary_agent,
            supporting_agents=[],
            routing_reason=decision.reason,
            routing_confidence=decision.confidence,
        )

    async def run_parallel(self, req: Request, decision: RoutingDecision) -> OrchestratorResult:
        """
        并行派发给多个 Agent，合并结果。
        适用于复杂问题（如同时涉及选校和文书）。
        """
        t0 = time.monotonic()
        agent_types = decision.agent_types
        tasks = [self._execute(req, at) for at in agent_types]
        responses = await asyncio.gather(*tasks, return_exceptions=True)

        # 合并：主 Agent 在前，辅助 Agent 在后。
        parts = []
        for r in responses:
            if isinstance(r, AgentResponse) and r.success:
                role = "主处理" if r.agent_type == decision.primary_agent else "辅助处理"
                parts.append(f"[{r.agent_type.value} - {role}]\n{r.content}")

        combined = "\n\n".join(parts) if parts else "抱歉，所有 Agent 均处理失败。"
        escalated = any(isinstance(r, AgentResponse) and r.escalate for r in responses)

        return OrchestratorResult(
            request_id=req.request_id,
            response=combined,
            agent_type=decision.primary_agent,
            intent=req.intent,
            escalated=escalated,
            latency_ms=(time.monotonic() - t0) * 1000,
            agent_types=[
                r.agent_type for r in responses
                if isinstance(r, AgentResponse) and r.success
            ] or agent_types,
            primary_agent=decision.primary_agent,
            supporting_agents=decision.supporting_agents,
            routing_reason=decision.reason,
            routing_confidence=decision.confidence,
        )

    # ── 路由逻辑 ──────────────────────────────────────────────────────────────

    def _route(self, intent: Optional[IntentCategory], urgency: Optional[UrgencyLevel]) -> AgentType:
        """
        三层路由决策：
          1. 意图映射
          2. 紧急度覆盖（CRITICAL 直接升级）
          3. 默认 PLANNING
        """
        if urgency == UrgencyLevel.CRITICAL:
            return AgentType.ESCALATION

        if intent and intent in self._INTENT_ROUTING:
            target = self._INTENT_ROUTING[intent]
            # 如果目标类型有可用实例则使用，否则降级
            if target in self._pool and self._pool[target]:
                return target

        return AgentType.PLANNING

    def _route_decision(self, req: Request) -> RoutingDecision:
        """
        结构化路由决策。

        先处理紧急/转人工，再用领域分数决定主 Agent 和辅助 Agent。
        这样可以表达“主处理 + 辅助诊断”，避免关键词命中后无主次地拼接。
        """
        if req.urgency == UrgencyLevel.CRITICAL:
            return RoutingDecision(
                primary_agent=AgentType.ESCALATION,
                reason="紧急度为 CRITICAL，触发升级路由",
                confidence=1.0,
            )

        if req.intent in (IntentCategory.ESCALATION, IntentCategory.VISA):
            return RoutingDecision(
                primary_agent=AgentType.ESCALATION,
                reason=f"意图为 {req.intent.value if req.intent else 'unknown'}，触发升级路由",
                confidence=max(req.intent_confidence, 0.8),
            )

        scores = self._domain_scores(req)
        available_scores = {
            agent_type: score
            for agent_type, score in scores.items()
            if agent_type == AgentType.PLANNING or self._pool.get(agent_type)
        }
        if not available_scores:
            return RoutingDecision(
                primary_agent=AgentType.PLANNING,
                reason="无可用专属 Agent，降级到 PlanningAgent",
                confidence=0.1,
            )

        ordered = sorted(available_scores.items(), key=lambda item: item[1], reverse=True)
        primary_agent, primary_score = ordered[0]
        supporting_agents = [
            agent_type
            for agent_type, score in ordered[1:]
            if agent_type != primary_agent and score >= 0.30
        ]

        reason = self._routing_reason(req, available_scores, primary_agent, supporting_agents)
        return RoutingDecision(
            primary_agent=primary_agent,
            supporting_agents=supporting_agents,
            reason=reason,
            confidence=round(min(primary_score, 1.0), 3),
        )

    def _domain_scores(self, req: Request) -> Dict[AgentType, float]:
        """按意图、关键词和实体为各领域 Agent 打分。"""
        msg = req.message.lower()
        scores = {
            AgentType.PLANNING: 0.1,
            AgentType.SCHOOL: 0.0,
            AgentType.WRITING: 0.0,
        }

        if req.intent in (
            IntentCategory.PROFILE_ASSESSMENT,
            IntentCategory.APPLICATION_TIMELINE,
            IntentCategory.SCHOLARSHIP,
            IntentCategory.GREETING,
            IntentCategory.OTHER,
        ):
            scores[AgentType.PLANNING] += 0.75

        if req.intent in (
            IntentCategory.SCHOOL_SELECTION,
            IntentCategory.PROGRAMME_COMPARISON,
            IntentCategory.APPLICATION_REQUIREMENTS,
        ):
            scores[AgentType.SCHOOL] += 0.75

        if req.intent in (
            IntentCategory.DOCUMENT_REVIEW,
            IntentCategory.PERSONAL_STATEMENT,
            IntentCategory.CV_REVIEW,
        ):
            scores[AgentType.WRITING] += 0.75

        planning_kws = ["背景", "均分", "gpa", "时间线", "什么时候申请", "奖学金", "材料清单", "申请策略"]
        school_kws = ["选校", "学校", "大学", "项目", "专业", "比较", "对比", "冲刺", "匹配", "相对稳妥", "申请要求"]
        writing_kws = ["文书", "personal statement", "个人陈述", "ps", "cv", "简历", "推荐信", "突出什么", "结构"]

        planning_hits = sum(1 for kw in planning_kws if kw in msg)
        school_hits = sum(1 for kw in school_kws if kw in msg)
        writing_hits = sum(1 for kw in writing_kws if kw in msg)

        scores[AgentType.PLANNING] += min(0.45, planning_hits * 0.18)
        scores[AgentType.SCHOOL] += min(0.55, school_hits * 0.18)
        scores[AgentType.WRITING] += min(0.55, writing_hits * 0.18)

        # 复合问题以最先出现的明确需求作为主任务。例如“先选学校，同时看 PS”
        # 即使意图模型只返回 personal_statement，也应由 school 主处理、writing 辅助。
        first_positions = {
            AgentType.PLANNING: min((msg.find(kw) for kw in planning_kws if kw in msg), default=-1),
            AgentType.SCHOOL: min((msg.find(kw) for kw in school_kws if kw in msg), default=-1),
            AgentType.WRITING: min((msg.find(kw) for kw in writing_kws if kw in msg), default=-1),
        }
        present = [(agent_type, pos) for agent_type, pos in first_positions.items() if pos >= 0]
        if len(present) >= 2:
            first_agent = min(present, key=lambda item: item[1])[0]
            scores[first_agent] += 1.2

        # “根据背景帮我选校”中的“背景”只是上下文，核心动作仍是选校。
        if any(kw in msg for kw in ("选校", "推荐学校", "推荐大学")):
            scores[AgentType.SCHOOL] += 1.5

        entities = req.entities or {}
        if entities.get("gpa") or entities.get("intake"):
            scores[AgentType.PLANNING] += 0.15
        if entities.get("university") or entities.get("programme"):
            scores[AgentType.SCHOOL] += 0.15
        if entities.get("document_type"):
            scores[AgentType.WRITING] += 0.15

        return {agent_type: round(score, 3) for agent_type, score in scores.items()}

    @staticmethod
    def _routing_reason(
        req: Request,
        scores: Dict[AgentType, float],
        primary_agent: AgentType,
        supporting_agents: List[AgentType],
    ) -> str:
        score_text = ", ".join(
            f"{agent_type.value}={score:.2f}"
            for agent_type, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)
        )
        support_text = ", ".join(agent.value for agent in supporting_agents) or "none"
        intent = req.intent.value if req.intent else "unknown"
        return (
            f"intent={intent}, group={req.intent_group or 'unknown'}, "
            f"primary={primary_agent.value}, supporting={support_text}, scores=[{score_text}]"
        )

    def _collaboration_targets(self, req: Request) -> List[AgentType]:
        """
        判断是否需要多个 Agent 并行协作。

        意图识别通常只返回一个主意图；这里用领域关键词补充检测复合问题，
        例如“帮我选学校，同时看看 PS 应该突出什么”需要选校和文书 Agent 同时处理。
        """
        msg = req.message.lower()
        targets: List[AgentType] = []

        planning_kws = ["背景", "均分", "gpa", "时间线", "什么时候申请", "奖学金", "申请策略"]
        school_kws = ["选校", "学校", "大学", "项目", "专业", "比较", "对比", "冲刺", "匹配", "申请要求"]
        writing_kws = ["文书", "personal statement", "个人陈述", "ps", "cv", "简历", "推荐信", "突出什么"]

        if req.intent in (
            IntentCategory.PROFILE_ASSESSMENT, IntentCategory.APPLICATION_TIMELINE, IntentCategory.SCHOLARSHIP,
        ) or any(kw in msg for kw in planning_kws):
            targets.append(AgentType.PLANNING)
        if req.intent in (
            IntentCategory.SCHOOL_SELECTION, IntentCategory.PROGRAMME_COMPARISON, IntentCategory.APPLICATION_REQUIREMENTS,
        ) or any(kw in msg for kw in school_kws):
            targets.append(AgentType.SCHOOL)
        if req.intent in (
            IntentCategory.DOCUMENT_REVIEW, IntentCategory.PERSONAL_STATEMENT, IntentCategory.CV_REVIEW,
        ) or any(kw in msg for kw in writing_kws):
            targets.append(AgentType.WRITING)

        # 保持顺序去重，并只返回当前有实例的 Agent 类型。
        deduped = list(dict.fromkeys(targets))
        return [agent_type for agent_type in deduped if self._pool.get(agent_type)]

    @staticmethod
    def _needs_clarification(req: Request) -> bool:
        """低置信度且无明确意图时，先追问，避免误路由。"""
        if req.intent != IntentCategory.OTHER:
            return False
        text = (req.message or "").strip()
        if len(text) <= 2:
            return False
        return req.intent_confidence < 0.5

    def _best_agent(self, agent_type: AgentType) -> Optional[BaseAgent]:
        """
        性能路由：从同类 Agent 中选 routing_score() 最高的。
        这是"基于在线表现动态调整路由"的核心。
        """
        agents = self._pool.get(agent_type, [])
        if not agents:
            return None
        return max(agents, key=lambda a: a.stats.routing_score())

    async def _execute(self, req: Request, agent_type: AgentType) -> AgentResponse:
        """执行 Agent，失败时降级到 PlanningAgent。"""
        agent = self._best_agent(agent_type)
        if agent is None:
            agent = self._best_agent(AgentType.PLANNING)
        if agent is None:
            return AgentResponse(
                agent_type=AgentType.PLANNING,
                content="服务暂时不可用，请稍后重试。",
                success=False,
            )

        response = await agent.handle(req)

        # 专属 Agent 失败时降级到 PlanningAgent
        if not response.success and agent_type != AgentType.PLANNING:
            logger.warning(f"{agent_type.value} 失败，降级到 PlanningAgent")
            fallback = self._best_agent(AgentType.PLANNING)
            if fallback:
                response = await fallback.handle(req)

        return response

    # ── 统计（供 Monitor 读取）────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        result = {}
        for agent_type, agents in self._pool.items():
            for i, agent in enumerate(agents):
                key = f"{agent_type.value}_{i}"
                result[key] = {
                    "total":        agent.stats.total,
                    "success_rate": round(agent.stats.success_rate, 3),
                    "avg_ms":       round(agent.stats.avg_ms, 1),
                    "monitor_penalty": round(agent.stats.monitor_penalty, 3),
                    "routing_score": round(agent.stats.routing_score(), 3),
                }
        return result

    def update_routing_penalties(self, penalties: Dict[str, float]) -> None:
        """
        接收 Monitor 的在线表现反馈，动态调整路由惩罚项。

        penalties 的 key 使用 get_stats() 中的 agent key，例如 school_0。
        """
        for agent_type, agents in self._pool.items():
            for i, agent in enumerate(agents):
                key = f"{agent_type.value}_{i}"
                penalty = penalties.get(key, 0.0)
                agent.stats.monitor_penalty = min(max(penalty, 0.0), 0.9)
