"""
亮点：端到端意图识别

三路融合策略：
  1. LLM 语义理解（权重 70%）—— 主力，理解复杂语义和上下文
  2. Embedding 向量相似度（权重 20%）—— 快速匹配常见表达
  3. 关键词模式匹配（权重 10%）—— 零延迟兜底

三路结果通过加权投票合并，置信度低于阈值时降级为 OTHER。
LLM 和 Embedding 并行调用，不串行等待。
"""
import asyncio
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from anthropic import AsyncAnthropic

from core.llm_utils import extract_text_content

logger = logging.getLogger(__name__)


class IntentCategory(Enum):
    PROFILE_ASSESSMENT = "profile_assessment"
    SCHOOL_SELECTION = "school_selection"
    PROGRAMME_COMPARISON = "programme_comparison"
    APPLICATION_REQUIREMENTS = "application_requirements"
    APPLICATION_TIMELINE = "application_timeline"
    DOCUMENT_REVIEW = "document_review"
    PERSONAL_STATEMENT = "personal_statement"
    CV_REVIEW = "cv_review"
    SCHOLARSHIP = "scholarship"
    VISA = "visa"
    GREETING = "greeting"
    ESCALATION = "escalation"
    OTHER = "other"


class UrgencyLevel(Enum):
    LOW      = 1
    MEDIUM   = 2
    HIGH     = 3
    CRITICAL = 4


@dataclass
class IntentResult:
    intent:     IntentCategory
    confidence: float
    urgency:    UrgencyLevel
    intent_group: str
    entities:   Dict[str, List[str]]   # 从消息中提取的实体
    reasoning:  str
    latency_ms: float
    source_scores: Dict[str, float] = field(default_factory=dict)


# ── Few-shot 模板（同时用于 LLM 示例和 Embedding 匹配）────────────────────────
_TEMPLATES: Dict[IntentCategory, List[str]] = {
    IntentCategory.PROFILE_ASSESSMENT: ["我是经济学本科均分75，能申请什么学校？", "帮我评估申请背景", "我的条件适合英国硕士吗"],
    IntentCategory.SCHOOL_SELECTION: ["帮我推荐英国商业分析硕士", "如何安排冲刺匹配和相对稳妥学校", "我该选哪些大学"],
    IntentCategory.PROGRAMME_COMPARISON: ["比较华威和曼大的商业分析", "这两个项目哪个更适合我", "帮我对比课程和就业方向"],
    IntentCategory.APPLICATION_REQUIREMENTS: ["这个项目的申请要求是什么", "需要多少分才能申请", "学校要求哪些材料"],
    IntentCategory.APPLICATION_TIMELINE: ["我应该什么时候开始申请", "帮我安排2027入学时间线", "申请截止日期如何规划"],
    IntentCategory.DOCUMENT_REVIEW: ["帮我检查申请材料", "审阅这份文书结构", "我的推荐信材料完整吗"],
    IntentCategory.PERSONAL_STATEMENT: ["帮我检查Personal Statement结构", "PS应该突出什么", "个人陈述怎么改"],
    IntentCategory.CV_REVIEW: ["帮我修改留学CV", "简历结构需要调整吗", "英文履历怎么写"],
    IntentCategory.SCHOLARSHIP: ["有哪些奖学金可以申请", "帮我规划奖学金申请", "奖学金截止时间是什么"],
    IntentCategory.VISA: ["英国学生签证怎么办", "签证材料有哪些", "存款证明需要多久"],
    IntentCategory.GREETING: ["你好", "嗨，有人吗", "早上好"],
    IntentCategory.ESCALATION: ["我要找人工顾问", "请升级给专业老师", "这个问题需要人工确认"],
    IntentCategory.OTHER: ["我还没想好", "随便问问", "不知道从哪里开始"],
}

_SPECIFIC_INTENTS = {
    IntentCategory.PROFILE_ASSESSMENT, IntentCategory.SCHOOL_SELECTION,
    IntentCategory.PROGRAMME_COMPARISON, IntentCategory.APPLICATION_REQUIREMENTS,
    IntentCategory.APPLICATION_TIMELINE, IntentCategory.DOCUMENT_REVIEW,
    IntentCategory.PERSONAL_STATEMENT, IntentCategory.CV_REVIEW,
    IntentCategory.SCHOLARSHIP, IntentCategory.VISA, IntentCategory.ESCALATION,
}

_GENERIC_INTENTS = {
    IntentCategory.OTHER,
}

_INTENT_GROUPS: Dict[IntentCategory, str] = {
    IntentCategory.PROFILE_ASSESSMENT: "planning",
    IntentCategory.APPLICATION_TIMELINE: "planning",
    IntentCategory.SCHOLARSHIP: "planning",
    IntentCategory.SCHOOL_SELECTION: "school",
    IntentCategory.PROGRAMME_COMPARISON: "school",
    IntentCategory.APPLICATION_REQUIREMENTS: "school",
    IntentCategory.DOCUMENT_REVIEW: "writing",
    IntentCategory.PERSONAL_STATEMENT: "writing",
    IntentCategory.CV_REVIEW: "writing",
    IntentCategory.VISA: "escalation",
    IntentCategory.ESCALATION: "escalation",
    IntentCategory.GREETING: "other",
    IntentCategory.OTHER: "other",
}

# 紧急关键词
_URGENCY_KEYWORDS = {
    UrgencyLevel.CRITICAL: ["紧急", "emergency", "urgent", "asap", "立刻"],
    UrgencyLevel.HIGH:     ["今天", "马上", "尽快", "hurry", "now"],
    UrgencyLevel.MEDIUM:   ["这周", "soon", "快点"],
}


def _cosine(a: List[float], b: List[float]) -> float:
    """纯 Python 余弦相似度，不依赖 numpy。"""
    dot = sum(x * y for x, y in zip(a, b))
    na  = sum(x * x for x in a) ** 0.5
    nb  = sum(x * x for x in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


class IntentRecognizer:
    """
    端到端意图识别器。

    初始化时不加载任何本地模型，所有 AI 能力通过 Anthropic API 调用。
    模板 Embedding 在首次请求时懒加载并缓存，后续复用。
    """

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        model: str = "claude-3-5-sonnet-20241022",
        confidence_threshold: float = 0.5,
    ):
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client    = AsyncAnthropic(**kwargs)
        self.model     = model
        self.threshold = confidence_threshold
        # 第三方兼容 API（如 DeepSeek）通常不支持 Embedding，禁用该策略。
        # 官方 Anthropic SDK 当前没有 embeddings 资源，因此下面会使用稳定的
        # 本地字符 n-gram 向量作为轻量兜底，保证三路融合链路真实可跑。
        self._embedding_enabled = not bool(base_url)

        self._tpl_embeddings: Dict[IntentCategory, List[List[float]]] = {}
        self._cache: Dict[str, IntentResult] = {}
        self.cache_hits   = 0
        self.cache_misses = 0

    # ── 公开接口 ──────────────────────────────────────────────────────────────

    async def recognize(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> IntentResult:
        """
        识别用户意图。

        history 格式：[{"role": "user"/"assistant", "content": "..."}]
        """
        key = self._cache_key(message, history)
        if key in self._cache:
            self.cache_hits += 1
            return self._cache[key]
        self.cache_misses += 1

        t0 = time.monotonic()

        # LLM 和 Embedding 并行（Embedding 不可用时跳过）
        llm_task = asyncio.create_task(self._llm_recognize(message, history))
        emb_task = asyncio.create_task(self._embedding_recognize(message)) if self._embedding_enabled else None
        pat      = self._pattern_recognize(message)

        if emb_task:
            llm, emb = await asyncio.gather(llm_task, emb_task)
        else:
            llm = await llm_task
            emb = {"intent": IntentCategory.OTHER, "confidence": 0.0}

        intent, confidence, source_scores = self._vote(llm, emb, pat)
        entities = self._extract_entities(message)
        urgency  = self._urgency(message, intent)

        result = IntentResult(
            intent=intent,
            confidence=confidence,
            urgency=urgency,
            intent_group=self._intent_group(intent),
            entities=entities,
            reasoning=llm.get("reasoning", ""),
            latency_ms=(time.monotonic() - t0) * 1000,
            source_scores=source_scores,
        )

        # LRU 缓存
        if len(self._cache) >= 1000:
            for k in list(self._cache)[:500]:
                del self._cache[k]
        self._cache[key] = result
        return result

    def learn(self, message: str, correct: IntentCategory) -> None:
        """在线学习：将纠正样本加入模板，清除对应 Embedding 缓存。"""
        tpls = _TEMPLATES.setdefault(correct, [])
        if message not in tpls:
            tpls.append(message)
            self._tpl_embeddings.pop(correct, None)  # 下次重新计算
            logger.info(f"学习新样本 → {correct.value}: {message[:40]}")

    # ── 三路识别策略 ──────────────────────────────────────────────────────────

    async def _llm_recognize(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]],
    ) -> Dict[str, Any]:
        """策略 1：LLM 语义理解（Few-shot + 上下文）。"""
        message = self._clean_text(message)
        # 构建 Few-shot 示例
        examples = "\n".join(
            f'  消息: "{t}" → 意图: {cat.value}'
            for cat, tpls in _TEMPLATES.items()
            for t in tpls[:1]  # 每类取 1 条，控制 prompt 长度
        )
        # 最近 3 轮对话上下文
        ctx = ""
        if history:
            ctx = "\n最近对话:\n" + "\n".join(
                f"  {self._clean_text(m.get('role', 'user'))}: {self._clean_text(m.get('content', ''))}"
                for m in history[-3:]
            )

        prompt = f"""你是 UniPath 留学申请意图分析器。根据示例判断用户意图，返回 JSON。
优先输出上述列表中最具体的留学申请意图；无法判断时输出 other。
一句话包含多个需求时，返回用户最先提出或最核心的意图；后续路由会识别辅助 Agent。

示例:
{examples}

{ctx}
用户消息: "{message}"

返回格式（仅 JSON，不要其他文字）:
{{"intent": "<意图值>", "confidence": <0-1>, "reasoning": "<一句话说明>"}}

可选意图: {", ".join(c.value for c in IntentCategory)}"""
        prompt = self._clean_text(prompt)

        try:
            resp = await self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = extract_text_content(resp.content)
            s, e = raw.find("{"), raw.rfind("}") + 1
            data = json.loads(raw[s:e])
            try:
                data["intent"] = IntentCategory(data["intent"])
            except ValueError:
                data["intent"] = IntentCategory.OTHER
            return data
        except Exception as ex:
            logger.warning(f"LLM 识别失败: {ex}")
            return {"intent": IntentCategory.OTHER, "confidence": 0.0, "reasoning": "LLM 失败", "failed": True}

    async def _embedding_recognize(self, message: str) -> Dict[str, Any]:
        """策略 2：Embedding 向量相似度匹配。"""
        try:
            await self._load_template_embeddings()
            msg_vec = await self._embed_text(message)

            best_cat, best_score = IntentCategory.OTHER, 0.0
            for cat, vecs in self._tpl_embeddings.items():
                score = max(_cosine(msg_vec, v) for v in vecs)
                if score > best_score:
                    best_score, best_cat = score, cat

            return {"intent": best_cat, "confidence": best_score}
        except Exception as ex:
            logger.warning(f"Embedding 识别失败: {ex}")
            return {"intent": IntentCategory.OTHER, "confidence": 0.0}

    def _pattern_recognize(self, message: str) -> Dict[str, Any]:
        """策略 3：关键词模式匹配（同步，零延迟兜底）。"""
        msg = message.lower()
        specific_patterns = {
            IntentCategory.VISA: ["签证", "student visa", "cas", "存款证明", "移民局"],
            IntentCategory.ESCALATION: ["转人工", "人工顾问", "找老师", "升级处理"],
            IntentCategory.PERSONAL_STATEMENT: ["personal statement", "个人陈述", "ps结构", "ps应该", "ps 应该"],
            IntentCategory.CV_REVIEW: ["cv", "简历", "履历"],
            IntentCategory.DOCUMENT_REVIEW: ["文书", "推荐信", "申请材料", "材料审阅"],
            IntentCategory.PROGRAMME_COMPARISON: ["比较", "对比", "区别", "哪个更适合"],
            IntentCategory.SCHOOL_SELECTION: ["选校", "推荐学校", "推荐大学", "冲刺", "匹配", "相对稳妥"],
            IntentCategory.APPLICATION_REQUIREMENTS: ["申请要求", "录取要求", "入学要求", "需要多少分", "需要哪些材料"],
            IntentCategory.APPLICATION_TIMELINE: ["时间线", "什么时候申请", "申请时间", "截止日期", "deadline"],
            IntentCategory.SCHOLARSHIP: ["奖学金", "scholarship", "助学金"],
            IntentCategory.PROFILE_ASSESSMENT: ["背景评估", "评估背景", "我的条件", "均分", "gpa", "能申请什么"],
        }
        generic_patterns = {
            IntentCategory.GREETING: ["你好", "您好", "嗨", "hello", "hi"],
        }

        best_cat, best_score = self._best_pattern_match(msg, specific_patterns)
        if best_cat != IntentCategory.OTHER:
            return {"intent": best_cat, "confidence": best_score}

        best_cat, best_score = self._best_pattern_match(msg, generic_patterns)
        return {"intent": best_cat, "confidence": best_score}

    # ── 投票合并 ──────────────────────────────────────────────────────────────

    def _vote(self, llm: Dict, emb: Dict, pat: Dict) -> tuple[IntentCategory, float, Dict[str, float]]:
        """加权投票。返回最终意图、融合置信度和各路来源得分。"""
        source_scores = {
            "llm": float(llm.get("confidence", 0.0) or 0.0),
            "embedding": float(emb.get("confidence", 0.0) or 0.0),
            "pattern": float(pat.get("confidence", 0.0) or 0.0),
        }
        if llm.get("failed"):
            if emb.get("intent") != IntentCategory.OTHER and emb.get("confidence", 0.0) > 0:
                return emb["intent"], source_scores["embedding"], source_scores
            if pat.get("intent") != IntentCategory.OTHER and pat.get("confidence", 0.0) > 0:
                return pat["intent"], source_scores["pattern"], source_scores
            return IntentCategory.OTHER, 0.0, source_scores

        if self._embedding_enabled:
            weights = [(llm, 0.7), (emb, 0.2), (pat, 0.1)]
        else:
            weights = [(llm, 0.85), (pat, 0.15)]
        scores: Dict[IntentCategory, float] = {}
        for result, w in weights:
            cat  = result.get("intent", IntentCategory.OTHER)
            conf = result.get("confidence", 0.0)
            scores[cat] = scores.get(cat, 0.0) + w * conf

        best = max(scores, key=scores.get)  # type: ignore
        best_score = scores[best]
        pat_intent = pat.get("intent", IntentCategory.OTHER)
        pat_conf = float(pat.get("confidence", 0.0) or 0.0)
        if best in _GENERIC_INTENTS and pat_intent in _SPECIFIC_INTENTS and pat_conf >= 0.5 and best_score < 0.8:
            source_scores["refined_by_pattern"] = pat_conf
            return pat_intent, max(best_score, pat_conf), source_scores
        if best_score < self.threshold:
            return IntentCategory.OTHER, best_score, source_scores
        return best, best_score, source_scores

    # ── 实体提取 ──────────────────────────────────────────────────────────────

    def _extract_entities(self, message: str) -> Dict[str, List[str]]:
        """用规则提取高价值实体，避免每次识别都额外调用 LLM。"""
        message = self._clean_text(message)
        return {
            "university": self._unique(re.findall(r"(牛津|剑桥|帝国理工|伦敦大学学院|UCL|华威|曼大|曼彻斯特大学|爱丁堡大学|伦敦政经|LSE)", message, re.I)),
            "programme": self._unique(re.findall(r"([\u4e00-\u9fffA-Za-z& ]{2,30}(?:硕士|本科|博士|MBA|MSc|MA|PhD))", message, re.I)),
            "country": self._unique(re.findall(r"(英国|美国|加拿大|澳大利亚|澳洲|新加坡|香港|中国香港|Ireland|UK|USA|Canada|Australia)", message, re.I)),
            "degree": self._unique(re.findall(r"(本科|硕士|研究生|博士|MBA|MSc|MA|PhD|Bachelor|Master)", message, re.I)),
            "intake": self._unique(re.findall(r"((?:20\d{2})\s*(?:年)?\s*(?:秋季|春季|入学|fall|spring)?|(?:秋季|春季)入学)", message, re.I)),
            "gpa": self._unique(re.findall(r"(?:GPA\s*[:：]?\s*)?(\d(?:\.\d{1,2})\s*/\s*[45]|(?:均分|平均分)\s*[:：]?\s*\d{2,3}(?:\.\d+)?)", message, re.I)),
            "language_score": self._unique(re.findall(r"((?:雅思|IELTS|托福|TOEFL|PTE)\s*[:：]?\s*\d{1,3}(?:\.\d+)?)", message, re.I)),
            "budget": self._unique(re.findall(r"((?:预算|学费)?\s*(?:¥|￥|£|\$)?\s*\d+(?:\.\d+)?\s*(?:万|万元|元|英镑|美元|人民币))", message, re.I)),
            "deadline": self._unique(re.findall(r"((?:截止|deadline)\s*(?:日期|时间)?\s*[:：]?\s*(?:20\d{2}[-/.年])?\d{1,2}[-/.月]\d{1,2}日?)", message, re.I)),
            "document_type": self._unique(re.findall(r"(Personal Statement|PS|个人陈述|CV|简历|推荐信|成绩单|语言成绩|研究计划|Writing Sample)", message, re.I)),
        }

    # ── 辅助 ──────────────────────────────────────────────────────────────────

    async def _load_template_embeddings(self) -> None:
        """懒加载所有模板的 Embedding（只在首次调用时执行）。"""
        missing = [cat for cat in _TEMPLATES if cat not in self._tpl_embeddings]
        if not missing:
            return

        all_texts = [t for cat in missing for t in _TEMPLATES[cat]]
        vecs = [await self._embed_text(text) for text in all_texts]
        idx = 0
        for cat in missing:
            n = len(_TEMPLATES[cat])
            self._tpl_embeddings[cat] = vecs[idx: idx + n]
            idx += n

    async def _embed_text(self, text: str) -> List[float]:
        """
        生成文本向量。

        如果未来接入的官方/兼容客户端提供 embeddings.create，会优先使用远端向量；
        当前 Anthropic SDK 没有该资源时，退化为字符 n-gram 哈希向量。这样不会因为
        Embedding 服务缺失导致三路融合中断。
        """
        embeddings = getattr(self.client, "embeddings", None)
        if embeddings is not None:
            try:
                resp = await embeddings.create(model="voyage-3-lite", input=[text])
                return list(resp.data[0].embedding)
            except Exception as ex:
                logger.warning(f"远端 Embedding 失败，使用本地向量兜底: {ex}")

        return self._local_embedding(text)

    @staticmethod
    def _local_embedding(text: str, dims: int = 256) -> List[float]:
        """稳定的字符 n-gram 哈希向量，用于无远端 Embedding 时的语义近似匹配。"""
        normalized = text.lower().strip()
        vec = [0.0] * dims
        tokens = set()
        for n in (1, 2, 3):
            if len(normalized) >= n:
                tokens.update(normalized[i:i + n] for i in range(len(normalized) - n + 1))
        if not tokens:
            tokens.add(normalized)

        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % dims
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        return vec

    def _urgency(self, message: str, intent: IntentCategory) -> UrgencyLevel:
        msg = message.lower()
        for level, kws in _URGENCY_KEYWORDS.items():
            if any(kw in msg for kw in kws):
                return level
        if intent in (IntentCategory.ESCALATION, IntentCategory.VISA):
            return UrgencyLevel.HIGH
        return UrgencyLevel.LOW

    def _cache_key(self, message: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        payload = {"message": self._clean_text(message)[:200]}
        if history:
            payload["history"] = [
                {
                    "role": self._clean_text(item.get("role", ""))[:20],
                    "content": self._clean_text(item.get("content", ""))[:160],
                }
                for item in history[-3:]
            ]
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _unique(values: List[str]) -> List[str]:
        return list(dict.fromkeys(value.strip() for value in values if value and value.strip()))

    @staticmethod
    def _best_pattern_match(
        message: str,
        patterns: Dict[IntentCategory, List[str]],
    ) -> tuple[IntentCategory, float]:
        best_cat, best_score = IntentCategory.OTHER, 0.0
        for cat, kws in patterns.items():
            hits = sum(1 for kw in kws if kw in message)
            if not hits:
                continue
            # 单个明确业务关键词就给可用置信度；多个关键词命中时提高置信度。
            score = min(1.0, 0.5 + 0.25 * (hits - 1))
            if score > best_score:
                best_score, best_cat = score, cat
        return best_cat, best_score

    @staticmethod
    def _intent_group(intent: IntentCategory) -> str:
        return _INTENT_GROUPS.get(intent, "other")

    @staticmethod
    def _clean_text(value: Any) -> str:
        """移除 Unicode 代理字符，避免 HTTP 客户端编码 prompt 时崩溃。"""
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")

    @property
    def cache_stats(self) -> Dict[str, Any]:
        total = self.cache_hits + self.cache_misses
        return {
            "size": len(self._cache),
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": self.cache_hits / total if total else 0.0,
        }
