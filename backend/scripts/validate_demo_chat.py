"""通过 FastAPI /chat 路由验收真实 admission_knowledge，不写 Redis/用户画像。"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

from api import main
from agents.agent_orchestrator import AgentType
from core.demo_rag import DemoRagPolicy
from core.intent_recognizer import IntentCategory
from mcp.admission_knowledge import AdmissionKnowledgeBase


class NoWriteContext:
    recent_messages = []
    def to_prompt_text(self): return ""


class NoWriteMemory:
    async def get_context(self, *args, **kwargs): return NoWriteContext()
    async def add_message(self, *args, **kwargs): return None
    async def update_profile(self, *args, **kwargs): return None


class DeterministicOrchestrator:
    async def recognize_intent(self, message, history=None):
        if "你好" in message:
            intent = IntentCategory.GREETING
        elif "比较" in message:
            intent = IntentCategory.PROGRAMME_COMPARISON
        else:
            intent = IntentCategory.APPLICATION_REQUIREMENTS
        return SimpleNamespace(intent=intent, intent_group="school", entities={}, urgency=0,
                               confidence=1.0, source_scores={"demo": 1.0})

    async def run(self, request):
        agent = AgentType.PLANNING if request.intent == IntentCategory.GREETING else AgentType.SCHOOL
        response = "你好，我是 UniPath Demo。" if agent == AgentType.PLANNING else "已按当前Demo支持范围处理该问题。"
        return SimpleNamespace(
            response=response, intent=request.intent, agent_type=agent, agent_types=[agent],
            primary_agent=agent, supporting_agents=[], routing_reason="Demo deterministic validation",
            routing_confidence=1.0, escalated=False, latency_ms=1.0,
        )


def main_check():
    main._demo_rag_policy = DemoRagPolicy()
    main._admission_knowledge = AdmissionKnowledgeBase(chroma_host="chromadb", chroma_port=8000,
                                         collection_name="admission_knowledge", storage_mode="server")
    main._rag_enabled = True
    main._rag_min_similarity = .3
    main._memory = NoWriteMemory()
    main._orchestrator = DeterministicOrchestrator()
    client = TestClient(main.app)
    cases = [
        ("warwick", "华威大学这个项目的申请要求是什么？", True, 1),
        ("manchester", "Manchester这个项目的语言要求是什么？", True, 1),
        ("comparison", "比较Warwick和Manchester的课程设置", True, 2),
        ("imperial", "Imperial Business Analytics 2026申请要求是什么？", True, 1),
        ("ucl", "UCL Business Analytics 2026申请要求是什么？", True, 1),
        ("edinburgh", "爱丁堡大学商业分析雅思要求是什么？", True, 1),
        ("lse", "LSE商业分析硕士2026年的申请要求是什么？", False, 0),
        ("wrong_year_topic", "Warwick 2027学费是多少？", False, 0),
        ("greeting", "你好", False, 0),
    ]
    output = []
    for key, message, expected_used, expected_sources in cases:
        response = client.post("/chat", json={"message": message, "user_id": "no-write-demo", "conv_id": key})
        response.raise_for_status()
        data = response.json()
        assert data["knowledge_used"] is expected_used, (key, data)
        assert len(data["knowledge_sources"]) == expected_sources, (key, data)
        if not expected_used:
            assert data["knowledge_sources"] == []
        output.append({
            "case": key, "knowledge_used": data["knowledge_used"],
            "rag_status": data["rag_status"], "source_count": len(data["knowledge_sources"]),
            "source_schools": sorted({item["university"] for item in data["knowledge_sources"]}),
        })
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main_check()
