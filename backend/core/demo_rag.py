"""UniPath 简历 Demo 的确定性 RAG 范围判断。

这里只解析学校别名、年份和资料主题，不调用 LLM，也不生成 URL。
"""
from __future__ import annotations

import json
import pathlib
import re
from typing import Any, Dict, List, Optional


DEFAULT_SCOPE_PATH = pathlib.Path(__file__).resolve().parents[1] / "config/demo_rag_scope.json"


class DemoRagPolicy:
    def __init__(self, path: pathlib.Path = DEFAULT_SCOPE_PATH):
        self.config = json.loads(path.read_text("utf-8"))
        self.schools = {item["name"]: item for item in self.config["schools"]}

    @staticmethod
    def _contains(message: str, alias: str) -> bool:
        if re.search(r"[\u4e00-\u9fff]", alias):
            return alias in message
        return re.search(rf"(?<![A-Za-z]){re.escape(alias)}(?![A-Za-z])", message, re.IGNORECASE) is not None

    def supported_schools(self, message: str) -> List[str]:
        matches = []
        for name, item in self.schools.items():
            if any(self._contains(message, alias) for alias in sorted(item["aliases"], key=len, reverse=True)):
                matches.append(name)
        return matches

    def unsupported_school(self, message: str, supported: List[str]) -> str:
        for alias in self.config.get("unsupported_school_aliases", []):
            if self._contains(message, alias):
                return alias
        if supported:
            return ""
        chinese = re.search(r"([\u4e00-\u9fff]{2,12}(?:大学|学院))", message)
        if chinese:
            return chinese.group(1)
        english = re.search(r"\b(?:University of [A-Z][A-Za-z&.'-]+|[A-Z][A-Za-z&.'-]+ (?:University|College))\b", message)
        return english.group(0) if english else ""

    def topic(self, message: str) -> tuple[str, bool]:
        for document_type, aliases in self.config["unsupported_topics"].items():
            if any(self._contains(message, alias) for alias in aliases):
                return document_type, False
        for document_type, aliases in self.config["topic_aliases"].items():
            if any(self._contains(message, alias) for alias in aliases):
                return document_type, True
        return "", False

    def plan(self, message: str, intent: Any, rag_enabled: bool) -> Dict[str, Any]:
        scope = self.public_scope()
        if not rag_enabled:
            return self._blocked("disabled", "院校知识库检索当前未开启。", scope)

        if any(self._contains(message, alias)
               for alias in self.config.get("out_of_domain_safety_aliases", [])):
            return self._blocked(
                "out_of_domain",
                "该问题不属于UniPath支持的留学申请范围，系统不会检索或引用院校知识库。",
                scope,
            )

        schools = self.supported_schools(message)
        unsupported = self.unsupported_school(message, schools)
        if unsupported:
            return self._blocked(
                "out_of_scope_school",
                f"当前知识库暂未收录 {unsupported}，系统不会引用其他学校的资料。",
                scope,
            )

        years = set(re.findall(r"(?<!\d)20\d{2}(?!\d)", message))
        unsupported_years = sorted(years - set(self.config["intakes"]))
        if unsupported_years:
            return self._blocked(
                "out_of_scope_intake",
                f"当前知识库无法核验 {'、'.join(unsupported_years)} 年的要求，不会用其他年份资料代替。",
                scope,
            )

        document_type, supported_topic = self.topic(message)
        if document_type and not supported_topic:
            return self._blocked(
                "out_of_scope_topic",
                f"当前知识库暂未收录 {document_type} 主题，不能用其他资料代替。",
                scope,
            )
        if not schools:
            return self._blocked("no_school", "通用申请问题不使用院校知识库。", scope)

        intent_value = getattr(intent, "value", intent) or ""
        if not document_type:
            if intent_value == "application_requirements":
                document_type = "entry_requirements"
            elif intent_value in {"school_selection", "programme_comparison"}:
                document_type = "programme_overview"
            else:
                return self._blocked("unsupported_intent", "该问题不需要使用院校知识库。", scope)
        if intent_value not in self.config["rag_intents"] and not supported_topic:
            return self._blocked("unsupported_intent", "该问题不需要使用院校知识库。", scope)

        return {
            "allowed": True,
            "reason": "supported",
            "warning": self.config["demo_notice"],
            "schools": schools,
            "intake": "2026",
            "document_type": document_type,
            "queries": [f"{school} Business Analytics {document_type.replace('_', ' ')} 2026"
                        for school in schools],
            "scope": scope,
        }

    def public_scope(self, programmes: Optional[List[str]] = None) -> Dict[str, Any]:
        return {
            "notice": self.config["demo_notice"],
            "schools": [{"name": item["name"], "aliases": item["aliases"]} for item in self.config["schools"]],
            "programmes": programmes or [],
            "intakes": self.config["intakes"],
            "document_types": self.config["document_types"],
        }

    @staticmethod
    def _blocked(reason: str, warning: str, scope: Dict[str, Any]) -> Dict[str, Any]:
        return {"allowed": False, "reason": reason, "warning": warning, "schools": [],
                "intake": "", "document_type": "", "queries": [], "scope": scope}
