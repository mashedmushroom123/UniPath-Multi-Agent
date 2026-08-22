import asyncio
import unittest

from api import main as api_main
from core.demo_rag import DemoRagPolicy


class FakeKnowledgeBase:
    available = True

    def list_documents(self, limit=100):
        return {"items": [
            {"metadata": {"programme": "Business Analytics & Artificial Intelligence (MSc)"}},
            {"metadata": {"programme": "MSc Business Analytics and Artificial Intelligence"}},
        ]}

    async def search_async(self, query, top_k=8, filters=None):
        school = filters["university"]
        doc_type = filters["document_type"]
        doc_id = f"{school}:{doc_type}"
        return [{
            "chunk_id": doc_id + ":0", "document_id": doc_id, "title": f"{school} {doc_type}",
            "content": f"Official {doc_type} for {school}", "university": school,
            "programme": "Demo Programme", "country": "United Kingdom", "degree": "Master",
            "intake": "2026", "document_type": doc_type, "source_url": "https://example.edu/official",
            "source_type": "official", "retrieved_at": "2026-08-21", "language": "en",
            "similarity_score": .8,
        }]

    def build_search_response(self, query, candidates, top_k, requested_intake, min_similarity):
        results = candidates[:top_k]
        return {"results": results, "sources": [{
            "document_id": item["document_id"], "title": item["title"], "university": item["university"],
            "programme": item["programme"], "intake": item["intake"], "document_type": item["document_type"],
            "source_url": item["source_url"], "source_type": item["source_type"],
            "retrieved_at": item["retrieved_at"], "highest_score": .8,
        } for item in results]}


class DemoPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = DemoRagPolicy()

    def plan(self, message, intent="application_requirements", enabled=True):
        return self.policy.plan(message, intent, enabled)

    def test_01_warwick_english(self): self.assertTrue(self.plan("Warwick entry requirements")["allowed"])
    def test_02_warwick_chinese(self): self.assertTrue(self.plan("华威大学申请要求")["allowed"])
    def test_03_manchester_english_language(self): self.assertEqual(self.plan("Manchester language requirements")["document_type"], "language_requirements")
    def test_04_manchester_chinese_language(self): self.assertEqual(self.plan("曼大雅思要求")["document_type"], "language_requirements")
    def test_05_compare_curriculum(self): self.assertEqual(len(self.plan("比较Warwick和Manchester的课程", "programme_comparison")["schools"]), 2)
    def test_06_compare_language(self): self.assertEqual(self.plan("比较华威和曼大的语言要求", "programme_comparison")["document_type"], "language_requirements")
    def test_07_imperial_supported(self): self.assertTrue(self.plan("Imperial 2026 entry requirements")["allowed"])
    def test_08_lse_blocked(self): self.assertEqual(self.plan("LSE申请要求")["reason"], "out_of_scope_school")
    def test_09_2027_blocked(self): self.assertEqual(self.plan("Warwick 2027申请要求")["reason"], "out_of_scope_intake")
    def test_10_tuition_blocked(self): self.assertEqual(self.plan("Warwick 2026学费")["reason"], "out_of_scope_topic")
    def test_11_deadline_blocked(self): self.assertEqual(self.plan("Manchester申请截止日期")["reason"], "out_of_scope_topic")
    def test_12_scholarship_blocked(self): self.assertEqual(self.plan("Warwick scholarship")["reason"], "out_of_scope_topic")
    def test_13_no_school_no_rag(self): self.assertEqual(self.plan("英国硕士申请要求")["reason"], "no_school")
    def test_14_greeting_no_rag(self): self.assertFalse(self.plan("你好", "greeting")["allowed"])
    def test_15_ps_no_rag(self): self.assertFalse(self.plan("帮我润色PS", "personal_statement")["allowed"])
    def test_16_rag_disabled(self): self.assertEqual(self.plan("Warwick申请要求", enabled=False)["reason"], "disabled")
    def test_17_chinese_topic_normalized(self): self.assertIn("entry requirements", self.plan("华威申请要求")["queries"][0])
    def test_18_exact_intake(self): self.assertEqual(self.plan("曼大2026课程")["intake"], "2026")
    def test_19_mixed_unknown_blocked(self): self.assertEqual(self.plan("比较Warwick和LSE课程", "programme_comparison")["reason"], "out_of_scope_school")
    def test_20_programme_overview(self): self.assertEqual(self.plan("曼大项目介绍")["document_type"], "programme_overview")


class DemoContextTests(unittest.TestCase):
    def setUp(self):
        api_main._demo_rag_policy = DemoRagPolicy()
        api_main._admission_knowledge = FakeKnowledgeBase()
        api_main._rag_min_similarity = .4

    def build(self, message, intent="application_requirements", enabled=True):
        api_main._rag_enabled = enabled
        return asyncio.run(api_main._build_knowledge_context(message, intent))

    def test_21_valid_context_used(self): self.assertTrue(self.build("华威大学申请要求")["used"])
    def test_22_sources_actual(self): self.assertEqual(len(self.build("Warwick entry requirements")["sources"]), 1)
    def test_23_source_url_from_metadata(self): self.assertEqual(self.build("Manchester language requirements")["sources"][0]["source_url"], "https://example.edu/official")
    def test_24_no_cross_school_source(self): self.assertEqual(self.build("Warwick申请要求")["sources"][0]["university"], "The University of Warwick")
    def test_25_compare_has_two_sources(self): self.assertEqual(len(self.build("比较Warwick和Manchester课程", "programme_comparison")["sources"]), 2)
    def test_26_unknown_has_no_sources(self): self.assertEqual(self.build("LSE申请要求")["sources"], [])
    def test_27_disabled_has_no_sources(self): self.assertFalse(self.build("Warwick申请要求", enabled=False)["used"])
    def test_28_unsupported_topic_override(self): self.assertTrue(self.build("Warwick学费")["response_override"])
    def test_29_ucl_alias_supported(self): self.assertTrue(DemoRagPolicy().plan("UCL 2026 curriculum", "programme_comparison", True)["allowed"])
    def test_30_edinburgh_chinese_supported(self): self.assertTrue(DemoRagPolicy().plan("爱丁堡大学申请要求", "application_requirements", True)["allowed"])

    def test_out_of_domain_logistics_is_rejected(self):
        result = self.build("帮我查询订单物流进度", "other")
        self.assertFalse(result["used"])
        self.assertEqual(result["status"], "out_of_domain")
        self.assertIn("不属于UniPath支持", result["response_override"])

    def test_out_of_domain_refund_does_not_use_rag(self):
        result = self.build("How do I request a refund for invoice 401?", "other")
        self.assertFalse(result["used"])
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["status"], "out_of_domain")

    def test_out_of_domain_technical_issue_has_no_admission_source(self):
        result = self.build("登录时出现401技术错误怎么办？", "other")
        self.assertFalse(result["used"])
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["status"], "out_of_domain")


if __name__ == "__main__":
    unittest.main()
