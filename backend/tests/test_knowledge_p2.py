import asyncio
import copy
import unittest
from datetime import date

from fastapi.testclient import TestClient

from api import main as api_main
from mcp.tool_manager import MCPToolManager, ToolResult
from tests.test_knowledge_p1 import make_kb


TODAY = date(2026, 8, 16)


def candidate(**changes):
    base = {
        "chunk_id": "doc-1:0:x", "document_id": "doc-1", "chunk_index": 0,
        "title": "DEMO official requirements", "content": "DEMO entry requirements",
        "university": "DEMO University", "programme": "DEMO Analytics",
        "country": "United Kingdom", "degree": "MSc", "intake": "2027/28",
        "document_type": "entry_requirements", "source_type": "official",
        "source_url": "https://example.com/demo", "retrieved_at": "2026-08-01",
        "language": "en", "similarity_score": 0.8,
    }
    return {**base, **changes}


class FakeManager:
    def __init__(self, data=None, error=None):
        self.data, self.error, self.calls = data or [], error, []

    async def search_with_rewrite(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return ToolResult(success=not bool(self.error), data=self.data, tool_name="knowledge_search", error=self.error)


class SearchGovernanceTests(unittest.TestCase):
    def setUp(self):
        self.kb = make_kb()

    def governed(self, items, **kwargs):
        return self.kb.build_search_response("DEMO query", items, 5, today=TODAY, **kwargs)

    def test_01_cosine_score_zero_distance(self):
        self.assertEqual(self.kb._clamp(1 - 0), 1)

    def test_02_cosine_score_one_distance(self):
        self.assertEqual(self.kb._clamp(1 - 1), 0)

    def test_03_score_clamped_low(self):
        self.assertEqual(self.kb._clamp(-1), 0)

    def test_04_score_clamped_high(self):
        self.assertEqual(self.kb._clamp(2), 1)

    def test_05_below_threshold_removed(self):
        self.assertEqual(self.governed([candidate(similarity_score=.39)])["returned_count"], 0)

    def test_06_at_threshold_kept(self):
        self.assertEqual(self.governed([candidate(similarity_score=.4)])["returned_count"], 1)

    def test_07_official_quality(self):
        self.assertEqual(self.governed([candidate()])["results"][0]["source_quality"], .9)

    def test_08_government_quality(self):
        item = candidate(source_type="government")
        self.assertEqual(self.governed([item])["results"][0]["source_quality"], 1)

    def test_09_manual_quality(self):
        self.assertEqual(self.governed([candidate(source_type="manual")])["results"][0]["source_quality"], .2)

    def test_10_official_verified(self):
        self.assertTrue(self.governed([candidate()])["results"][0]["is_verified"])

    def test_11_manual_unverified(self):
        self.assertFalse(self.governed([candidate(source_type="manual")])["results"][0]["is_verified"])

    def test_12_bad_url_unverified(self):
        self.assertFalse(self.governed([candidate(source_url="not-url")])["results"][0]["is_verified"])

    def test_13_missing_date_unverified(self):
        self.assertFalse(self.governed([candidate(retrieved_at="")])["results"][0]["is_verified"])

    def test_14_missing_title_unverified(self):
        self.assertFalse(self.governed([candidate(title="")])["results"][0]["is_verified"])

    def test_15_government_without_university_verified(self):
        item = candidate(source_type="government", university="", programme="")
        self.assertTrue(self.governed([item])["results"][0]["is_verified"])

    def test_16_exact_intake_match(self):
        self.assertEqual(self.governed([candidate(intake="2027")], requested_intake="2027")["results"][0]["intake_status"], "matched")

    def test_17_academic_year_match(self):
        self.assertEqual(self.governed([candidate()], requested_intake="2027")["results"][0]["intake_status"], "matched")

    def test_18_intake_mismatch(self):
        self.assertEqual(self.governed([candidate(intake="2028")], requested_intake="2027")["results"][0]["intake_status"], "mismatched")

    def test_19_general_intake(self):
        self.assertEqual(self.governed([candidate(intake="general")], requested_intake="2027")["results"][0]["intake_status"], "general")

    def test_20_no_requested_intake_unknown(self):
        self.assertEqual(self.governed([candidate()])["results"][0]["intake_status"], "unknown")

    def test_21_fresh_requirement(self):
        self.assertEqual(self.governed([candidate()])["results"][0]["freshness_status"], "fresh")

    def test_22_aging_requirement(self):
        item = candidate(retrieved_at="2026-01-01")
        self.assertEqual(self.governed([item])["results"][0]["freshness_status"], "aging")

    def test_23_stale_requirement(self):
        item = candidate(retrieved_at="2024-01-01")
        self.assertEqual(self.governed([item])["results"][0]["freshness_status"], "stale")

    def test_24_unknown_freshness(self):
        item = candidate(source_type="manual", retrieved_at="invalid")
        self.assertEqual(self.governed([item])["results"][0]["freshness_status"], "unknown")

    def test_25_visa_window_is_shorter(self):
        item = candidate(document_type="visa", retrieved_at="2026-04-01")
        self.assertEqual(self.governed([item])["results"][0]["freshness_status"], "aging")

    def test_26_empty_is_insufficient(self):
        self.assertEqual(self.governed([])["rag_status"], "insufficient")

    def test_27_manual_only_is_unverified(self):
        self.assertEqual(self.governed([candidate(source_type="manual")])["rag_status"], "unverified")

    def test_28_mismatched_verified_is_stale(self):
        result = self.governed([candidate(intake="2028")], requested_intake="2027")
        self.assertEqual(result["rag_status"], "stale")

    def test_29_fresh_verified_is_grounded(self):
        self.assertEqual(self.governed([candidate()])["rag_status"], "grounded")

    def test_30_max_two_chunks_per_document(self):
        items = [candidate(chunk_id=f"doc-1:{i}:x", chunk_index=i) for i in range(4)]
        self.assertEqual(self.governed(items)["returned_count"], 2)

    def test_31_sources_deduplicated(self):
        items = [candidate(chunk_id="a"), candidate(chunk_id="b")]
        self.assertEqual(len(self.governed(items)["sources"]), 1)

    def test_32_higher_score_first(self):
        items = [candidate(document_id="a", chunk_id="a", similarity_score=.6), candidate(document_id="b", chunk_id="b", similarity_score=.9)]
        self.assertEqual(self.governed(items)["results"][0]["document_id"], "b")

    def test_33_exact_filter_normalized(self):
        self.assertEqual(self.kb._build_chroma_where({"country": " United   Kingdom "}), {"filter_country": "united kingdom"})

    def test_34_multiple_filters_use_and(self):
        where = self.kb._build_chroma_where({"country": "UK", "intake": "2027"})
        self.assertEqual(len(where["$and"]), 2)

    def test_35_unknown_filter_ignored(self):
        self.assertEqual(self.kb._build_chroma_where({"collection": "forbidden_collection"}), {})

    def test_36_search_filter_hits(self):
        self.kb.create_document({"title": "DEMO", "content": "DEMO content", "country": "UK"})
        self.assertEqual(len(self.kb.search("DEMO", filters={"country": "uk"})), 1)

    def test_37_search_filter_misses(self):
        self.kb.create_document({"title": "DEMO", "content": "DEMO content", "country": "UK"})
        self.assertEqual(self.kb.search("DEMO", filters={"country": "US"}), [])

    def test_38_unavailable_distinct(self):
        self.kb.available = False
        self.assertEqual(self.governed([])["rag_status"], "unavailable")

    def test_39_sources_expose_update_fields(self):
        source = self.governed([candidate()])["sources"][0]
        self.assertIn("source_url", source)
        self.assertIn("retrieved_at", source)

    def test_40_final_score_bounded(self):
        score = self.governed([candidate(similarity_score=99)])["results"][0]["final_score"]
        self.assertLessEqual(score, 1)


class SearchApiAndToolTests(unittest.TestCase):
    def setUp(self):
        self.kb = make_kb()
        api_main._admission_knowledge = self.kb
        api_main._rag_min_similarity = .4
        api_main._rag_query_rewrite_enabled = False
        api_main._rag_llm_rerank_enabled = False
        self.manager = FakeManager([candidate()])
        api_main._tool_manager = self.manager
        self.client = TestClient(api_main.app)

    def test_41_new_search_contract(self):
        data = self.client.post("/knowledge/search", json={"query": "DEMO"}).json()
        self.assertEqual(data["rag_status"], "grounded")
        self.assertIn("sources", data)

    def test_42_filters_reach_manager(self):
        self.client.post("/knowledge/search", json={"query": "DEMO", "filters": {"country": "UK"}})
        self.assertEqual(self.manager.calls[0][1]["extra_params"]["filters"], {"country": "UK"})

    def test_43_collection_parameter_rejected(self):
        response = self.client.post("/knowledge/search", json={"query": "DEMO", "collection": "forbidden_collection"})
        self.assertEqual(response.status_code, 422)

    def test_44_unknown_filter_rejected(self):
        response = self.client.post("/knowledge/search", json={"query": "DEMO", "filters": {"document_id": "x"}})
        self.assertEqual(response.status_code, 422)

    def test_45_top_k_bounds(self):
        self.assertEqual(self.client.post("/knowledge/search", json={"query": "DEMO", "top_k": 21}).status_code, 422)

    def test_46_legacy_top_k(self):
        self.assertEqual(self.client.post("/search", params={"query": "DEMO", "top_k": 1}).status_code, 200)

    def test_47_legacy_topK(self):
        self.assertEqual(self.client.post("/search", params={"query": "DEMO", "topK": 1}).status_code, 200)

    def test_48_empty_is_not_error(self):
        api_main._tool_manager = FakeManager([])
        self.assertEqual(self.client.post("/knowledge/search", json={"query": "none"}).json()["rag_status"], "insufficient")

    def test_49_tool_error_is_unavailable(self):
        api_main._tool_manager = FakeManager([], "timeout")
        self.assertEqual(self.client.post("/knowledge/search", json={"query": "none"}).json()["rag_status"], "unavailable")

    def test_50_cache_key_contains_governance_params(self):
        manager = MCPToolManager.__new__(MCPToolManager)
        a = manager._cache_key("knowledge_search", {"query": "x", "filters": {"country": "UK"}, "threshold_version": "a"})
        b = manager._cache_key("knowledge_search", {"query": "x", "filters": {"country": "US"}, "threshold_version": "a"})
        self.assertNotEqual(a, b)

    def test_51_rerank_cannot_add_items(self):
        class Messages:
            async def create(self, **kwargs):
                return type("R", (), {"content": [type("C", (), {"text": "[99, 1, 0]"})()]})()
        manager = MCPToolManager.__new__(MCPToolManager)
        manager._client = type("Client", (), {"messages": Messages()})()
        manager._model = "demo"
        items = [{"chunk_id": "a"}, {"chunk_id": "b"}, {"chunk_id": "c"}]
        result = asyncio.run(manager._rerank("q", items, 2))
        self.assertTrue(all(item in items for item in result))

    def test_52_cache_invalidation_is_scoped(self):
        manager = MCPToolManager.__new__(MCPToolManager)
        manager._cache = {"knowledge_search:a": 1, "other:b": 2}
        self.assertEqual(manager.invalidate_cache("knowledge_search"), 1)
        self.assertEqual(list(manager._cache), ["other:b"])


if __name__ == "__main__":
    unittest.main()
