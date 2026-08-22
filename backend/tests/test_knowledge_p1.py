import copy
import json
import pathlib
import unittest

from fastapi.testclient import TestClient

from api import main as api_main
from mcp.admission_knowledge import (
    DocumentConflictError,
    DocumentNotFoundError,
    AdmissionKnowledgeBase,
)


FIXTURE = json.loads(
    (pathlib.Path(__file__).parent / "fixtures" / "demo_admission_document.json").read_text("utf-8")
)


class FakeCollection:
    """测试专用内存 collection；不会连接或删除生产 ChromaDB。"""
    def __init__(self):
        self.rows = {}
        self.fail_once = False

    def count(self):
        return len(self.rows)

    def add(self, ids, documents, metadatas):
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError("simulated add failure")
        for item_id, document, metadata in zip(ids, documents, metadatas):
            if item_id in self.rows:
                raise RuntimeError("duplicate id")
            self.rows[item_id] = {"document": document, "metadata": copy.deepcopy(metadata)}

    def delete(self, ids):
        for item_id in ids:
            self.rows.pop(item_id, None)

    def get(self, where=None, include=None, limit=None):
        rows = []
        for item_id, value in self.rows.items():
            if where and not all(value["metadata"].get(key) == expected for key, expected in where.items()):
                continue
            rows.append((item_id, value))
        if limit is not None:
            rows = rows[:limit]
        return {
            "ids": [row[0] for row in rows],
            "documents": [row[1]["document"] for row in rows],
            "metadatas": [copy.deepcopy(row[1]["metadata"]) for row in rows],
        }

    def query(self, query_texts, n_results, where=None):
        def matches(metadata):
            if not where:
                return True
            conditions = where.get("$and", [where])
            return all(all(metadata.get(key) == value for key, value in condition.items()) for condition in conditions)
        rows = [(key, value) for key, value in self.rows.items() if matches(value["metadata"])][:n_results]
        return {
            "ids": [[row[0] for row in rows]],
            "documents": [[row[1]["document"] for row in rows]],
            "metadatas": [[copy.deepcopy(row[1]["metadata"]) for row in rows]],
            "distances": [[0.1 for _ in rows]],
        }


def make_kb(chunk_size=200, overlap=30):
    kb = AdmissionKnowledgeBase.__new__(AdmissionKnowledgeBase)
    kb.collection_name = "test_admission_knowledge"
    kb.storage_mode = "test"
    kb.chunk_size = chunk_size
    kb.chunk_overlap = overlap
    kb.available = True
    kb.error_summary = ""
    kb._collection = FakeCollection()
    return kb


class KnowledgeDataTests(unittest.TestCase):
    def setUp(self):
        self.kb = make_kb()

    def create(self, **changes):
        doc = {**FIXTURE, **changes}
        return self.kb.create_document(doc)

    def test_01_empty_stats(self):
        self.assertEqual(self.kb.status()["document_count"], 0)
        self.assertEqual(self.kb.status()["chunk_count"], 0)

    def test_02_create_document(self):
        self.assertTrue(self.create()["document_id"])

    def test_03_document_is_chunked(self):
        result = self.create(content="段落。" * 150)
        self.assertGreater(result["added_chunks"], 1)

    def test_04_list_groups_chunks(self):
        self.create(content="段落。" * 150)
        self.assertEqual(self.kb.list_documents()["total"], 1)

    def test_05_pagination(self):
        self.create(title="DEMO A")
        self.create(title="DEMO B", intake="2028")
        self.assertEqual(len(self.kb.list_documents(limit=1, offset=1)["items"]), 1)

    def test_06_filter_university(self):
        self.create()
        self.assertEqual(self.kb.list_documents(filters={"university": FIXTURE["university"]})["total"], 1)

    def test_07_filter_programme(self):
        self.create()
        self.assertEqual(self.kb.list_documents(filters={"programme": FIXTURE["programme"]})["total"], 1)

    def test_08_filter_intake(self):
        self.create()
        self.assertEqual(self.kb.list_documents(filters={"intake": "2028"})["total"], 0)

    def test_09_filter_document_type(self):
        self.create()
        self.assertEqual(self.kb.list_documents(filters={"document_type": "entry_requirements"})["total"], 1)

    def test_10_filter_source_type(self):
        self.create()
        self.assertEqual(self.kb.list_documents(filters={"source_type": "official"})["total"], 0)

    def test_11_get_reconstructs_content(self):
        content = "第一段。" * 80 + "\n# 标题\n- 列表"
        doc_id = self.create(content=content)["document_id"]
        self.assertEqual(self.kb.get_document(doc_id)["content"], content)

    def test_12_content_hash_conflict(self):
        existing = self.create()["document_id"]
        with self.assertRaises(DocumentConflictError) as ctx:
            self.create()
        self.assertEqual(ctx.exception.document_id, existing)

    def test_13_business_key_conflict(self):
        doc = {**FIXTURE, "source_url": "https://example.edu/programme", "source_type": "official"}
        existing = self.kb.create_document(doc)["document_id"]
        doc["content"] += " updated"
        with self.assertRaises(DocumentConflictError) as ctx:
            self.kb.create_document(doc)
        self.assertEqual(ctx.exception.document_id, existing)
        self.assertEqual(ctx.exception.reason, "business_key")

    def test_14_different_intake_allowed(self):
        base = {**FIXTURE, "source_url": "https://example.edu/programme", "source_type": "official"}
        self.kb.create_document(base)
        self.kb.create_document({**base, "intake": "2028", "content": base["content"] + " 2028"})
        self.assertEqual(self.kb.document_count, 2)

    def test_15_update_keeps_document_id(self):
        doc_id = self.create()["document_id"]
        result = self.kb.update_document(doc_id, {**FIXTURE, "content": "更新内容"})
        self.assertEqual(result["document_id"], doc_id)

    def test_16_update_removes_old_chunks(self):
        doc_id = self.create(content="旧内容。" * 150)["document_id"]
        old_ids = set(self.kb._collection.rows)
        self.kb.update_document(doc_id, {**FIXTURE, "content": "新内容"})
        self.assertFalse(old_ids & set(self.kb._collection.rows))

    def test_17_update_failure_rolls_back(self):
        doc_id = self.create(content="旧内容。" * 80)["document_id"]
        before = self.kb.get_document(doc_id)["content"]
        self.kb._collection.fail_once = True
        with self.assertRaises(RuntimeError):
            self.kb.update_document(doc_id, {**FIXTURE, "content": "新内容"})
        self.assertEqual(self.kb.get_document(doc_id)["content"], before)

    def test_18_delete_only_target(self):
        first = self.create(title="DEMO A")["document_id"]
        second = self.create(title="DEMO B", intake="2028")["document_id"]
        self.kb.delete_document(first)
        self.assertEqual(self.kb.get_document(second)["document_id"], second)

    def test_19_delete_missing(self):
        with self.assertRaises(DocumentNotFoundError):
            self.kb.delete_document("missing")

    def test_20_chinese_chunks(self):
        self.assertGreater(len(self.kb._chunk_text("中文句子。" * 100)), 1)

    def test_21_english_chunks(self):
        self.assertGreater(len(self.kb._chunk_text("This is a sentence. " * 100)), 1)

    def test_22_markdown_list_preserved(self):
        chunks = self.kb._chunk_text("# Heading\n- item one\n- item two\n" * 20)
        self.assertTrue(any("# Heading" in chunk for chunk in chunks))
        self.assertTrue(any("- item one" in chunk for chunk in chunks))

    def test_23_table_rows_preserved(self):
        chunks = self.kb._chunk_text("| School | Intake |\n|---|---|\n| DEMO | 2027 |\n" * 20)
        self.assertTrue(any("| DEMO | 2027 |" in chunk for chunk in chunks))

    def test_24_no_empty_chunks(self):
        self.assertTrue(all(chunk.strip() for chunk in self.kb._chunk_text("\n\nText\n\n")))

    def test_25_search_metadata(self):
        doc_id = self.create()["document_id"]
        result = self.kb.search("DEMO", 1)[0]
        self.assertEqual(result["document_id"], doc_id)
        self.assertEqual(result["university"], FIXTURE["university"])


class KnowledgeApiTests(unittest.TestCase):
    def setUp(self):
        self.kb = make_kb()
        api_main._admission_knowledge = self.kb
        api_main._rag_enabled = False
        self.client = TestClient(api_main.app)

    def test_26_create_and_conflict_http(self):
        self.assertEqual(self.client.post("/knowledge/documents", json=FIXTURE).status_code, 201)
        response = self.client.post("/knowledge/documents", json=FIXTURE)
        self.assertEqual(response.status_code, 409)
        self.assertTrue(response.json()["detail"]["existing_document_id"])

    def test_27_list_detail_update_delete_http(self):
        doc_id = self.client.post("/knowledge/documents", json=FIXTURE).json()["document_id"]
        self.assertEqual(self.client.get("/knowledge/documents").json()["total"], 1)
        self.assertEqual(self.client.get(f"/knowledge/documents/{doc_id}").status_code, 200)
        changed = {**FIXTURE, "content": "DEMO 更新正文"}
        self.assertEqual(self.client.put(f"/knowledge/documents/{doc_id}", json=changed).status_code, 200)
        self.assertEqual(self.client.delete(f"/knowledge/documents/{doc_id}").status_code, 200)
        self.assertEqual(self.client.get(f"/knowledge/documents/{doc_id}").status_code, 404)

    def test_28_json_object_and_array_upload(self):
        raw = json.dumps(FIXTURE, ensure_ascii=False).encode()
        self.assertEqual(self.client.post("/knowledge/upload", files={"file": ("demo.json", raw, "application/json")}).json()["created"], 1)
        second = {**FIXTURE, "title": "DEMO second", "intake": "2028"}
        other = make_kb(); api_main._admission_knowledge = other
        array_raw = json.dumps([FIXTURE, second], ensure_ascii=False).encode()
        self.assertEqual(self.client.post("/knowledge/upload", files={"file": ("demo.json", array_raw, "application/json")}).json()["created"], 2)

    def test_29_markdown_txt_and_invalid_upload(self):
        other = make_kb(); api_main._admission_knowledge = other
        md = self.client.post("/knowledge/upload", files={"file": ("demo.md", b"# DEMO\ntext", "text/markdown")})
        self.assertEqual(md.json()["created"], 1)
        api_main._admission_knowledge = make_kb()
        txt = self.client.post("/knowledge/upload", files={"file": ("demo.txt", b"DEMO text", "text/plain")})
        self.assertEqual(txt.json()["created"], 1)
        self.assertEqual(self.client.post("/knowledge/upload", files={"file": ("bad.exe", b"x", "application/octet-stream")}).status_code, 415)
        self.assertEqual(self.client.post("/knowledge/upload", files={"file": ("empty.txt", b"", "text/plain")}).status_code, 422)

    def test_30_rag_off_and_forbidden_fields(self):
        self.assertFalse(api_main._rag_enabled)
        response = self.client.post("/knowledge/documents", json={**FIXTURE, "collection": "forbidden_collection"})
        self.assertEqual(response.status_code, 422)
        response = self.client.post("/knowledge/documents", json={**FIXTURE, "document_id": "forced"})
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
