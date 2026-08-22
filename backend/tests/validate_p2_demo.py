"""对运行中的 UniPath 执行 P2 DEMO 生命周期；始终清理临时文档。"""
import json
import pathlib
import urllib.parse
import urllib.request


BASE = "http://127.0.0.1:8100"
FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "demo_search_documents.json"


def request(path, method="GET", payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, data=body, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=90) as response:
        return json.load(response)


def main():
    documents = json.loads(FIXTURE.read_text("utf-8"))
    created = []
    try:
        for document in documents:
            created.append(request("/knowledge/documents", "POST", document)["document_id"])
        cases = [
            {"query": "DEMO Analytics entry requirements", "top_k": 3},
            {"query": "DEMO curriculum capstone", "top_k": 3, "filters": {"document_type": "curriculum"}},
            {"query": "DEMO 2027 requirements", "top_k": 3, "requested_intake": "2027"},
            {"query": "DEMO visa guidance", "top_k": 3, "filters": {"source_type": "government"}},
        ]
        summaries = []
        for case in cases:
            result = request("/knowledge/search", "POST", case)
            summaries.append({
                "status": result["rag_status"], "count": result["returned_count"],
                "documents": [item["document_id"] for item in result["results"]],
            })
        legacy = request("/search?" + urllib.parse.urlencode({"query": "DEMO Analytics", "topK": 2}), "POST")
        print(json.dumps({"searches": summaries, "legacy_status": legacy["rag_status"]}, ensure_ascii=False))
    finally:
        for document_id in created:
            request(f"/knowledge/documents/{document_id}", "DELETE")


if __name__ == "__main__":
    main()
