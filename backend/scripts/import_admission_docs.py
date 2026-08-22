#!/usr/bin/env python3
"""显式导入 reviewed 资料。默认 dry-run；不读取 .env，不允许指定 collection。"""
import argparse
import collections
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from admission_docs_common import approved_manifest, load_documents, validate_directory


ROOT = Path(__file__).resolve().parents[1]
REVIEWED = ROOT / "data/admission_docs/reviewed"


def post_document(base_url, document):
    payload = {key: value for key, value in document.items() if key != "fixture_key"}
    request = Request(
        base_url.rstrip("/") + "/knowledge/documents",
        data=json.dumps(payload).encode(), method="POST", headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=60) as response:
            return response.status, json.load(response)
    except Exception as ex:
        if hasattr(ex, "read"):
            return getattr(ex, "code", 500), json.loads(ex.read().decode())
        return 500, {"detail": f"{type(ex).__name__}: import request failed"}


def get_json(url):
    with urlopen(url, timeout=60) as response:
        return json.load(response)


def existing_business_keys(base_url):
    listing = get_json(base_url.rstrip("/") + "/knowledge/documents?" + urlencode({"limit": 100, "offset": 0}))
    business_keys = {
        (item.get("metadata", {}).get("source_url", "").rstrip("/").casefold(),
         item.get("metadata", {}).get("university", "").casefold(),
         item.get("metadata", {}).get("programme", "").casefold(),
         item.get("metadata", {}).get("intake", "").casefold(),
         item.get("metadata", {}).get("document_type", "").casefold())
        for item in listing.get("items", [])
    }
    return listing.get("total", 0), business_keys


def business_key(item):
    return (
        item["source_url"].rstrip("/").casefold(), item["university"].casefold(),
        item["programme"].casefold(), item["intake"].casefold(), item["document_type"].casefold(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="actually import reviewed documents")
    parser.add_argument("--base-url", default="http://127.0.0.1:8100")
    args = parser.parse_args()
    validation = validate_directory(REVIEWED, ROOT / "data/admission_docs/official_domains.json")
    if validation["failures"]:
        print(json.dumps({"status": "blocked", "validation": validation}, ensure_ascii=False, indent=2))
        raise SystemExit(1)
    approved, reason = approved_manifest(REVIEWED)
    documents = [item for _, _, item in load_documents(REVIEWED)]
    summary = {
        "mode": "apply" if args.apply else "dry-run", "documents": len(documents),
        "universities": sorted({item["university"] for item in documents}),
        "programmes": sorted({item["programme"] for item in documents}),
        "document_types": sorted({item["document_type"] for item in documents}),
        "document_type_distribution": dict(sorted(collections.Counter(item["document_type"] for item in documents).items())),
        "source_type_distribution": dict(sorted(collections.Counter(item["source_type"] for item in documents).items())),
        "intake_distribution": dict(sorted(collections.Counter(item["intake"] for item in documents).items())),
    }
    existing_count, existing_keys = existing_business_keys(args.base_url)
    new_documents = [item for item in documents if business_key(item) not in existing_keys]
    summary.update({"existing_documents": existing_count,
                    "estimated_skipped_existing": len(documents) - len(new_documents),
                    "estimated_conflicts": 0, "estimated_created": len(new_documents),
                    "estimated_failed": 0})
    if not args.apply:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    if not approved:
        print(json.dumps({"status": "blocked", "reason": reason, **summary}, ensure_ascii=False, indent=2))
        raise SystemExit(1)
    results = [{"fixture_key": item["fixture_key"], "status": "skipped_existing", "http_status": None}
               for item in documents if business_key(item) in existing_keys]
    mapping_path = ROOT / "data/eval/results/rag_fixture_mapping.json"
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    mapping = json.loads(mapping_path.read_text("utf-8")) if mapping_path.exists() else {}
    for document in new_documents:
        status, result = post_document(args.base_url, document)
        state = "created" if status == 201 else "conflict" if status == 409 else "failed"
        results.append({"fixture_key": document["fixture_key"], "status": state, "http_status": status})
        if state == "created":
            mapping[document["fixture_key"]] = result["document_id"]
    output = {**summary, "results": results, "fixture_mapping": mapping}
    mapping_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if any(item["status"] == "failed" for item in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
