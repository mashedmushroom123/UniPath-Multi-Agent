"""P3A 院校资料校验共享逻辑；不连接数据库，也不读取 .env。"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen


DOCUMENT_TYPES = {
    "entry_requirements", "programme_overview", "deadline", "tuition", "scholarship",
    "language_requirements", "curriculum", "visa", "writing_requirement",
    "general_guidance", "other",
}
SOURCE_TYPES = {"official", "government", "university_pdf", "user_provided", "manual"}
REQUIRED = {
    "fixture_key", "title", "content", "university", "programme", "country", "degree",
    "intake", "document_type", "source_url", "source_type", "retrieved_at", "language",
}
BLOCKED_MARKERS = ("DEMO", "TODO", "待确认", "无法核验", "推测")
REVIEW_METHODS = {"manual", "automated_official_source_validation", "legacy_unspecified"}


def load_documents(directory: Path):
    documents = []
    for path in sorted(directory.glob("*.json")):
        if path.name in {"review_manifest.json", "official_domains.json"}:
            continue
        value = json.loads(path.read_text("utf-8"))
        values = value if isinstance(value, list) else [value]
        documents.extend((path, index, item) for index, item in enumerate(values))
    return documents


def validate_directory(directory: Path, domains_path: Path, check_urls: bool = False):
    domains = json.loads(domains_path.read_text("utf-8"))
    passed, warnings, failures = [], [], []
    business_keys, content_hashes = {}, {}
    for path, index, doc in load_documents(directory):
        label = f"{path.name}[{index}]"
        errors = []
        if not isinstance(doc, dict):
            failures.append({"item": label, "errors": ["document must be an object"]})
            continue
        missing = sorted(field for field in REQUIRED if not str(doc.get(field, "")).strip())
        if missing:
            errors.append("missing fields: " + ", ".join(missing))
        if doc.get("document_type") not in DOCUMENT_TYPES:
            errors.append("invalid document_type")
        if doc.get("source_type") not in SOURCE_TYPES:
            errors.append("invalid source_type")
        parsed = urlparse(str(doc.get("source_url", "")))
        if parsed.scheme != "https" or not parsed.netloc:
            errors.append("source_url must be HTTPS")
        allowed = domains.get(str(doc.get("university", "")), [])
        host = (parsed.hostname or "").casefold()
        if not allowed or not any(host == domain or host.endswith("." + domain) for domain in allowed):
            errors.append("source domain is not on the university whitelist")
        try:
            date.fromisoformat(str(doc.get("retrieved_at", "")))
        except ValueError:
            errors.append("retrieved_at must be YYYY-MM-DD")
        intake = str(doc.get("intake", ""))
        if intake != "general" and not (len(intake) == 4 and intake.isdigit()):
            errors.append("intake must be a four-digit year or general")
        serialized = json.dumps(doc, ensure_ascii=False)
        marker_hits = []
        for marker in BLOCKED_MARKERS:
            matched = re.search(r"\bDEMO\b", serialized, re.IGNORECASE) if marker == "DEMO" else marker in serialized
            if matched:
                marker_hits.append(marker)
        if marker_hits:
            errors.append("blocked review marker found: " + ", ".join(marker_hits))

        business_raw = "|".join(str(doc.get(key, "")).strip().casefold() for key in (
            "source_url", "university", "programme", "intake", "document_type"
        ))
        business_key = hashlib.sha256(business_raw.encode()).hexdigest()
        content_payload = {key: doc.get(key, "") for key in sorted(REQUIRED - {"fixture_key"})}
        content_hash = hashlib.sha256(json.dumps(content_payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        for value, seen, kind in ((business_key, business_keys, "business_key"), (content_hash, content_hashes, "content_hash")):
            if value in seen:
                errors.append(f"duplicate {kind} with {seen[value]}")
            else:
                seen[value] = label

        if errors:
            failures.append({"item": label, "errors": errors})
            continue
        if check_urls:
            try:
                request = Request(doc["source_url"], method="HEAD", headers={"User-Agent": "UniPath-review/1.0"})
                with urlopen(request, timeout=10) as response:
                    if response.status >= 400:
                        warnings.append({"item": label, "warning": f"URL returned HTTP {response.status}"})
            except Exception as ex:
                warnings.append({"item": label, "warning": f"URL reachability not verified: {type(ex).__name__}"})
        else:
            warnings.append({"item": label, "warning": "URL reachability not checked; use --check-urls or review manually"})
        passed.append(label)
    return {"passed": passed, "warnings": warnings, "failures": failures}


def approved_manifest(directory: Path):
    path = directory / "review_manifest.json"
    if not path.exists():
        return False, "review_manifest.json is missing"
    manifest = json.loads(path.read_text("utf-8"))
    documents = [item for _, _, item in load_documents(directory)]
    document_keys = {item.get("fixture_key") for item in documents}
    manifest_keys = {item.get("fixture_key") for item in manifest.get("items", [])}
    if not documents or document_keys != manifest_keys:
        return False, "review manifest must contain exactly one item for every document fixture_key"
    for item in manifest.get("items", []):
        checks = all(item.get(key) is True for key in ("source_checked", "intake_checked", "content_checked"))
        method = item.get("review_method", "manual")
        if method not in REVIEW_METHODS:
            return False, f"invalid review_method: {item.get('file', 'unknown')}"
        if method == "automated_official_source_validation" and item.get("metadata_checked") is not True:
            return False, f"automated review requires metadata_checked: {item.get('file', 'unknown')}"
        try:
            date.fromisoformat(str(item.get("reviewed_at", "")))
        except ValueError:
            return False, f"reviewed_at must be YYYY-MM-DD: {item.get('file', 'unknown')}"
        if item.get("review_status") != "approved" or not item.get("reviewer") or not item.get("reviewed_at") or not checks:
            return False, f"review is not approved: {item.get('file', 'unknown')}"
    return True, "approved"
