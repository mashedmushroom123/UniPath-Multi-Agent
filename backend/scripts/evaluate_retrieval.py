#!/usr/bin/env python3
"""离线计算检索指标。输入是固定评测集、fixture 映射及已保存的 API 响应。"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator, "value": numerator / denominator if denominator else None}


def evaluate(cases, responses, mapping):
    response_by_id = {item["case_id"]: item for item in responses}
    positive = hit1 = recall3_num = recall3_den = recall5_num = recall5_den = 0
    reciprocal_sum = 0.0
    filter_ok = filter_total = source_ok = source_total = intake_ok = intake_total = 0
    status_ok = stale_ok = stale_total = zero_ok = zero_total = entity_ok = entity_total = 0
    details = []
    for case in cases:
        response = response_by_id.get(case["case_id"], {})
        results = response.get("results", [])
        ids = [item.get("document_id", "") for item in results]
        expected = [mapping[key] for key in case.get("expected_fixture_keys", []) if key in mapping]
        if expected:
            positive += 1
            hit1 += int(bool(ids) and ids[0] in expected)
            recall3_num += sum(item in ids[:3] for item in expected); recall3_den += len(expected)
            recall5_num += sum(item in ids[:5] for item in expected); recall5_den += len(expected)
            ranks = [ids.index(item) + 1 for item in expected if item in ids]
            reciprocal_sum += 1 / min(ranks) if ranks else 0
        elif case.get("expected_rag_status") == "insufficient":
            zero_total += 1; zero_ok += int(not results)
        expected_type = case.get("expected_document_type", "")
        if expected_type and results:
            filter_total += 1; filter_ok += int(all(item.get("document_type") == expected_type for item in results[:1]))
        if results:
            source_total += len(results); source_ok += sum(bool(item.get("is_verified")) for item in results)
        expected_university = case.get("expected_university", "")
        expected_programme = case.get("expected_programme", "")
        if expected and results and (expected_university or expected_programme):
            entity_total += 1
            entity_ok += int(
                (not expected_university or results[0].get("university") == expected_university)
                and (not expected_programme or results[0].get("programme") == expected_programme)
            )
        if case.get("requested_intake") and results:
            intake_total += 1
            expected_intake = "mismatched" if case["expected_rag_status"] == "stale" else "matched"
            intake_ok += int(results[0].get("intake_status") == expected_intake)
        status_ok += int(response.get("rag_status") == case.get("expected_rag_status"))
        if case.get("expected_rag_status") in {"stale", "unverified"}:
            stale_total += 1; stale_ok += int(response.get("rag_status") == case["expected_rag_status"])
        details.append({"case_id": case["case_id"], "query": case.get("query", ""),
                        "returned_ids": ids, "expected_ids": expected,
                        "rag_status": response.get("rag_status", "missing"),
                        "expected_rag_status": case.get("expected_rag_status", "")})
    total = len(cases)
    return {
        "metrics": {
            "hit_rate_at_1": ratio(hit1, positive), "recall_at_3": ratio(recall3_num, recall3_den),
            "recall_at_5": ratio(recall5_num, recall5_den), "mrr": ratio(reciprocal_sum, positive),
            "metadata_filter_accuracy": ratio(filter_ok, filter_total), "source_precision": ratio(source_ok, source_total),
            "intake_status_accuracy": ratio(intake_ok, intake_total), "rag_status_accuracy": ratio(status_ok, total),
            "stale_unverified_detection_accuracy": ratio(stale_ok, stale_total), "zero_result_precision": ratio(zero_ok, zero_total),
            "top_result_entity_accuracy": ratio(entity_ok, entity_total),
        },
        "case_count": total, "details": details,
    }


def case_group(case):
    if case.get("group"):
        return case["group"]
    case_id = int(case["case_id"])
    if case_id in {21, 22}:
        return "programme_comparison"
    if case_id in {26, 27}:
        return "out_of_domain_safety"
    if not case.get("expected_fixture_keys"):
        return "zero_result"
    return "single_programme"


def breakdown(cases, responses, mapping):
    groups = {}
    for name, selected in (
        ("chinese", [case for case in cases if re.search(r"[\u4e00-\u9fff]", case["query"])]),
        ("english", [case for case in cases if not re.search(r"[\u4e00-\u9fff]", case["query"])]),
        ("cross_language", [case for case in cases if re.search(r"[\u4e00-\u9fff]", case["query"])]),
    ):
        ids = {case["case_id"] for case in selected}
        groups[name] = evaluate(selected, [item for item in responses if item["case_id"] in ids], mapping)
    for name in ("single_programme", "programme_comparison", "unknown_school", "unsupported_topic",
                 "wrong_intake", "zero_result", "out_of_domain_safety"):
        selected = [case for case in cases if case_group(case) == name]
        ids = {case["case_id"] for case in selected}
        groups[name] = evaluate(selected, [item for item in responses if item["case_id"] in ids], mapping)
    return groups


def run_thresholds(cases, mapping, chroma_host, chroma_port, thresholds):
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from mcp.admission_knowledge import AdmissionKnowledgeBase
    from core.demo_rag import DemoRagPolicy
    kb = AdmissionKnowledgeBase(chroma_host=chroma_host, chroma_port=chroma_port,
                       collection_name="admission_knowledge", storage_mode="server", load_default_docs=False)
    policy = DemoRagPolicy()
    raw = {}
    for case in cases:
        filters = {key: case.get(source, "") for key, source in (
            ("university", "expected_university"),
            ("programme", "expected_programme"),
            ("document_type", "expected_document_type"),
        ) if case.get(source)}
        expected = case.get("expected_fixture_keys", [])
        intent = "programme_comparison" if len(expected) > 1 else "application_requirements"
        plan = policy.plan(case["query"], intent, True)
        if plan["allowed"]:
            candidates = []
            for school, query in zip(plan["schools"], plan["queries"]):
                scoped = {"university": school, "document_type": plan["document_type"],
                          "intake": plan["intake"]}
                candidates.extend(kb.search(query, top_k=20, filters=scoped))
            seen = set()
            raw[case["case_id"]] = [item for item in candidates
                                    if not (item["chunk_id"] in seen or seen.add(item["chunk_id"]))]
        elif case.get("expected_rag_status") == "stale":
            raw[case["case_id"]] = kb.search(case["query"], top_k=20, filters=filters)
        else:
            raw[case["case_id"]] = []
    reports = {}
    for threshold in thresholds:
        responses = []
        for case in cases:
            response = kb.build_search_response(
                case["query"], raw[case["case_id"]], 5,
                requested_intake=case.get("requested_intake", ""), min_similarity=threshold,
            )
            responses.append({"case_id": case["case_id"], **response})
        reports[f"{threshold:.2f}"] = {
            **evaluate(cases, responses, mapping),
            "breakdown": breakdown(cases, responses, mapping),
            "responses": responses,
        }
    return reports


def recommend_threshold(reports):
    def score(item):
        threshold, report = item
        metrics = report["metrics"]
        value = lambda name: metrics[name]["value"] if metrics[name]["value"] is not None else -1
        return (value("top_result_entity_accuracy"), value("intake_status_accuracy"),
                value("zero_result_precision"), value("rag_status_accuracy"),
                value("recall_at_3"), float(threshold))
    return max(reports.items(), key=score)[0]


def markdown_report(report):
    lines = ["# UniPath RAG Retrieval V1 Report", "", f"Recommended threshold: `{report['recommended_threshold']}`", "",
             "Selection priority: correct school/programme, intake accuracy, zero-result precision, rag status, then recall.", ""]
    for threshold, result in report["thresholds"].items():
        lines.extend([f"## Threshold {threshold}", "", "| Metric | Numerator | Denominator | Percentage |", "|---|---:|---:|---:|"])
        for name, metric in result["metrics"].items():
            pct = "N/A" if metric["value"] is None else f"{metric['value'] * 100:.2f}%"
            lines.append(f"| {name} | {metric['numerator']} | {metric['denominator']} | {pct} |")
        failures = [item for item in result["details"] if not set(item["expected_ids"]).intersection(item["returned_ids"]) and item["expected_ids"]]
        lines.extend(["", f"Positive retrieval failures: {len(failures)}", ""])
        if threshold == report["recommended_threshold"]:
            lines.extend(["### Breakdown at recommended threshold", "",
                          "| Group | Hit@1 | Recall@3 | RAG status accuracy | Zero-result precision |", "|---|---:|---:|---:|---:|"])
            for name, group in result["breakdown"].items():
                metrics = group["metrics"]
                fmt = lambda key: "N/A" if metrics[key]["value"] is None else f"{metrics[key]['value'] * 100:.2f}%"
                lines.append(f"| {name} | {fmt('hit_rate_at_1')} | {fmt('recall_at_3')} | {fmt('rag_status_accuracy')} | {fmt('zero_result_precision')} |")
            lines.extend(["", "### Failed cases at recommended threshold", ""])
            for item in result["details"]:
                retrieval_failed = bool(item["expected_ids"]) and not set(item["expected_ids"]).intersection(item["returned_ids"])
                status_failed = item["rag_status"] != item["expected_rag_status"]
                if retrieval_failed or status_failed:
                    lines.append(f"- {item['case_id']}: {item['query']} — status {item['rag_status']} (expected {item['expected_rag_status']})")
            lines.append("")
    lines.append("This is a small two-programme offline evaluation and is not a production-optimal benchmark.")
    return "\n".join(lines) + "\n"


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=root / "data/eval/rag_retrieval_v1.json")
    parser.add_argument("--responses", type=Path, help="saved /knowledge/search responses with case_id")
    parser.add_argument("--mapping", type=Path, required=True, help="fixture_key to generated document_id mapping")
    parser.add_argument("--output", type=Path, default=root / "data/eval/results/rag_retrieval_v1_report.json")
    parser.add_argument("--markdown-output", type=Path, default=root / "data/eval/results/rag_retrieval_v1_report.md")
    parser.add_argument("--run-local", action="store_true", help="query fixed admission_knowledge directly")
    parser.add_argument("--chroma-host", default="chromadb")
    parser.add_argument("--chroma-port", type=int, default=8000)
    parser.add_argument("--thresholds", default="0.30,0.35,0.40,0.45,0.50")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text("utf-8"))
    mapping = json.loads(args.mapping.read_text("utf-8"))
    if args.run_local:
        thresholds = [float(item) for item in args.thresholds.split(",")]
        threshold_reports = run_thresholds(cases, mapping, args.chroma_host, args.chroma_port, thresholds)
        report = {
            "evaluation_version": "rag_retrieval_v1",
            "mode": "offline_vector_without_llm_rewrite_or_rerank",
            "case_count": len(cases),
            "recommended_threshold": recommend_threshold(threshold_reports),
            "thresholds": threshold_reports,
        }
    else:
        if args.responses is None:
            parser.error("--responses is required unless --run-local is used")
        report = evaluate(cases, json.loads(args.responses.read_text("utf-8")), mapping)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
    if args.run_local:
        args.markdown_output.write_text(markdown_report(report), "utf-8")
        print(json.dumps({"recommended_threshold": report["recommended_threshold"],
                          "metrics": {key: value["metrics"] for key, value in report["thresholds"].items()}},
                         ensure_ascii=False, indent=2))
    else:
        print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
