import json
import pathlib
import sys
import tempfile
import unittest

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from admission_docs_common import approved_manifest, validate_directory
from evaluate_retrieval import evaluate


DOMAINS = {"Example University": ["example.edu"]}


def document(**changes):
    value = {
        "fixture_key": "example_entry", "title": "Example University MSc Analytics entry requirements",
        "content": "Official minimum requirement summary; admission is not guaranteed.",
        "university": "Example University", "programme": "MSc Analytics", "country": "United Kingdom",
        "degree": "Master", "intake": "2026", "document_type": "entry_requirements",
        "source_url": "https://example.edu/msc-analytics", "source_type": "official",
        "retrieved_at": "2026-08-21", "language": "en",
    }
    return {**value, **changes}


class ValidationTests(unittest.TestCase):
    def run_validation(self, docs):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            (root / "docs.json").write_text(json.dumps(docs), "utf-8")
            domains = root / "official_domains.json"; domains.write_text(json.dumps(DOMAINS), "utf-8")
            return validate_directory(root, domains)

    def test_01_valid_document_passes(self):
        self.assertEqual(len(self.run_validation([document()])["passed"]), 1)

    def test_02_missing_required_fails(self):
        self.assertTrue(self.run_validation([document(title="")])["failures"])

    def test_03_http_url_fails(self):
        self.assertTrue(self.run_validation([document(source_url="http://example.edu/x")])["failures"])

    def test_04_wrong_domain_fails(self):
        self.assertTrue(self.run_validation([document(source_url="https://example.com/x")])["failures"])

    def test_05_subdomain_passes(self):
        self.assertFalse(self.run_validation([document(source_url="https://study.example.edu/x")])["failures"])

    def test_06_invalid_enum_fails(self):
        self.assertTrue(self.run_validation([document(document_type="unknown")])["failures"])

    def test_07_invalid_date_fails(self):
        self.assertTrue(self.run_validation([document(retrieved_at="today")])["failures"])

    def test_08_invalid_intake_fails(self):
        self.assertTrue(self.run_validation([document(intake="2026 maybe")])["failures"])

    def test_09_blocked_marker_fails(self):
        self.assertTrue(self.run_validation([document(content="待确认")])["failures"])

    def test_10_duplicate_business_key_fails(self):
        docs = [document(), document(fixture_key="other", content="different")]
        self.assertTrue(self.run_validation(docs)["failures"])

    def test_11_url_unchecked_is_warning(self):
        self.assertTrue(self.run_validation([document()])["warnings"])

    def test_12_pending_manifest_not_approved(self):
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp)
            (path / "review_manifest.json").write_text(json.dumps({"items": [{"file": "x", "review_status": "pending"}]}), "utf-8")
            self.assertFalse(approved_manifest(path)[0])

    def test_13_approved_manifest_requires_all_checks(self):
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp)
            (path / "docs.json").write_text(json.dumps([document()]), "utf-8")
            item = {"file": "docs.json", "fixture_key": "example_entry", "reviewer": "Human", "reviewed_at": "2026-08-21", "review_status": "approved", "source_checked": True, "intake_checked": True, "content_checked": True}
            (path / "review_manifest.json").write_text(json.dumps({"items": [item]}), "utf-8")
            self.assertTrue(approved_manifest(path)[0])

    def test_16_automated_manifest_requires_metadata_check(self):
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp)
            (path / "docs.json").write_text(json.dumps([document()]), "utf-8")
            item = {"file": "docs.json", "fixture_key": "example_entry", "reviewer": "automated_official_source_validation", "reviewed_at": "2026-08-22", "review_status": "approved", "review_method": "automated_official_source_validation", "source_checked": True, "intake_checked": True, "content_checked": True, "metadata_checked": False}
            (path / "review_manifest.json").write_text(json.dumps({"items": [item]}), "utf-8")
            self.assertFalse(approved_manifest(path)[0])


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cases = [{
            "case_id": "1", "expected_fixture_keys": ["key"], "expected_document_type": "entry_requirements",
            "requested_intake": "2026", "expected_rag_status": "grounded",
        }, {
            "case_id": "2", "expected_fixture_keys": [], "expected_document_type": "",
            "requested_intake": "", "expected_rag_status": "insufficient",
        }]

    def test_14_perfect_metrics_include_fractions(self):
        responses = [{"case_id": "1", "rag_status": "grounded", "results": [{"document_id": "id", "document_type": "entry_requirements", "is_verified": True, "intake_status": "matched"}]}, {"case_id": "2", "rag_status": "insufficient", "results": []}]
        report = evaluate(self.cases, responses, {"key": "id"})
        self.assertEqual(report["metrics"]["hit_rate_at_1"], {"numerator": 1, "denominator": 1, "value": 1.0})
        self.assertEqual(report["metrics"]["zero_result_precision"]["value"], 1.0)

    def test_15_missing_result_scores_zero(self):
        report = evaluate(self.cases, [], {"key": "id"})
        self.assertEqual(report["metrics"]["hit_rate_at_1"]["value"], 0.0)
        self.assertEqual(report["metrics"]["rag_status_accuracy"]["value"], 0.0)


if __name__ == "__main__":
    unittest.main()
