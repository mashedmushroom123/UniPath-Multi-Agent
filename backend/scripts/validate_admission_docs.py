#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from admission_docs_common import validate_directory


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Validate UniPath admission document files")
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT / "data/admission_docs/pending_review")
    parser.add_argument("--check-urls", action="store_true")
    args = parser.parse_args()
    report = validate_directory(args.directory, ROOT / "data/admission_docs/official_domains.json", args.check_urls)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(1 if report["failures"] else 0)


if __name__ == "__main__":
    main()
