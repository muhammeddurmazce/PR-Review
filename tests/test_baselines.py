"""Unit tests for `prdetect.cli.baselines` (Static Analysis, Alibaba OCR, and PR-Agent converters)."""
from __future__ import annotations

import json
from pathlib import Path

from prdetect.cli import baselines


def test_convert_static_rows_maps_rules_and_filters_tools() -> None:
    rows = [
        {
            "case_id": "inj-01-kusurlu",
            "is_defective": True,
            "diagnostics": [
                {
                    "tool": "ruff",
                    "rule": "S608",
                    "file": "halka/reporting/selectors.py",
                    "line": 38,
                    "message": "Possible SQL injection vector through string-based query construction",
                },
                {
                    "tool": "pyright",
                    "rule": "reportAttributeAccessIssue",
                    "file": "halka/reporting/selectors.py",
                    "line": 12,
                    "message": "Cannot access attribute 'id'",
                },
            ],
        }
    ]
    vaka_to_case = {"inj-01-kusurlu": "PR-42"}

    all_preds = baselines.convert_static_rows(rows, vaka_to_case)
    assert len(all_preds) == 2
    assert all_preds[0].case_id == "PR-42"
    assert all_preds[0].type == "sql_injection"
    assert all_preds[0].span.file == "halka/reporting/selectors.py"
    assert all_preds[0].span.start_line == 38
    assert all_preds[1].type == "reportAttributeAccessIssue"

    ruff_only = baselines.convert_static_rows(rows, vaka_to_case, tools={"ruff"})
    assert len(ruff_only) == 1
    assert ruff_only[0].detector == "static.ruff"


def test_parse_ocr_output_extracts_comments_and_infers_catalogue_types() -> None:
    payload = {
        "status": "success",
        "comments": [
            {
                "path": "halka/reporting/selectors.py",
                "start_line": 36,
                "end_line": 39,
                "content": "Raw SQL query built with f-string allows SQL injection.",
                "category": "security",
                "severity": "critical",
            },
            {
                "path": "halka/billing/services.py",
                "start_line": 44,
                "end_line": 44,
                "content": "Missing transaction.atomic around multi-step balance update.",
                "category": "bug",
                "severity": "high",
            },
        ],
    }
    preds = baselines.parse_ocr_output("PR-42", payload)
    assert len(preds) == 2
    assert preds[0].case_id == "PR-42"
    assert preds[0].span.file == "halka/reporting/selectors.py"
    assert preds[0].span.start_line == 36
    assert preds[0].span.end_line == 39
    assert preds[0].type == "sql_injection"
    assert preds[0].confidence == 0.95
    assert preds[1].type == "missing_transaction"
    assert preds[1].confidence == 0.85


def test_parse_pr_agent_output_handles_improve_and_review_json() -> None:
    payload = {
        "code_suggestions": [
            {
                "relevant_file": "zincir/pipeline/replay.py",
                "relevant_lines_start": 18,
                "relevant_lines_end": 22,
                "label": "security",
                "suggestion_content": "Avoid pickle.loads on untrusted payload to prevent unsafe deserialization.",
                "score": 9,
            }
        ],
        "review": {
            "key_issues_to_review": [
                {
                    "relevant_file": "zincir/runtime/deadletter.py",
                    "start_line": 14,
                    "end_line": 16,
                    "issue_header": "Possible Bug",
                    "issue_content": "Exception is caught and silently ignored (bare except pass).",
                }
            ]
        },
    }
    preds = baselines.parse_pr_agent_output("PR-2", payload)
    assert len(preds) == 2
    assert preds[0].span.file == "zincir/pipeline/replay.py"
    assert preds[0].span.start_line == 18
    assert preds[0].span.end_line == 22
    assert preds[0].type == "unsafe_deserialization"
    assert preds[0].confidence == 0.9
    assert preds[1].span.file == "zincir/runtime/deadletter.py"
    assert preds[1].span.start_line == 14
    assert preds[1].type == "swallowed_exception"


def test_cli_import_static_end_to_end(tmp_path: Path) -> None:
    static_file = tmp_path / "static.jsonl"
    static_file.write_text(
        json.dumps(
            {
                "case_id": "replay-01-kusurlu",
                "is_defective": True,
                "diagnostics": [
                    {
                        "tool": "ruff",
                        "rule": "F841",
                        "file": "tests/test_replay.py",
                        "line": 12,
                        "message": "Local variable `ilk` is assigned to but never used",
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "runs"
    rc = baselines.main(
        [
            "import-static",
            "--repo",
            "zincir_dev",
            "--input",
            str(static_file),
            "--run-id",
            "test-static-run",
            "--out",
            str(out_dir),
            "--quiet",
        ]
    )
    assert rc == 0
    pred_file = out_dir / "test-static-run" / "predictions.jsonl"
    assert pred_file.exists()
    rows = [json.loads(line) for line in pred_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["case_id"] == "PR-2"
    assert rows[0]["type"] == "unused_symbol"


def test_a_zincir_case_fetched_from_github_maps_to_its_corpus_id_by_branch() -> None:
    from prdetect.cases import Case

    def case(case_id: str, pull_request: dict) -> Case:
        return Case(case_id=case_id, pr_title="t", pr_description="", changed_files=(),
                    deleted_files=(), added_lines={}, head_files={}, context_files={}, diff="",
                    pull_request=pull_request)

    fetched = case("PR-2", {"id": 2, "source_branch": "pr/replay-01-kusurlu"})
    loaded = case("PR-3", {"id": 3, "vaka_kimligi": "dlq-01-temiz"})
    assert baselines.case_to_vaka_map("zincir_dev", [fetched, loaded]) == {
        "PR-2": "replay-01-kusurlu", "PR-3": "dlq-01-temiz"}
