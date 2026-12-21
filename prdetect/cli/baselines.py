"""Import or run external baseline tools (Static Analysis, Alibaba OCR, Qodo PR-Agent)
and write standard `runs/<run-id>/predictions.jsonl` + `config.json` for `prdetect.cli.report`.

Usage:
    # 1. Import pre-recorded static analysis diagnostics (Ruff + Pyright)
    python -m prdetect.cli.baselines import-static \\
        --repo genis_olcum_reposu \\
        --input runs-old/static-halka/static.jsonl \\
        --run-id static-halka

    # 2. Run Alibaba Open Code Review (../open-code-review/ocr)
    python -m prdetect.cli.baselines run-ocr \\
        --repo genis_olcum_reposu \\
        --run-id ocr-halka --resume

    # 3. Run Qodo/CodiumAI PR-Agent (../pr-agent)
    python -m prdetect.cli.baselines run-pr-agent \\
        --repo genis_olcum_reposu \\
        --run-id pr-agent-halka --resume
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from prdetect import paths, settings
from prdetect.cases import Case, Prediction, Span, load_cases, prediction_row
from prdetect.cli import runs
from prdetect.detect import ollama

DEFAULT_OCR_BIN = paths.ROOT.parent / "open-code-review" / "ocr"
DEFAULT_PR_AGENT_DIR = paths.ROOT.parent / "pr-agent"
DEFAULT_PR_AGENT_PYTHON = DEFAULT_PR_AGENT_DIR / ".venv" / "bin" / "python"

# Mapping from static analyzer rule codes (Ruff, Bandit, SonarQube, Semgrep, Gitleaks, Pyright)
# to prdetect's defect catalogue types. Rules without an exact catalogue counterpart keep their
# raw rule identifier so they still score at pr_binary, file, and location rungs.
STATIC_RULE_TO_TYPE: dict[str, str] = {
    # SQL / Command injection
    "S608": "sql_injection",
    "B608": "sql_injection",
    "S602": "command_injection",
    "B602": "command_injection",
    "S605": "command_injection",
    "B605": "command_injection",
    # Deserialization / XML / eval
    "S506": "unsafe_deserialization",
    "B506": "unsafe_deserialization",
    "S301": "unsafe_deserialization",
    "B301": "unsafe_deserialization",
    "S314": "unsafe_deserialization",
    "B314": "unsafe_deserialization",
    "S307": "dynamic_code_execution",
    "B307": "dynamic_code_execution",
    "S102": "dynamic_code_execution",
    "B102": "dynamic_code_execution",
    # Crypto / PRNG
    "S324": "weak_crypto_primitive",
    "B324": "weak_crypto_primitive",
    "S311": "weak_crypto_primitive",
    "B311": "weak_crypto_primitive",
    # Hardcoded secrets / credentials
    "S105": "hardcoded_credential",
    "B105": "hardcoded_credential",
    "S106": "hardcoded_credential",
    "B106": "hardcoded_credential",
    "S107": "hardcoded_credential",
    "B107": "hardcoded_credential",
    "S2068": "hardcoded_credential",
    "stripe-access-token": "hardcoded_credential",
    "generic-api-key": "hardcoded_credential",
    # XSS / Logging / Transport / Timeout
    "raw-html-format": "xss",
    "logger-credential-disclosure": "secret_in_log",
    "S501": "insecure_transport",
    "B501": "insecure_transport",
    "S113": "missing_timeout",
    "B113": "missing_timeout",
    # Dead code / Unused symbols / Exceptions / Defaults
    "F401": "unused_symbol",
    "F841": "unused_symbol",
    "S1172": "unused_symbol",
    "S1481": "unused_symbol",
    "S1763": "unreachable_code",
    "B006": "mutable_default_argument",
    "S110": "swallowed_exception",
    "B110": "swallowed_exception",
    "BLE001": "broad_except",
    "DTZ001": "naive_datetime",
    "DTZ005": "naive_datetime",
    # Pyright diagnostics
    "reportOptionalMemberAccess": "null_deref",
    "reportOptionalSubscript": "null_deref",
    "reportOptionalCall": "null_deref",
    "reportArgumentType": "wrong_argument",
    "reportCallIssue": "wrong_argument",
}

# Keyword heuristics to map free-text LLM baseline comments (Alibaba OCR / PR-Agent)
# to the closest prdetect catalogue type for family/type rung evaluation.
_TEXT_TYPE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bsql[_\s-]*inject|raw\s+sql|f-string.*select\b", re.I), "sql_injection"),
    (re.compile(r"\bcommand[_\s-]*inject|shell\s*=\s*true|os\.system\b", re.I), "command_injection"),
    (re.compile(r"\bxss\b|cross-site\s+scripting|mark_safe|unescaped\s+html", re.I), "xss"),
    (re.compile(r"\bssrf\b|server-side\s+request\s+forgery", re.I), "ssrf_unvalidated_fetch"),
    (re.compile(r"\bpickle\.loads?|yaml\.load\b|unsafe[_\s-]*deserializ|xml\.etree", re.I), "unsafe_deserialization"),
    (re.compile(r"\bpath[_\s-]*traversal|\.\./|directory\s+traversal", re.I), "path_traversal"),
    (re.compile(r"\bopen[_\s-]*redirect", re.I), "open_redirect"),
    (re.compile(r"\bmass[_\s-]*assignment", re.I), "mass_assignment"),
    (re.compile(r"\bhardcoded[_\s-]*(secret|password|credential|token|key)|api[_\s-]*key.*literal", re.I), "hardcoded_credential"),
    (re.compile(r"\b(secret|password|token|credential).*log|log.*(secret|password|token)", re.I), "secret_in_log"),
    (re.compile(r"\bmd5\b|\bsha1\b|weak[_\s-]*(crypto|hash|digest)|random\.(random|randint|choice)", re.I), "weak_crypto_primitive"),
    (re.compile(r"\b(stack\s*trace|traceback|exception\s+detail|str\(e\)|error\s+detail).*(expos|leak|disclos|response)", re.I), "error_detail_disclosure"),
    (re.compile(r"\b(authz|authorization|permission|access\s+control|is_admin|check_object_permissions)\b", re.I), "missing_authz_check"),
    (re.compile(r"\b(tenant|organization|org_id|workspace|owner).*filter|cross-tenant|idor\b", re.I), "crossfile_ownership"),
    (re.compile(r"\b(sensitive|password|secret|internal).*serializ|expos.*field", re.I), "crossfile_data_exposure"),
    (re.compile(r"\bidempoten|dedup.*key|duplicate\s+guard", re.I), "crossfile_idempotency"),
    (re.compile(r"\b(order|sequence|sorting)\b.*(preserv|depend|consum|lost)", re.I), "crossfile_ordering"),
    (re.compile(r"\b(ms|millisecond|second|minute|unit)\b.*(mismatch|expect|convert)", re.I), "crossfile_unit_mismatch"),
    (re.compile(r"\b(swallow|silently\s+ignore|bare\s+except|except\s+exception.*pass)", re.I), "swallowed_exception"),
    (re.compile(r"\bbroad\s+except", re.I), "broad_except"),
    (re.compile(r"\b(error|failure|false|none)\b.*(propagat|ignored\s+by\s+caller|caller\s+assumes\s+success)", re.I), "crossfile_error_propagation"),
    (re.compile(r"\b(null|none)[_\s-]*(deref|pointer|attribute|access)|attributeerror.*none", re.I), "null_deref"),
    (re.compile(r"\boff[_\s-]*by[_\s-]*one\b|<=?\s*len\(|boundary\s+condition", re.I), "off_by_one"),
    (re.compile(r"\bkeyerror\b|unguarded.*dict|direct\s+dictionary\s+indexing", re.I), "unguarded_dict_access"),
    (re.compile(r"\brace\s+condition|missing[_\s-]*lock|select_for_update|thread[_\s-]*safe|concurrent", re.I), "missing_lock"),
    (re.compile(r"\btransaction\.atomic|missing[_\s-]*transaction", re.I), "missing_transaction"),
    (re.compile(r"\btimeout\b", re.I), "missing_timeout"),
    (re.compile(r"\bunbounded\s+retry|infinite\s+retry|retry.*without.*limit", re.I), "retry_without_bound"),
    (re.compile(r"\bn\+1\b|query\s+inside.*loop|work[_\s-]*in[_\s-]*loop", re.I), "work_in_loop"),
    (re.compile(r"\bunclosed\s+(file|resource|socket|connection)|context\s+manager", re.I), "unclosed_resource"),
    (re.compile(r"\bunreachable\s+code|dead\s+code\s+after\s+return", re.I), "unreachable_code"),
    (re.compile(r"\bunused\s+(variable|import|symbol|parameter)", re.I), "unused_symbol"),
    (re.compile(r"\bmutable\s+default\s+argument", re.I), "mutable_default_argument"),
    (re.compile(r"\bnaive\s+datetime|timezone", re.I), "naive_datetime"),
    (re.compile(r"\bfloat.*(money|currency|amount|price)|decimal", re.I), "float_money"),
    (re.compile(r"\bsilent[_\s-]*overwrite|overwrites?\s+existing", re.I), "silent_overwrite"),
    (re.compile(r"\bmissing\s+assert|no\s+assertion", re.I), "missing_assertion"),
    (re.compile(r"\bwrong\s+assertion|asserts?\s+on\s+mock", re.I), "wrong_assertion_target"),
    (re.compile(r"\bduplicat(ed?|e)\s+test", re.I), "duplicated_test_block"),
    (re.compile(r"\bduplicat(ed?|e)\s+(config|constant|setting)", re.I), "duplicated_config"),
    (re.compile(r"\bduplicat(ed?|e)\s+(code|block|logic|function)", re.I), "duplicated_block"),
    (re.compile(r"\bmisleading\s+name", re.I), "misleading_name"),
    (re.compile(r"\bwrong\s+argument|argument\s+order|positional\s+argument", re.I), "wrong_argument"),
    (re.compile(r"\bread\s+replica|stale\s+(cache|data)|wrong\s+data\s+source", re.I), "wrong_data_source"),
    (re.compile(r"\b(state|status)\s+check|invalid\s+state|never\s+assigned", re.I), "wrong_state_check"),
    (re.compile(r"\bunsafe\s+default|verify\s*=\s*false|debug\s*=\s*true", re.I), "unsafe_default"),
]


def infer_catalogue_type(text: str, fallback: str = "other") -> str:
    """Infer the closest prdetect catalogue type from a baseline comment's text and category."""
    for pattern, defect_type in _TEXT_TYPE_PATTERNS:
        if pattern.search(text):
            return defect_type
    return fallback or "other"


def resolve_local_git_repo(repo_slug: str) -> Path:
    """Return the local git repository path (`repolar/<bench>/repo`) for a dataset slug."""
    if repo_slug == "genis_olcum_reposu" or repo_slug.startswith("halka"):
        candidate = paths.ROOT / "repolar" / "halka_bench" / "repo"
    elif repo_slug.startswith("zincir"):
        candidate = paths.ROOT / "repolar" / "zincir_bench" / "repo"
    else:
        raise ValueError(f"Cannot resolve local git repository for {repo_slug!r}")
    if not (candidate / ".git").exists():
        raise FileNotFoundError(f"Local git repository not found at {candidate}")
    return candidate


def case_to_vaka_map(repo_slug: str, cases: Sequence[Case]) -> dict[str, str]:
    """Return `{case_id: vaka_kimligi}` (e.g. `{'PR-1': 'conc-03-temiz'}`) for a dataset."""
    mapping: dict[str, str] = {}
    missing: list[Case] = []
    for case in cases:
        vaka = case.pull_request.get("vaka_kimligi")
        if isinstance(vaka, str) and vaka:
            mapping[case.case_id] = vaka
        else:
            missing.append(case)

    # A zincir pull request fetched from GitHub carries no corpus id, but its branch is `pr/<vaka_kimligi>`.
    if repo_slug.startswith("zincir"):
        for case in list(missing):
            branch = case.pull_request.get("source_branch") or ""
            if branch.startswith("pr/"):
                mapping[case.case_id] = branch.removeprefix("pr/")
                missing.remove(case)

    if not missing:
        return mapping

    # For genis_olcum_reposu, map via (pr_title, is_defective) against repolar/halka_bench/corpus.jsonl
    corpus_path = paths.ROOT / "repolar" / "halka_bench" / "corpus.jsonl"
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file required for vaka_kimligi mapping not found: {corpus_path}")
    by_title_defect: dict[tuple[str, bool], str] = {}
    with corpus_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            by_title_defect[(row["baslik"], bool(row.get("kusurlar")))] = row["vaka_kimligi"]

    for case in missing:
        key = (case.pr_title, bool(case.is_defective))
        if key not in by_title_defect:
            raise KeyError(f"Could not map {case.case_id} ({case.pr_title!r}) to halka_bench corpus.jsonl")
        mapping[case.case_id] = by_title_defect[key]
    return mapping


def convert_static_rows(
    static_rows: Iterable[dict[str, Any]],
    vaka_to_case_id: dict[str, str],
    *,
    tools: set[str] | None = None,
) -> list[Prediction]:
    """Convert rows from `static.jsonl` (`{case_id: vaka_kimligi, diagnostics: [...]}`) to `Prediction`s."""
    predictions: list[Prediction] = []
    for row in static_rows:
        vaka = str(row.get("case_id", ""))
        case_id = vaka_to_case_id.get(vaka)
        if not case_id:
            continue
        for diag in row.get("diagnostics") or []:
            tool_name = str(diag.get("tool", "static"))
            if tools and tool_name not in tools:
                continue
            rule = str(diag.get("rule", "?"))
            file_path = str(diag.get("file", ""))
            line_no = int(diag.get("line") or 1)
            message = str(diag.get("message", ""))
            mapped_type = STATIC_RULE_TO_TYPE.get(rule, rule)
            predictions.append(
                Prediction(
                    case_id=case_id,
                    span=Span(file=file_path, start_line=line_no, end_line=line_no),
                    type=mapped_type,
                    confidence=1.0,
                    detector=f"static.{tool_name}",
                    stage="static",
                    message=f"[{tool_name}:{rule}] {message}".strip(),
                )
            )
    return predictions


def parse_ocr_output(case_id: str, payload: dict[str, Any]) -> list[Prediction]:
    """Convert Alibaba Open Code Review (`ocr review --format json`) output into `Prediction`s."""
    predictions: list[Prediction] = []
    comments = payload.get("comments") or []
    if not isinstance(comments, list):
        return predictions
    severity_conf = {"critical": 0.95, "high": 0.85, "medium": 0.70, "low": 0.50}
    for item in comments:
        if not isinstance(item, dict):
            continue
        path = str(item.get("path") or "").strip()
        if not path:
            continue
        start_line = int(item.get("start_line") or 1)
        end_line = int(item.get("end_line") or start_line)
        if end_line < start_line:
            end_line = start_line
        content = str(item.get("content") or "").strip()
        category = str(item.get("category") or "other").strip()
        severity = str(item.get("severity") or "medium").strip().lower()
        defect_type = infer_catalogue_type(f"{category} {content}", fallback=category)
        predictions.append(
            Prediction(
                case_id=case_id,
                span=Span(file=path, start_line=start_line, end_line=end_line),
                type=defect_type,
                confidence=severity_conf.get(severity, 0.75),
                detector="baseline.alibaba_ocr",
                stage="ocr",
                message=content[:240],
            )
        )
    return predictions


def parse_pr_agent_output(case_id: str, payload: dict[str, Any]) -> list[Prediction]:
    """Convert Qodo/CodiumAI PR-Agent `--json-output` (`review` and/or `improve`) into `Prediction`s."""
    predictions: list[Prediction] = []

    # 1. `improve` command structure: {"code_suggestions": [...]}
    suggestions = payload.get("code_suggestions")
    if isinstance(suggestions, list):
        for item in suggestions:
            if not isinstance(item, dict):
                continue
            path = str(item.get("relevant_file") or item.get("file") or "").strip().strip("`")
            if not path:
                continue
            start_line = int(item.get("relevant_lines_start") or item.get("start_line") or 1)
            end_line = int(item.get("relevant_lines_end") or item.get("end_line") or start_line)
            if end_line < start_line:
                end_line = start_line
            label = str(item.get("label") or "suggestion").strip()
            body = str(item.get("suggestion_content") or item.get("one_sentence_summary") or "").strip()
            raw_score = item.get("score")
            try:
                conf = max(0.0, min(1.0, float(raw_score) / 10.0)) if raw_score is not None else 0.75
            except (TypeError, ValueError):
                conf = 0.75
            defect_type = infer_catalogue_type(f"{label} {body}", fallback=label)
            predictions.append(
                Prediction(
                    case_id=case_id,
                    span=Span(file=path, start_line=start_line, end_line=end_line),
                    type=defect_type,
                    confidence=round(conf, 2),
                    detector="baseline.pr_agent",
                    stage="pr_agent",
                    message=body[:240],
                )
            )

    # 2. `review` command structure: {"review": {"key_issues_to_review": [...]}}
    review_obj = payload.get("review")
    if isinstance(review_obj, dict):
        issues = review_obj.get("key_issues_to_review")
        if isinstance(issues, list):
            for issue in issues:
                if not isinstance(issue, dict):
                    continue
                path = str(issue.get("relevant_file") or issue.get("path") or "").strip().strip("`")
                if not path:
                    continue
                start_line = int(issue.get("start_line") or 1)
                end_line = int(issue.get("end_line") or start_line)
                if end_line < start_line:
                    end_line = start_line
                header = str(issue.get("issue_header") or "issue").strip()
                body = str(issue.get("issue_content") or issue.get("body") or "").strip()
                defect_type = infer_catalogue_type(f"{header} {body}", fallback=header)
                predictions.append(
                    Prediction(
                        case_id=case_id,
                        span=Span(file=path, start_line=start_line, end_line=end_line),
                        type=defect_type,
                        confidence=0.80,
                        detector="baseline.pr_agent",
                        stage="pr_agent",
                        message=f"{header}: {body}"[:240],
                    )
                )

    return predictions


def cmd_import_static(args: argparse.Namespace) -> int:
    cases_path = args.cases or paths.cases_file(args.repo)
    cases = load_cases(cases_path)
    vaka_map = case_to_vaka_map(args.repo, cases)
    vaka_to_case_id = {vaka: cid for cid, vaka in vaka_map.items()}

    if not args.input.exists():
        raise FileNotFoundError(f"Static analysis input file not found: {args.input}")
    static_rows = runs.read_rows(args.input)
    tool_filter = set(args.tool) if args.tool else None
    predictions = convert_static_rows(static_rows, vaka_to_case_id, tools=tool_filter)

    run_dir = args.out / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    runs.write_rows(run_dir / "predictions.jsonl", (prediction_row(p) for p in predictions))

    # Write zero-latency responses.jsonl so report.py includes timing metadata (0ms per PR for static)
    response_rows = [
        {"case_id": case.case_id, "vaka_kimligi": vaka_map[case.case_id], "duration_ms": args.duration_ms}
        for case in cases
    ]
    runs.write_rows(run_dir / "responses.jsonl", response_rows)

    runs.write_manifest(
        run_dir,
        {
            "run_id": args.run_id,
            "stage": "static",
            "complete": True,
            "repository": args.repo,
            "cases_file": str(cases_path),
            "cases": len(cases),
            "source_file": str(args.input),
            "tools": sorted(tool_filter) if tool_filter else ["ruff", "pyright"],
            "predictions": len(predictions),
        },
    )
    if not args.quiet:
        print(f"static import [{args.run_id}]: {len(cases)} cases, {len(predictions)} findings -> {run_dir}")
    return 0


def cmd_run_ocr(args: argparse.Namespace) -> int:
    cases_path = args.cases or paths.cases_file(args.repo)
    cases = load_cases(cases_path)
    if args.case:
        cases = [c for c in cases if c.case_id in set(args.case)]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        raise SystemExit("no cases selected")

    vaka_map = case_to_vaka_map(args.repo, cases)
    git_repo = args.git_repo or resolve_local_git_repo(args.repo)
    run_dir = args.out / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    responses_file = args.from_responses or (run_dir / "responses.jsonl")
    done: dict[str, dict[str, Any]] = {}
    if (args.resume or args.from_responses) and responses_file.exists():
        done = {
            row["case_id"]: row
            for row in runs.read_rows(responses_file)
            if not row.get("error")
        }

    if not args.from_responses:
        if not args.ocr_bin.exists():
            raise SystemExit(f"Alibaba OCR binary not found at {args.ocr_bin}")
        client = ollama.OllamaClient(model=args.model, base_url=args.base_url)
        problem = client.health()
        if problem:
            raise SystemExit(f"{args.base_url}: {problem}")

    base_url_v1 = args.base_url.rstrip("/")
    if not base_url_v1.endswith("/v1"):
        base_url_v1 = f"{base_url_v1}/v1"

    env = os.environ.copy()
    env.update(
        {
            "OCR_LLM_URL": base_url_v1,
            "OCR_LLM_TOKEN": "ollama",
            "OCR_LLM_MODEL": args.model,
            "OCR_LLM_PROTOCOL": "openai",
            "OCR_LLM_TIMEOUT": str(int(args.timeout)),
            "OCR_LLM_EXTRA_HEADERS": "ngrok-skip-browser-warning=true,Connection=close",
        }
    )

    response_rows: list[dict[str, Any]] = []
    all_predictions: list[Prediction] = []
    errors = 0

    for idx, case in enumerate(cases, 1):
        vaka = vaka_map[case.case_id]
        if case.case_id in done:
            row = done[case.case_id]
            if not args.quiet:
                n_comments = len(row.get("ocr_output", {}).get("comments") or [])
                print(f"  [{idx}/{len(cases)}] {case.case_id} ({vaka}): reused ({n_comments} comments)", flush=True)
        elif args.from_responses:
            row = {"case_id": case.case_id, "vaka_kimligi": vaka, "duration_ms": 0, "ocr_output": {"comments": []}}
        else:
            branch_ref = f"pr/{vaka}"
            with tempfile.NamedTemporaryFile(prefix=f"ocr_{case.case_id}_", suffix=".json", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            t0 = time.monotonic()
            try:
                cmd = [
                    str(args.ocr_bin),
                    "review",
                    "--repo",
                    str(git_repo),
                    "--from",
                    "main",
                    "--to",
                    branch_ref,
                    "--format",
                    "json",
                    "--audience",
                    "agent",
                    "--concurrency",
                    str(args.concurrency),
                    "-o",
                    str(tmp_path),
                ]
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=args.timeout * 2)
                elapsed_ms = round((time.monotonic() - t0) * 1000)
                if tmp_path.exists() and tmp_path.stat().st_size > 0:
                    ocr_json = json.loads(tmp_path.read_text(encoding="utf-8"))
                    err_msg = None if proc.returncode == 0 else (proc.stderr.strip() or f"exit {proc.returncode}")
                else:
                    ocr_json = {"comments": []}
                    err_msg = proc.stderr.strip() or f"ocr exited with {proc.returncode}"
            except Exception as exc:
                elapsed_ms = round((time.monotonic() - t0) * 1000)
                ocr_json = {"comments": []}
                err_msg = str(exc)
            finally:
                tmp_path.unlink(missing_ok=True)

            row = {
                "case_id": case.case_id,
                "vaka_kimligi": vaka,
                "duration_ms": elapsed_ms,
                "ocr_output": ocr_json,
                "error": err_msg,
            }
            if not args.quiet:
                n_comments = len(ocr_json.get("comments") or [])
                status = f"ERR: {err_msg}" if err_msg else f"{n_comments} comments ({elapsed_ms / 1000:.1f}s)"
                print(f"  [{idx}/{len(cases)}] {case.case_id} ({vaka}): {status}", flush=True)

        if row.get("error"):
            errors += 1
        response_rows.append(row)
        all_predictions.extend(parse_ocr_output(case.case_id, row.get("ocr_output") or {}))
        if not args.from_responses:
            runs.write_rows(run_dir / "responses.jsonl", response_rows)

    if args.from_responses and responses_file != (run_dir / "responses.jsonl"):
        runs.write_rows(run_dir / "responses.jsonl", response_rows)

    runs.write_rows(run_dir / "predictions.jsonl", (prediction_row(p) for p in all_predictions))
    runs.write_manifest(
        run_dir,
        {
            "run_id": args.run_id,
            "stage": "ocr",
            "complete": errors == 0,
            "failed_calls": errors,
            "repository": args.repo,
            "cases_file": str(cases_path),
            "cases": len(cases),
            "model": args.model,
            "base_url": args.base_url,
            "predictions": len(all_predictions),
        },
    )
    if not args.quiet:
        print(f"ocr [{args.run_id}]: {len(cases)} cases, {len(all_predictions)} findings, {errors} errors -> {run_dir}")
    return 1 if errors else 0


def cmd_run_pr_agent(args: argparse.Namespace) -> int:
    cases_path = args.cases or paths.cases_file(args.repo)
    cases = load_cases(cases_path)
    if args.case:
        cases = [c for c in cases if c.case_id in set(args.case)]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        raise SystemExit("no cases selected")

    vaka_map = case_to_vaka_map(args.repo, cases)
    git_repo = args.git_repo or resolve_local_git_repo(args.repo)
    run_dir = args.out / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    responses_file = args.from_responses or (run_dir / "responses.jsonl")
    done: dict[str, dict[str, Any]] = {}
    if (args.resume or args.from_responses) and responses_file.exists():
        done = {
            row["case_id"]: row
            for row in runs.read_rows(responses_file)
            if not row.get("error")
        }

    if not args.from_responses:
        if not args.pr_agent_python.exists():
            raise SystemExit(f"PR-Agent python environment not found at {args.pr_agent_python}")
        client = ollama.OllamaClient(model=args.model, base_url=args.base_url)
        problem = client.health()
        if problem:
            raise SystemExit(f"{args.base_url}: {problem}")

    litellm_model = args.model if "/" in args.model else f"ollama/{args.model}"
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(DEFAULT_PR_AGENT_DIR),
            "CONFIG__MODEL": litellm_model,
            "CONFIG__FALLBACK_MODELS": json.dumps([litellm_model]),
            "CONFIG__CUSTOM_MODEL_MAX_TOKENS": str(args.num_ctx),
            "CONFIG__AI_TIMEOUT": str(int(args.timeout)),
            "OLLAMA__API_BASE": args.base_url.rstrip("/"),
            "PR_CODE_SUGGESTIONS__MAX_NUMBER_OF_SUGGESTIONS": str(args.max_findings),
            "PR_REVIEWER__REQUIRE_SCORE_REVIEW": "false",
            "PR_REVIEWER__REQUIRE_TESTS_REVIEW": "false",
            "PR_REVIEWER__REQUIRE_ESTIMATE_EFFORT_TO_REVIEW": "false",
        }
    )

    tools_to_run = ["improve", "review"] if args.tool == "both" else [args.tool]
    response_rows: list[dict[str, Any]] = []
    all_predictions: list[Prediction] = []
    errors = 0

    for idx, case in enumerate(cases, 1):
        vaka = vaka_map[case.case_id]
        if case.case_id in done:
            row = done[case.case_id]
            if not args.quiet:
                n_preds = len(parse_pr_agent_output(case.case_id, row.get("pr_agent_output") or {}))
                print(f"  [{idx}/{len(cases)}] {case.case_id} ({vaka}): reused ({n_preds} findings)", flush=True)
        elif args.from_responses:
            row = {"case_id": case.case_id, "vaka_kimligi": vaka, "duration_ms": 0, "pr_agent_output": {}}
        else:
            branch_ref = f"pr/{vaka}"
            worktree_dir = Path(tempfile.mkdtemp(prefix=f"pr_agent_wt_{case.case_id}_"))
            combined_payload: dict[str, Any] = {}
            err_msg: str | None = None
            t0 = time.monotonic()
            try:
                subprocess.run(
                    ["git", "-C", str(git_repo), "worktree", "add", "--detach", str(worktree_dir), branch_ref],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                diff_file = worktree_dir / ".prdetect_patch.diff"
                git_diff = subprocess.run(
                    ["git", "-C", str(worktree_dir), "diff", "main"],
                    capture_output=True,
                    text=True,
                )
                diff_text = git_diff.stdout if git_diff.returncode == 0 and git_diff.stdout.strip() else case.diff
                diff_file.write_text(diff_text + "\n", encoding="utf-8")
                for subtool in tools_to_run:
                    json_out = worktree_dir / f".prdetect_{subtool}.json"
                    cmd = [
                        str(args.pr_agent_python),
                        "-m",
                        "pr_agent.cli",
                        "--diff-file",
                        str(diff_file),
                        "--json-output",
                        str(json_out),
                        subtool,
                    ]
                    proc = subprocess.run(
                        cmd,
                        cwd=str(worktree_dir),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=args.timeout * 2,
                    )
                    if json_out.exists() and json_out.stat().st_size > 0:
                        combined_payload.update(json.loads(json_out.read_text(encoding="utf-8")))
                    elif proc.returncode != 0:
                        err_msg = proc.stderr.strip()[-400:] or f"pr-agent {subtool} exited {proc.returncode}"
            except Exception as exc:
                err_msg = str(exc)
            finally:
                subprocess.run(
                    ["git", "-C", str(git_repo), "worktree", "remove", "--force", str(worktree_dir)],
                    capture_output=True,
                    text=True,
                )
                shutil.rmtree(worktree_dir, ignore_errors=True)

            elapsed_ms = round((time.monotonic() - t0) * 1000)
            row = {
                "case_id": case.case_id,
                "vaka_kimligi": vaka,
                "duration_ms": elapsed_ms,
                "pr_agent_output": combined_payload,
                "error": err_msg,
            }
            if not args.quiet:
                preds_here = parse_pr_agent_output(case.case_id, combined_payload)
                status = f"ERR: {err_msg}" if err_msg else f"{len(preds_here)} findings ({elapsed_ms / 1000:.1f}s)"
                print(f"  [{idx}/{len(cases)}] {case.case_id} ({vaka}): {status}", flush=True)

        if row.get("error"):
            errors += 1
        response_rows.append(row)
        all_predictions.extend(parse_pr_agent_output(case.case_id, row.get("pr_agent_output") or {}))
        if not args.from_responses:
            runs.write_rows(run_dir / "responses.jsonl", response_rows)

    if args.from_responses and responses_file != (run_dir / "responses.jsonl"):
        runs.write_rows(run_dir / "responses.jsonl", response_rows)

    runs.write_rows(run_dir / "predictions.jsonl", (prediction_row(p) for p in all_predictions))
    runs.write_manifest(
        run_dir,
        {
            "run_id": args.run_id,
            "stage": "pr_agent",
            "tool": args.tool,
            "complete": errors == 0,
            "failed_calls": errors,
            "repository": args.repo,
            "cases_file": str(cases_path),
            "cases": len(cases),
            "model": args.model,
            "base_url": args.base_url,
            "predictions": len(all_predictions),
        },
    )
    if not args.quiet:
        print(
            f"pr-agent [{args.run_id}]: {len(cases)} cases, {len(all_predictions)} findings, {errors} errors -> {run_dir}"
        )
    return 1 if errors else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import or run external PR review baselines.")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # 1. import-static
    p_static = subparsers.add_parser("import-static", help="Convert static.jsonl into a prdetect run directory.")
    p_static.add_argument("--repo", required=True, help="Dataset slug (e.g. genis_olcum_reposu, zincir_dev)")
    p_static.add_argument("--cases", type=Path, help="Optional explicit cases.jsonl path")
    p_static.add_argument("--input", type=Path, required=True, help="Path to static.jsonl")
    p_static.add_argument("--run-id", required=True, help="Target run ID under runs/")
    p_static.add_argument("--tool", action="append", default=[], help="Filter to specific tool(s), e.g. --tool ruff")
    p_static.add_argument("--duration-ms", type=int, default=10, help="Per-PR duration in ms (default: 10ms)")
    p_static.add_argument("--out", type=Path, default=paths.RUNS)
    p_static.add_argument("--quiet", action="store_true")
    p_static.set_defaults(func=cmd_import_static)

    # 2. run-ocr
    p_ocr = subparsers.add_parser("run-ocr", help="Run Alibaba Open Code Review (ocr) on a benchmark repo.")
    p_ocr.add_argument("--repo", required=True, help="Dataset slug (genis_olcum_reposu, zincir_dev, zincir_holdout)")
    p_ocr.add_argument("--cases", type=Path)
    p_ocr.add_argument("--git-repo", type=Path, help="Override path to local git repo")
    p_ocr.add_argument("--ocr-bin", type=Path, default=DEFAULT_OCR_BIN)
    p_ocr.add_argument("--model", default=settings.get(settings.LLM_MODEL))
    p_ocr.add_argument("--base-url", default=settings.get(settings.SERVER_URL) or ollama.DEFAULT_BASE_URL)
    p_ocr.add_argument("--timeout", type=float, default=300.0)
    p_ocr.add_argument("--concurrency", type=int, default=2)
    p_ocr.add_argument("--resume", action="store_true")
    p_ocr.add_argument("--from-responses", type=Path, help="Re-parse an existing responses.jsonl offline")
    p_ocr.add_argument("--limit", type=int)
    p_ocr.add_argument("--case", action="append", default=[])
    p_ocr.add_argument("--run-id", required=True)
    p_ocr.add_argument("--out", type=Path, default=paths.RUNS)
    p_ocr.add_argument("--quiet", action="store_true")
    p_ocr.set_defaults(func=cmd_run_ocr)

    # 3. run-pr-agent
    p_pra = subparsers.add_parser("run-pr-agent", help="Run Qodo/CodiumAI PR-Agent on a benchmark repo.")
    p_pra.add_argument("--repo", required=True, help="Dataset slug (genis_olcum_reposu, zincir_dev, zincir_holdout)")
    p_pra.add_argument("--cases", type=Path)
    p_pra.add_argument("--git-repo", type=Path, help="Override path to local git repo")
    p_pra.add_argument("--pr-agent-python", type=Path, default=DEFAULT_PR_AGENT_PYTHON)
    p_pra.add_argument("--tool", choices=("improve", "review", "both"), default="improve")
    p_pra.add_argument("--model", default=settings.get(settings.LLM_MODEL))
    p_pra.add_argument("--base-url", default=settings.get(settings.SERVER_URL) or ollama.DEFAULT_BASE_URL)
    p_pra.add_argument("--num-ctx", type=int, default=16384)
    p_pra.add_argument("--timeout", type=float, default=300.0)
    p_pra.add_argument("--max-findings", type=int, default=6)
    p_pra.add_argument("--resume", action="store_true")
    p_pra.add_argument("--from-responses", type=Path, help="Re-parse an existing responses.jsonl offline")
    p_pra.add_argument("--limit", type=int)
    p_pra.add_argument("--case", action="append", default=[])
    p_pra.add_argument("--run-id", required=True)
    p_pra.add_argument("--out", type=Path, default=paths.RUNS)
    p_pra.add_argument("--quiet", action="store_true")
    p_pra.set_defaults(func=cmd_run_pr_agent)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
