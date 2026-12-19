"""Run the complete 6-stage prdetect pipeline and generate all ablation reports.

Usage:
    ./venv/bin/python -m prdetect.cli.pipeline --repo zincir_dev --run-id zincir-dev-lf --resume
    ./venv/bin/python -m prdetect.cli.pipeline --repo zincir_holdout --run-id zincir-holdout-lf --resume

Stages executed in order:
  1. `<run-id>-detect`   (`prdetect.cli.detect`)
  2. `<run-id>-cont`     (`prdetect.cli.continue_review`)
  3. `<run-id>-named`    (`prdetect.cli.verify`)
  4. `<run-id>-located`  (`prdetect.cli.verify --judge-location`)
  5. `<run-id>-rules`    (`prdetect.cli.rules`)
  6. `<run-id>`          (`prdetect.cli.publish --agree`)
  7. JSON + TXT reports for all 6 stages under `reports/<repo>/`
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from prdetect import paths, settings
from prdetect.cli import (
    continue_review,
    detect,
    publish,
    report,
    report_txt,
    rules,
    runs,
    verify,
)
from prdetect.detect import ollama


def _is_complete(run_dir: Path) -> bool:
    cfg = run_dir / "config.json"
    if not cfg.exists():
        return False
    manifest = runs.read_manifest(run_dir)
    return bool(manifest.get("complete", True))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the full 6-stage prdetect pipeline and build all ablation reports."
    )
    parser.add_argument("--repo", required=True, help="repository slug (e.g. genis_olcum_reposu, zincir_dev, zincir_holdout)")
    parser.add_argument("--cases", type=Path, help="optional explicit cases.jsonl path")
    parser.add_argument("--run-id", required=True, help="base run ID (e.g. zincir-dev-lf)")
    parser.add_argument("--model", default=settings.get(settings.LLM_MODEL), help="Ollama model tag; defaults to LLM_MODEL in .env")
    parser.add_argument("--base-url", default=settings.get(settings.SERVER_URL) or ollama.DEFAULT_BASE_URL, help="Ollama server URL")
    parser.add_argument("--resume", action="store_true", help="resume unfinished stages and skip completed ones")
    parser.add_argument("--limit", type=int, help="first N pull requests only")
    parser.add_argument("--out", type=Path, default=paths.RUNS)
    parser.add_argument("--reports-out", type=Path, default=paths.REPORTS)
    parser.add_argument("--langfuse", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    base_id = args.run_id
    detect_id = f"{base_id}-detect"
    cont_id = f"{base_id}-cont"
    named_id = f"{base_id}-named"
    located_id = f"{base_id}-located"
    rules_id = f"{base_id}-rules"

    common_llm = ["--model", str(args.model), "--base-url", str(args.base_url), "--out", str(args.out)]
    if not args.langfuse:
        common_llm.append("--no-langfuse")
    if args.quiet:
        common_llm.append("--quiet")

    # 1. Detect
    if not args.quiet:
        print(f"=== [1/6] detect ({detect_id}) ===", file=sys.stderr, flush=True)
    detect_argv = ["--repo", args.repo, "--run-id", detect_id, *common_llm]
    if args.cases:
        detect_argv.extend(["--cases", str(args.cases)])
    if args.limit:
        detect_argv.extend(["--limit", str(args.limit)])
    if args.resume:
        detect_argv.append("--resume")
    rc = detect.main(detect_argv)
    if rc != 0:
        return rc

    # 2. Continue review
    if not args.quiet:
        print(f"=== [2/6] continue_review ({cont_id}) ===", file=sys.stderr, flush=True)
    if args.resume and _is_complete(args.out / cont_id) and (args.out / cont_id / "predictions.anchored.jsonl").exists():
        if not args.quiet:
            print(f"  reusing completed {cont_id}", file=sys.stderr, flush=True)
    else:
        cont_argv = ["--run", detect_id, "--run-id", cont_id, *common_llm]
        rc = continue_review.main(cont_argv)
        if rc != 0:
            return rc

    # 3. Verify (named)
    if not args.quiet:
        print(f"=== [3/6] verify named ({named_id}) ===", file=sys.stderr, flush=True)
    named_argv = ["--run", cont_id, "--run-id", named_id, *common_llm]
    if args.resume:
        named_argv.append("--resume")
    rc = verify.main(named_argv)
    if rc != 0:
        return rc

    # 4. Verify (located)
    if not args.quiet:
        print(f"=== [4/6] verify located ({located_id}) ===", file=sys.stderr, flush=True)
    located_argv = ["--run", cont_id, "--run-id", located_id, "--judge-location", *common_llm]
    if args.resume:
        located_argv.append("--resume")
    rc = verify.main(located_argv)
    if rc != 0:
        return rc

    # 5. AST Rules
    if not args.quiet:
        print(f"=== [5/6] rules ({rules_id}) ===", file=sys.stderr, flush=True)
    rules_argv = ["--repo", args.repo, "--run-id", rules_id, "--out", str(args.out)]
    if args.cases:
        rules_argv.extend(["--cases", str(args.cases)])
    if args.quiet:
        rules_argv.append("--quiet")
    rc = rules.main(rules_argv)
    if rc != 0:
        return rc

    # 6. Publish (Two-Question Agreement + AST Rules)
    if not args.quiet:
        print(f"=== [6/6] publish ({base_id}) ===", file=sys.stderr, flush=True)
    pub_argv = [
        "--run",
        named_id,
        "--agree",
        located_id,
        "--rules",
        rules_id,
        "--run-id",
        base_id,
        "--out",
        str(args.out),
    ]
    if args.quiet:
        pub_argv.append("--quiet")
    rc = publish.main(pub_argv)
    if rc != 0:
        return rc

    # 7. Reports (JSON + TXT) for all 6 stages
    if not args.quiet:
        print(f"=== Generating JSON & TXT reports ({args.repo}) ===", file=sys.stderr, flush=True)
    for stage_run_id in (detect_id, cont_id, named_id, located_id, rules_id, base_id):
        run_path = args.out / stage_run_id
        json_report = args.reports_out / args.repo / f"{stage_run_id}.json"
        report.main(["--run", str(run_path), "--out", str(json_report)])
        if json_report.exists():
            report_txt.main([str(json_report)])

    return 0


if __name__ == "__main__":
    sys.exit(main())
