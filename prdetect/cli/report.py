"""Write one repository's analysis as a JSON report.

    python -m prdetect.cli.report --run <publish-run>

writes `reports/<repo>/<run>.json`: every pull request the run reviewed, every
finding it published -- file, line, kind, title, confidence -- and, when the
repository has an answer key, the label each finding was assigned to and the
labels no finding reached. `report_txt` prints it as text. Nothing is sent to
Bitbucket or GitHub.

A finding is assigned to a label the way the scorer assigns it: one-to-one, the
closest admissible pair first, in the right file within `--tolerance` lines.
Whether the kind and its family also agree is recorded on the assignment, and
the scores of all three rungs -- location, family, type -- go in the summary.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from prdetect import paths
from prdetect.cases import Label, load_cases, load_predictions
from prdetect.cli import runs
from prdetect.scoring import metrics
from prdetect.scoring.matching import MatchConfig, match_all
from prdetect.severity import severity

RUNGS = (
    ("file", None, "none"),
    ("location", 10, "none"),
    ("family", 10, "family"),
    ("type", 10, "exact"),
)


def _label(label: Label) -> dict:
    return {"finding_id": label.finding_id, "type": label.type, "family": label.family,
            "file": label.span.file, "lines": [label.span.start_line, label.span.end_line],
            "title": label.title, "scored": label.scored}


def _resolve_stage_dir(name: str | None, base_out: Path) -> Path | None:
    if not name:
        return None
    for root in (base_out, paths.RUNS):
        candidate = root / name
        if (candidate / "config.json").exists():
            return candidate
    return None


def _collect_timings(run_dir: Path, case_ids: Sequence[str]) -> tuple[dict[str, int], dict[str, float]]:
    """Collect per-PR `duration_ms` and per-stage total seconds across the run's pipeline lineage."""
    base_out = run_dir.parent
    visited: set[Path] = set()
    stage_dirs: list[tuple[str, Path]] = []

    def walk(current: Path | None) -> None:
        if current is None or current in visited or not (current / "config.json").exists():
            return
        visited.add(current)
        cfg = runs.read_manifest(current)
        stage = cfg.get("stage", "")
        if stage == "publish":
            walk(_resolve_stage_dir(cfg.get("model_run"), base_out))
            agreement = cfg.get("agreement") or {}
            walk(_resolve_stage_dir(agreement.get("agree_run"), base_out))
            walk(_resolve_stage_dir(cfg.get("rules_run"), base_out))
        elif stage == "verify":
            walk(_resolve_stage_dir(cfg.get("verified_run"), base_out))
            question = cfg.get("question") or "named"
            stage_dirs.append((f"verify_{question}", current))
        elif stage == "continue":
            walk(_resolve_stage_dir(cfg.get("continued_run"), base_out))
            stage_dirs.append(("continue", current))
        elif stage == "detect":
            stage_dirs.append(("detect", current))
        elif stage in {"ocr", "pr_agent", "static"}:
            stage_dirs.append((stage, current))

    walk(run_dir)
    per_case: dict[str, int] = {cid: 0 for cid in case_ids}
    stages_ms: dict[str, int] = {}
    for stage_name, sdir in stage_dirs:
        rows = runs.read_rows(sdir / "responses.jsonl") + runs.read_rows(sdir / "verdicts.jsonl")
        stage_total = 0
        for row in rows:
            cid = row.get("case_id")
            dur = int(row.get("duration_ms") or 0)
            if dur > 0:
                stage_total += dur
                if cid in per_case:
                    per_case[cid] += dur
        if stage_total > 0:
            stages_ms[stage_name] = stages_ms.get(stage_name, 0) + stage_total
    stages_s = {k: round(v / 1000.0, 2) for k, v in stages_ms.items()}
    return per_case, stages_s


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, round((len(sorted_vals) - 1) * q)))
    return sorted_vals[idx]


def build(run_dir: Path, tolerance: int = 10) -> dict:
    manifest = runs.read_manifest(run_dir)
    cases_path = runs.cases_file(manifest)
    cases = load_cases(cases_path)
    predictions = load_predictions(run_dir / "predictions.jsonl")
    labelled = any(case.labelled for case in cases)
    results = {
        name: match_all(
            cases,
            predictions,
            MatchConfig(tolerance=None if default_tol is None else tolerance, type_mode=mode),
        )
        for name, default_tol, mode in RUNGS
    }
    per_case_ms, stages_s = _collect_timings(run_dir, [c.case_id for c in cases])

    by_case = defaultdict(list)
    for prediction in predictions:
        by_case[prediction.case_id].append(prediction)

    entries = []
    for case in cases:
        located = results["location"][case.case_id]
        assigned = {id(match.prediction): match.label for match in located.matches}
        findings = []
        for prediction in sorted(by_case[case.case_id], key=lambda p: (p.span.file, p.span.start_line, p.type)):
            finding = {"file": prediction.span.file, "line": prediction.span.start_line,
                       "end_line": prediction.span.end_line, "type": prediction.type,
                       "severity": severity(prediction.type), "family": prediction.family,
                       "title": prediction.message,
                       "confidence": prediction.confidence, "detector": prediction.detector,
                       "stage": prediction.stage}
            if not case.labelled:
                finding["verdict"] = "unscored"
            else:
                label = assigned.get(id(prediction))
                if label is None:
                    finding["verdict"] = "false_alarm"
                    finding["assigned_to"] = None
                else:
                    finding["verdict"] = "true_positive" if label.scored else "neutral"
                    finding["assigned_to"] = {**_label(label),
                                              "same_type": label.type == prediction.type,
                                              "same_family": label.family == prediction.family}
            findings.append(finding)
        pull = case.pull_request
        entries.append({
            "pr_id": pull.get("id"), "case_id": case.case_id, "title": case.pr_title,
            "url": pull.get("url"), "source_branch": pull.get("source_branch"),
            "head_commit": case.head_commit, "changed_files": list(case.changed_files),
            "labelled": case.labelled, "duration_ms": per_case_ms.get(case.case_id, 0),
            "findings": findings,
            "missed": [_label(label) for label in located.unmatched_labels if label.scored],
        })

    summary: dict = {"pull_requests": len(cases), "findings": len(predictions),
                     "pull_requests_with_findings": sum(bool(entry["findings"]) for entry in entries)}
    if labelled:
        summary["scores"] = {
            "pr_binary": metrics.score_pr(cases, predictions).as_dict(),
            **{name: metrics.score(cases, results[name]).as_dict() for name, _, _ in RUNGS},
        }
    if any(per_case_ms.values()):
        secs = sorted(ms / 1000.0 for ms in per_case_ms.values())
        summary["timing"] = {
            "total_s": round(sum(secs), 2),
            "mean_s": round(statistics.mean(secs), 2),
            "median_s": round(statistics.median(secs), 2),
            "p95_s": round(_percentile(secs, 0.95), 2),
            "max_s": round(max(secs), 2),
            "stages_s": stages_s,
        }
    return {
        "repository": manifest.get("repository"), "run": run_dir.name, "created_utc": runs.now(),
        "cases_file": str(cases_path), "prompt": manifest.get("prompt"), "model": manifest.get("model"),
        "tolerance": tolerance, "labelled": labelled, "summary": summary, "pull_requests": entries,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write one repository's analysis as a JSON report.")
    parser.add_argument("--run", required=True, help="a run id under runs/ (normally the publish run), or its path")
    parser.add_argument("--tolerance", type=int, default=10, help="lines a finding may sit from its label")
    parser.add_argument("--out", type=Path, help="defaults to reports/<repo>/<run>.json")
    args = parser.parse_args(argv)

    run_dir = runs.run_dir(args.run)
    if not (run_dir / "predictions.jsonl").exists():
        raise SystemExit(f"{run_dir} has no predictions.jsonl")
    report = build(run_dir, args.tolerance)
    out = args.out or paths.REPORTS / report["repository"] / f"{run_dir.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = report["summary"]
    print(f"{report['repository']}: {summary['pull_requests']} pull requests, {summary['findings']} findings -> {out}")
    for name, card in summary.get("scores", {}).items():
        print(f"  {name:<10} TP={card['tp']:<3} FP={card['fp']:<3} FN={card['fn']:<3}  "
              f"P={card['precision']:.3f} R={card['recall']:.3f} F1={card['f1']:.3f}")
    if "timing" in summary:
        t = summary["timing"]
        print(f"  timing     total={t['total_s']:.1f}s  mean={t['mean_s']:.2f}s  "
              f"median={t['median_s']:.2f}s  p95={t['p95_s']:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
