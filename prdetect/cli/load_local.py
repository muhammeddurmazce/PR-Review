"""Build a cases file and answer key from a local benchmark repository and corpus.jsonl.

    python -m prdetect.cli.load_local --preset zincir_dev
    python -m prdetect.cli.load_local --preset zincir_holdout
    python -m prdetect.cli.load_local --preset all

or with explicit paths:

    python -m prdetect.cli.load_local \\
        --corpus repolar/zincir_bench/dev/corpus.jsonl \\
        --git-repo repolar/zincir_bench/repo \\
        --repo zincir_dev

writes `data/cases/<repo>.jsonl` and `data/answer_keys/<repo>.json`, using the
exact same schema as `prdetect.cli.fetch`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from prdetect import paths
from prdetect.bitbucket.fetch import build_case
from prdetect.cases import is_code, read_jsonl

PRESETS: dict[str, tuple[Path, Path]] = {
    "zincir_dev": (
        paths.ROOT / "repolar" / "zincir_bench" / "dev" / "corpus.jsonl",
        paths.ROOT / "repolar" / "zincir_bench" / "repo",
    ),
    "zincir_holdout": (
        paths.ROOT / "repolar" / "zincir_bench" / "holdout" / "corpus.jsonl",
        paths.ROOT / "repolar" / "zincir_bench" / "repo",
    ),
}


def git_tree(git_repo: Path, commit: str) -> dict[str, str]:
    """Read every tracked file at `commit` from a local git repository."""
    names = subprocess.check_output(
        ["git", "-C", str(git_repo), "ls-tree", "-r", "--name-only", commit],
        text=True,
        encoding="utf-8",
    ).splitlines()
    tree: dict[str, str] = {}
    for name in names:
        clean = name.strip()
        if not clean:
            continue
        tree[clean] = subprocess.check_output(
            ["git", "-C", str(git_repo), "show", f"{commit}:{clean}"],
            text=True,
            encoding="utf-8",
        )
    return tree


def _convert_finding(kusur: dict) -> dict:
    konum = kusur["konum"]
    filename = konum["dosya"]
    in_scope = bool(kusur.get("birincil_kapsam", True)) and is_code(filename)
    equivalents = [
        {
            "file": eq["dosya"],
            "start_line": int(eq["baslangic_satiri"]),
            "end_line": int(eq["bitis_satiri"]),
        }
        for eq in kusur.get("esdeger_konumlar", [])
    ]
    return {
        "type": kusur["tur"],
        "file": filename,
        "start_line": int(konum["baslangic_satiri"]),
        "end_line": int(konum["bitis_satiri"]),
        "equivalent_locations": equivalents,
        "in_scope": is_code(filename),
        "required": in_scope,
        "cross_file": any(eq["file"] != filename for eq in equivalents),
        "pure_deletion": bool(kusur.get("silme_mi", False)),
        "title": kusur.get("gerekce", ""),
        "rationale": kusur.get("dayanak_notu", ""),
    }


def build_from_local(
    corpus_path: Path,
    git_repo: Path,
    repo_slug: str,
    cases_out: Path | None = None,
    answer_key_out: Path | None = None,
) -> tuple[Path, Path, list[dict]]:
    """Convert `corpus_path` + `git_repo` into `data/cases/<repo_slug>.jsonl` and `data/answer_keys/<repo_slug>.json`."""
    if not corpus_path.exists():
        raise SystemExit(f"corpus file does not exist: {corpus_path}")
    if not (git_repo / ".git").exists():
        raise SystemExit(f"git repository does not exist: {git_repo}")

    corpus_rows = read_jsonl(corpus_path)
    pull_requests_key: dict[str, dict] = {}
    cases_rows: list[dict] = []

    for index, row in enumerate(corpus_rows, start=1):
        head_commit = row["head_commit"]
        base_commit = row["base_commit"]
        vaka_kimligi = row["vaka_kimligi"]
        branch = row.get("dal", f"pr/{vaka_kimligi}")
        diff = row["diff"].rstrip("\n")
        tree = git_tree(git_repo, head_commit)

        findings = [_convert_finding(k) for k in row.get("kusurlar", [])]
        key_entry = {
            "head_commit": head_commit,
            "vaka_kimligi": vaka_kimligi,
            "is_defective": bool(findings),
            "findings": findings,
        }
        pull_requests_key[str(index)] = key_entry

        pull = {
            "id": index,
            "title": row.get("baslik") or "",
            "description": row.get("ozet") or "",
            "source": {"commit": {"hash": head_commit}, "branch": {"name": branch}},
            "destination": {"commit": {"hash": base_commit}, "branch": {"name": "main"}},
            "links": {"html": {"href": ""}},
        }
        case_row = build_case(pull, diff, tree, key_entry)
        case_row["pull_request"]["vaka_kimligi"] = vaka_kimligi
        if "yaka" in row:
            case_row["pull_request"]["split"] = row["yaka"]
        cases_rows.append(case_row)

    out_cases = cases_out or paths.cases_file(repo_slug)
    out_cases.parent.mkdir(parents=True, exist_ok=True)
    with out_cases.open("w", encoding="utf-8", newline="\n") as handle:
        for case_row in cases_rows:
            handle.write(json.dumps(case_row, ensure_ascii=False, separators=(",", ":")) + "\n")

    out_key = answer_key_out or paths.answer_key_file(repo_slug)
    out_key.parent.mkdir(parents=True, exist_ok=True)
    answer_key_doc = {
        "workspace": "local",
        "repository": repo_slug,
        "note": "Answer key generated from local benchmark corpus.",
        "pull_requests": pull_requests_key,
    }
    out_key.write_text(json.dumps(answer_key_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_cases, out_key, cases_rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build cases and answer key from a local benchmark repository.")
    parser.add_argument("--preset", choices=(*PRESETS.keys(), "all"),
                        help="load a preconfigured local benchmark (zincir_dev, zincir_holdout, or all)")
    parser.add_argument("--corpus", type=Path, help="path to corpus.jsonl")
    parser.add_argument("--git-repo", type=Path, help="path to local git repository")
    parser.add_argument("--repo", help="output repository slug, e.g. zincir_dev")
    parser.add_argument("--out", type=Path, help="defaults to data/cases/<repo>.jsonl")
    parser.add_argument("--answer-key-out", type=Path, help="defaults to data/answer_keys/<repo>.json")
    args = parser.parse_args(argv)

    jobs: list[tuple[str, Path, Path, Path | None, Path | None]] = []
    if args.preset == "all":
        for slug, (corpus_path, git_repo) in PRESETS.items():
            jobs.append((slug, corpus_path, git_repo, None, None))
    elif args.preset:
        corpus_path, git_repo = PRESETS[args.preset]
        slug = args.repo or args.preset
        jobs.append((slug, corpus_path, git_repo, args.out, args.answer_key_out))
    else:
        if not (args.corpus and args.git_repo and args.repo):
            parser.error("provide either --preset or all of --corpus, --git-repo and --repo")
        jobs.append((args.repo, args.corpus, args.git_repo, args.out, args.answer_key_out))

    for slug, corpus_path, git_repo, out_cases, out_key in jobs:
        cases_file, key_file, rows = build_from_local(corpus_path, git_repo, slug, out_cases, out_key)
        defective = sum(r["is_defective"] for r in rows)
        labels = sum(len(r["findings"]) for r in rows)
        print(f"{slug}: {len(rows)} pull requests ({defective} defective, {labels} labels) -> {cases_file} & {key_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
