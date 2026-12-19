#!/bin/bash
set -e

REPO="genis_olcum_reposu"

echo "=== [1/2] Running Alibaba OCR on halka_bench ($REPO) ==="
./venv/bin/python -m prdetect.cli.baselines run-ocr --repo "$REPO" --run-id ocr-halka --resume
./venv/bin/python -m prdetect.cli.report --run ocr-halka
./venv/bin/python -m prdetect.cli.report_txt "reports/$REPO/ocr-halka.json"

echo "=== [2/2] Running Qodo PR-Agent on halka_bench ($REPO) ==="
./venv/bin/python -m prdetect.cli.baselines run-pr-agent --repo "$REPO" --run-id pr-agent-halka --tool improve --resume
./venv/bin/python -m prdetect.cli.report --run pr-agent-halka
./venv/bin/python -m prdetect.cli.report_txt "reports/$REPO/pr-agent-halka.json"

echo "=== All halka_bench baselines completed successfully! ==="
