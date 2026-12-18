#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(git branch --show-current) == phase-high-concurrency ]]
git diff --cached --quiet
git add -- scripts/hc_commit.sh scripts/hc_archive.sh src/concurrency reports/concurrency VERSION_HISTORY.md RESEARCH_PROGRESS.md configs/concurrency.json
git diff --cached --check
git -c user.name=Codex -c user.email=codex@localhost commit -m "$1"
git log -1 --format=%H
