#!/usr/bin/env bash
# Commit the local study only. No remote operation or tag replacement.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(git branch --show-current) == phase-4.4-large-scale ]]
[[ "$1" =~ ^phase-44[1-8]-[a-z0-9-]+$ ]]
git diff --cached --quiet
git add -- scripts/phase44_commit.sh src/phase44 reports/phase44 VERSION_HISTORY.md RESEARCH_PROGRESS.md configs/phase44
git diff --cached --check
git -c user.name=Codex -c user.email=codex@localhost commit -m "$2"
if [[ "${3:-}" == tag ]]; then
    git -c user.name=Codex -c user.email=codex@localhost tag -a "$1" -m "$2"
fi
git log -1 --format=%H
