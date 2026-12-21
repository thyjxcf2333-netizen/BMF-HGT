#!/usr/bin/env bash
# Publish the completed phase and optional existing phase tags.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
fail() { printf '%s\n' "$*" >&2; exit 1; }
branch=$(git symbolic-ref -q --short HEAD) || fail "当前处于分离 HEAD，请先切换到阶段分支。"
sha=$(git rev-parse --verify HEAD)
[[ "$branch" != master ]] || fail "master 是历史基线，请从最近阶段建立分支。"
[[ -z "$(git status --porcelain)" ]] || fail "存在未提交的文件，请先检查工作区。"
url=$(git remote get-url --push --all origin) || fail "尚未配置 origin。"
[[ "$url" == "$(git remote get-url --all origin)" ]] || fail "origin 的推送与读取地址不一致。"
[[ "$url" =~ ^(https://github\.com/|git@github\.com:)([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)$ ]] ||
    fail "只允许单个 GitHub 仓库地址。"
repo=${BASH_REMATCH[2]%.git}
export PATH="$HOME/.local/bin:$PATH" GH_NO_UPDATE_NOTIFIER=1
info=$(gh api --hostname github.com "repos/$repo" --jq '[.full_name,.visibility] | @tsv')
[[ "${info,,}" == "${repo,,}"$'\t'private ]] || fail "无法确认目标为指定的私有仓库，已停止。"
refs=("refs/heads/$branch")
specs=("refs/heads/$branch:refs/heads/$branch")
if [[ "$branch" != main ]]; then
    refs+=(refs/heads/main)
    specs+=("$sha:refs/heads/main")
fi
for tag in "$@"; do
    git check-ref-format "refs/tags/$tag" || fail "标签名不合法。"
    git merge-base --is-ancestor "refs/tags/$tag^{commit}" "$sha" || fail "标签不属于本阶段历史。"
    refs+=("refs/tags/$tag")
    specs+=("refs/tags/$tag:refs/tags/$tag")
done
git -c push.followTags=false push --atomic origin "${specs[@]}"
result=$(git ls-remote --refs origin "${refs[@]}")
for ref in "${refs[@]}"; do
    expected=$sha
    if [[ "$ref" == refs/tags/* ]]; then expected=$(git rev-parse "$ref"); fi
    grep -Fxq "$expected"$'\t'"$ref" <<<"$result" || fail "远端校验失败 $ref"
done
printf '已核对 %s\nhttps://github.com/%s/commit/%s\nhttps://github.com/%s/archive/refs/heads/main.zip\n' "$branch" "$repo" "$sha" "$repo"
