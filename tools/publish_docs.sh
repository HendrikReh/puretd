#!/usr/bin/env bash
# Builds, verifies, and publishes PureTD's Zensical handbook to GitHub Pages.
#
#   tools/publish_docs.sh                  verify locally and publish origin/main to GitHub Pages
#   tools/publish_docs.sh --ref <ref>      verify and publish another git ref (default: main)
#   tools/publish_docs.sh --dry-run        verify the strict build from a clean git archive only
#
# Needs Python 3.11+ (with Zensical from requirements-docs.txt, or PURETD_DOCS_PYTHON)
# and, for publishing, the authenticated GitHub CLI (gh).
set -euo pipefail

usage() { sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; }

repo="HendrikReh/puretd"
pages_url="https://hendrikreh.github.io/puretd/"
ref="main"
dry_run=0

while [ $# -gt 0 ]; do
  case "$1" in
    --ref) ref="${2:?--ref needs a git ref}"; shift ;;
    --dry-run) dry_run=1 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

checkout="$(git rev-parse --show-toplevel)"
main="$(dirname "$(git -C "$checkout" rev-parse --path-format=absolute --git-common-dir)")"

if [ -n "${PURETD_DOCS_PYTHON:-}" ]; then
  docs_python="$PURETD_DOCS_PYTHON"
  zensical_bin="$(dirname "$docs_python")/zensical"
else
  docs_venv="$main/.venv-docs"
  docs_python="$docs_venv/bin/python"
  zensical_bin="$docs_venv/bin/zensical"
  if [ ! -x "$zensical_bin" ]; then
    python3 -m venv "$docs_venv"
    "$docs_python" -m pip install -q -r "$checkout/requirements-docs.txt"
  fi
fi

tmp="$(mktemp -d)"
actions_were_disabled=0
cleanup() {
  if [ "$actions_were_disabled" = 1 ]; then
    gh api -X PUT "repos/$repo/actions/permissions" -F enabled=false >/dev/null 2>&1 \
      || echo "Warning: could not re-disable GitHub Actions on $repo" >&2
  fi
  rm -rf "$tmp"
}
trap cleanup EXIT

build_archive() {
  local target_ref="$1"
  local dest="$2"
  mkdir -p "$dest"
  git -C "$checkout" archive "$target_ref" | tar -x -C "$dest"
  (
    cd "$dest"
    "$zensical_bin" build --clean --strict
    test -s site/index.html
  )
}

local_ref="$ref"
if git -C "$checkout" rev-parse --verify --quiet "refs/remotes/origin/$ref" >/dev/null; then
  local_ref="origin/$ref"
fi
commit="$(git -C "$checkout" rev-parse --verify "$local_ref^{commit}")"
printf '==> Building handbook from %s (%s)\n' "$local_ref" "$(git -C "$checkout" rev-parse --short "$commit")"
build_archive "$commit" "$tmp/src"

if [ "$dry_run" = 1 ]; then
  echo "Dry run passed ($local_ref)."
  exit 0
fi

was_enabled="$(gh api "repos/$repo/actions/permissions" --jq '.enabled')"
if [ "$was_enabled" = "false" ]; then
  printf '==> Temporarily enabling GitHub Actions on %s\n' "$repo"
  gh api -X PUT "repos/$repo/actions/permissions" -F enabled=true >/dev/null
  actions_were_disabled=1
fi

before_id="$(gh run list --repo "$repo" --workflow docs.yml --limit 1 --json databaseId --jq '.[0].databaseId // 0')"
printf '==> Dispatching docs.yml on %s\n' "$ref"
gh workflow run docs.yml --repo "$repo" --ref "$ref"

run_id=""
for _ in $(seq 1 30); do
  cand="$(gh run list --repo "$repo" --workflow docs.yml --limit 1 --json databaseId --jq '.[0].databaseId // 0')"
  if [ -n "$cand" ] && [ "$cand" != "$before_id" ]; then
    run_id="$cand"
    break
  fi
  sleep 2
done
[ -n "$run_id" ] || { echo "Timed out waiting for docs.yml workflow run to appear." >&2; exit 1; }

printf '==> Watching Documentation run %s\n' "$run_id"
gh run watch "$run_id" --repo "$repo" --exit-status

if [ "$actions_were_disabled" = 1 ]; then
  gh api -X PUT "repos/$repo/actions/permissions" -F enabled=false >/dev/null
  actions_were_disabled=0
fi

printf '==> Verifying %s\n' "$pages_url"
curl -fsSLI "$pages_url" | grep -iE '^(HTTP/|last-modified:)'
echo "Published PureTD handbook to $pages_url"
