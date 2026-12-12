#!/usr/bin/env bash
# Copy the live game over hexgame/ so drift shows in git. Read-only on the server.
set -euo pipefail
. "$(dirname "$0")/_common.sh"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
rscp -r "$TARGET:$REMOTE_DIR" "$TMP/"

n=0
while read -r f; do
  if is_web_file "$f"; then
    mkdir -p "$HERE/$(dirname "$f")"
    cp "$TMP/hexgame/$f" "$HERE/$f"
    n=$((n + 1))
  else
    echo "skipped: $f"
  fi
done < <(cd "$TMP/hexgame" && find . -type f | sed 's|^\./||' | sort)

echo "Copied $n files from the live site."
cd "$HERE" && git status --short -- .
