#!/usr/bin/env bash
# Upload changed map pages (data/4_visualise_web) to /geodata/ on the live site, backing up the live copies first.
# Usage: scripts/deploy_pages.sh [--dry-run]     Never deletes server files. The hex game has its own deploy.sh.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$REPO/hexgame/_common.sh"
case "$REMOTE_DIR" in */geodata/hexgame) ;; *) echo "Unexpected remote folder" >&2; exit 1 ;; esac
PAGES="${REMOTE_DIR%/hexgame}"
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1

cd "${GEODATA_DIR:-$REPO/data}/4_visualise_web"
mapfile -t FILES < <(find . -type f ! -name '*.csv' | sed 's|^\./||' | sort)
declare -A LIVE
while read -r sum f; do LIVE["${f#./}"]="$sum"; done < <(
  printf '%s\0' "${FILES[@]}" | rssh "cd $PAGES && xargs -0 sha256sum 2>/dev/null" || true)
[ ${#LIVE[@]} -gt 0 ] || { echo "Couldn't read the live files" >&2; exit 1; }
UP=(); OLD=()
while read -r sum f; do
  f="${f#\*}"
  [ "${LIVE[$f]:-}" = "$sum" ] && continue
  UP+=("$f"); [ -z "${LIVE[$f]:-}" ] || OLD+=("$f")
done < <(sha256sum "${FILES[@]}")
echo "Checked ${#FILES[@]} files: ${#OLD[@]} changed, $((${#UP[@]} - ${#OLD[@]})) new."
[ ${#UP[@]} -gt 0 ] || exit 0
printf '  %s\n' "${UP[@]}"
[ "$DRY" = 0 ] || { echo "Dry run: nothing uploaded."; exit 0; }

BACKUP="backups/geodata_pages_$(date +%Y-%m-%d_%H%M)"
if [ ${#OLD[@]} -gt 0 ]; then
  printf '%s\0' "${OLD[@]}" | rssh "set -e; mkdir -p ~/$BACKUP; cd $PAGES; xargs -0 cp --parents -t ~/$BACKUP; chmod -R u=rwX,go= ~/$BACKUP"
fi
for f in "${UP[@]}"; do
  q="$(printf '%q' "$f")"
  rssh "mkdir -p $PAGES/$(printf '%q' "$(dirname "$f")")"
  rscp "$f" "$TARGET:$PAGES/$f.uploading"
  rssh "mv -f $PAGES/$q.uploading $PAGES/$q"
done
echo "Uploaded ${#UP[@]} files."
[ ${#OLD[@]} -eq 0 ] || echo "Backup of the old live files: ~/$BACKUP"
