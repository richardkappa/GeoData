#!/usr/bin/env bash
# Upload changed game files to the live site, backing up the live copies first.
# Usage: ./deploy.sh [--dry-run] [--force] [files...]   (default: all web files)
# Never deletes server files. --force allows uncommitted changes in hexgame/.
set -euo pipefail
. "$(dirname "$0")/_common.sh"

DRY=0; FORCE=0; FILES=()
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --force) FORCE=1 ;;
    -*) echo "Unknown option $a" >&2; exit 1 ;;
    *) FILES+=("${a#./}") ;;
  esac
done

cd "$HERE"
if [ "$FORCE" = 0 ] && [ -n "$(git status --porcelain -- .)" ]; then
  echo "hexgame/ has uncommitted changes: commit first, or use --force." >&2
  git status --short -- . >&2
  exit 1
fi
[ ${#FILES[@]} -gt 0 ] || mapfile -t FILES < <(list_web_files)
for f in "${FILES[@]}"; do
  [ -f "$f" ] || { echo "No such file: $f" >&2; exit 1; }
  is_web_file "$f" || { echo "Not a web file: $f" >&2; exit 1; }
done

# Compare checksums with the live copies (missing live files count as new).
declare -A LIVE
while read -r sum f; do LIVE["${f#./}"]="$sum"; done < <(
  rssh "cd $REMOTE_DIR && sha256sum $(printf '%q ' "${FILES[@]}") 2>/dev/null" || true)
CHANGED=(); NEW=()
for f in "${FILES[@]}"; do
  sum="$(sha256sum "$f" | cut -d' ' -f1)"
  if [ -z "${LIVE[$f]:-}" ]; then NEW+=("$f")
  elif [ "${LIVE[$f]}" != "$sum" ]; then CHANGED+=("$f"); fi
done

echo "Checked ${#FILES[@]} files: ${#CHANGED[@]} changed, ${#NEW[@]} new."
for f in "${CHANGED[@]}"; do echo "  changed: $f"; done
for f in "${NEW[@]}"; do echo "  new:     $f"; done
UP=("${CHANGED[@]}" "${NEW[@]}")
[ ${#UP[@]} -gt 0 ] || exit 0
[ "$DRY" = 0 ] || { echo "Dry run: nothing uploaded."; exit 0; }

# Back up live versions of changed files, then upload one file at a time.
BACKUP="backups/hexgame_$(date +%Y-%m-%d_%H%M)"
if [ ${#CHANGED[@]} -gt 0 ]; then
  rssh "set -e; mkdir -p ~/$BACKUP; cd $REMOTE_DIR; cp --parents $(printf '%q ' "${CHANGED[@]}") ~/$BACKUP/; chmod -R u=rwX,go= ~/$BACKUP"
fi
for f in "${UP[@]}"; do
  d="$(dirname "$f")"
  rssh "mkdir -p $REMOTE_DIR/$(printf '%q' "$d")"
  rscp "$f" "$TARGET:$REMOTE_DIR/$f.uploading"
  rssh "mv -f $REMOTE_DIR/$(printf '%q' "$f").uploading $REMOTE_DIR/$(printf '%q' "$f")"
  echo "  uploaded: $f"
done

echo "Uploaded ${#UP[@]} files."
[ ${#CHANGED[@]} -gt 0 ] && echo "Backup of the old live files: ~/$BACKUP"
echo "Commit: $(git rev-parse --short HEAD)$([ "$FORCE" = 1 ] && echo ' (plus uncommitted changes)')"
