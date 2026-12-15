# Shared settings for deploy.sh and pull_live.sh (sourced, not run).
# Server details live outside the repo, in secrets/hexgame_deploy.env
# (HEXGAME_SSH_HOST, _USER, _PORT, _KEY, HEXGAME_REMOTE_DIR). Override with HEXGAME_DEPLOY_ENV.

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${HEXGAME_DEPLOY_ENV:-$HERE/../../secrets/hexgame_deploy.env}"
[ -f "$ENV_FILE" ] || { echo "Missing $ENV_FILE" >&2; exit 1; }
# shellcheck disable=SC1090
. "$ENV_FILE"
for v in HEXGAME_SSH_HOST HEXGAME_SSH_USER HEXGAME_SSH_PORT HEXGAME_SSH_KEY HEXGAME_REMOTE_DIR; do
  [ -n "${!v:-}" ] || { echo "$v not set in $ENV_FILE" >&2; exit 1; }
done

REMOTE_DIR="$HEXGAME_REMOTE_DIR"   # relative to the SSH home folder
TARGET="$HEXGAME_SSH_USER@$HEXGAME_SSH_HOST"
SSH_OPTS=(-i "$HEXGAME_SSH_KEY" -o BatchMode=yes -o LogLevel=ERROR)

rssh() { ssh "${SSH_OPTS[@]}" -p "$HEXGAME_SSH_PORT" "$TARGET" "$@"; }
rscp() { scp -q "${SSH_OPTS[@]}" -P "$HEXGAME_SSH_PORT" "$@"; }

# Served files are everything except source, scripts and docs.
# data/la/ is an old, unused folder still on the server.
is_web_file() {
  case "$1" in
    *.py|*.sh|*.md|*.pyc|*~|*.bak|*.orig|*.swp|.DS_Store|*/.DS_Store) return 1 ;;
    data/la/*|__pycache__/*|*/__pycache__/*) return 1 ;;
  esac
  return 0
}

list_web_files() {
  (cd "$HERE" && find . -type f | sed 's|^\./||' | sort | while read -r f; do
    is_web_file "$f" && echo "$f"; done)
}
