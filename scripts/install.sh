#!/usr/bin/env bash
# LocalBachelor Linux installer & updater (zero manual config editing).
#
# Usage:
#   ./scripts/install.sh            # Fresh install (or idempotent setup)
#   ./scripts/install.sh --update   # Update an existing installation cleanly
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

SERVICE_NAME="local-bachelor"
MODE="install"

for arg in "$@"; do
  case "$arg" in
    --update)
      MODE="update"
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./scripts/install.sh [--update]

  (no args)   Fresh install: detect Python >=3.12 (or install uv + Python 3.12),
              create .venv, install dependencies, generate config.yaml (chmod 600),
              run Alembic migrations, optionally install & start systemd service,
              and verify /healthz.

  --update    Stop local-bachelor systemd service (if active), sync origin/main,
              update .venv dependencies, run Alembic migrations, restart service,
              and verify /healthz.
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (use --help)" >&2
      exit 2
      ;;
  esac
done

log() {
  printf '\033[1;33m==>\033[0m %s\n' "$*"
}

err() {
  printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2
}

is_python_compatible() {
  local bin="$1"
  command -v "$bin" >/dev/null 2>&1 || return 1
  "$bin" -c 'import sys; raise SystemExit(0 if (3, 12) <= sys.version_info < (3, 15) else 1)' >/dev/null 2>&1
}

find_system_python() {
  for candidate in python3.13 python3.12 python3.14 python3; do
    if is_python_compatible "$candidate"; then
      command -v "$candidate"
      return 0
    fi
  done
  return 1
}

ensure_uv() {
  if command -v uv >/dev/null 2>&1; then
    command -v uv
    return 0
  fi
  if [ -x "$HOME/.local/bin/uv" ]; then
    echo "$HOME/.local/bin/uv"
    return 0
  fi
  log "Installing uv (Python package & runtime manager)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  if command -v uv >/dev/null 2>&1; then
    command -v uv
    return 0
  fi
  err "Failed to install uv."
  return 1
}

ensure_venv_and_deps() {
  local upgrade_flag="${1:-0}"
  local sys_py=""
  local uv_bin=""

  if [ ! -x ".venv/bin/python" ]; then
    if sys_py="$(find_system_python)"; then
      log "Using system Python: $sys_py ($("$sys_py" --version 2>&1))"
      if "$sys_py" -m venv .venv >/dev/null 2>&1 && [ -x ".venv/bin/pip" ]; then
        log "Created virtualenv at $REPO_ROOT/.venv"
      else
        log "System python3-venv unavailable; falling back to uv..."
        rm -rf .venv
        uv_bin="$(ensure_uv)"
        "$uv_bin" venv --python "$sys_py" .venv
      fi
    else
      log "No system Python 3.12–3.14 found; installing Python 3.12 via uv..."
      uv_bin="$(ensure_uv)"
      "$uv_bin" python install 3.12
      "$uv_bin" venv --python 3.12 .venv
    fi
  else
    log "Using existing virtualenv at $REPO_ROOT/.venv"
  fi

  if [ -z "$uv_bin" ] && command -v uv >/dev/null 2>&1; then
    uv_bin="$(command -v uv)"
  elif [ -z "$uv_bin" ] && [ -x "$HOME/.local/bin/uv" ]; then
    uv_bin="$HOME/.local/bin/uv"
  fi

  log "Installing LocalBachelor dependencies..."
  if [ -n "$uv_bin" ]; then
    if [ "$upgrade_flag" = "1" ]; then
      "$uv_bin" pip install --python .venv/bin/python --upgrade -e .
    else
      "$uv_bin" pip install --python .venv/bin/python -e .
    fi
  else
    if [ "$upgrade_flag" = "1" ]; then
      .venv/bin/pip install --upgrade -e .
    else
      .venv/bin/pip install -e .
    fi
  fi
}

read_config_field() {
  local field="$1"
  local fallback="$2"
  .venv/bin/python - "$field" "$fallback" <<'PY'
import sys
from pathlib import Path
import yaml

field, fallback = sys.argv[1], sys.argv[2]
cfg_path = Path("config.yaml")
if not cfg_path.is_file():
    print(fallback)
    raise SystemExit(0)
data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
val = data.get(field, fallback)
print(fallback if val is None or val == "" else val)
PY
}

check_healthz() {
  local port="$1"
  local url="http://127.0.0.1:${port}/healthz"
  local attempt
  for attempt in $(seq 1 20); do
    if curl -fsS "$url" 2>/dev/null | grep -q '"status"[[:space:]]*:[[:space:]]*"ok"'; then
      log "Health check passed: $url"
      return 0
    fi
    sleep 0.5
  done
  err "Health check did not return ok at $url within 10s."
  return 1
}

print_ready_url() {
  local host="$1"
  local port="$2"
  echo ""
  log "LocalBachelor is ready!"
  if [ "$host" = "0.0.0.0" ] || [ "$host" = "::" ]; then
    local lan_ip=""
    lan_ip="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
    echo "  Local URL: http://127.0.0.1:${port}/"
    if [ -n "$lan_ip" ]; then
      echo "  LAN URL:   http://${lan_ip}:${port}/"
    fi
  else
    echo "  Open: http://${host}:${port}/"
  fi
  echo ""
}

generate_config_if_missing() {
  if [ -f "config.yaml" ]; then
    log "Existing config.yaml found — keeping it intact."
    chmod 600 config.yaml || true
    return 0
  fi

  local port="8000"
  local host="127.0.0.1"
  local bind_choice="1"

  if [ -t 0 ]; then
    echo ""
    read -r -p "HTTP port [8000]: " input_port || true
    if [ -n "${input_port:-}" ]; then
      port="$input_port"
    fi

    echo "Network bind mode:"
    echo "  1) 127.0.0.1 (local-only, recommended default)"
    echo "  2) 0.0.0.0   (LAN access — reachable from other devices)"
    read -r -p "Choose bind mode [1]: " bind_choice || true
    if [ "${bind_choice:-1}" = "2" ]; then
      host="0.0.0.0"
    fi
  fi

  if ! printf '%s' "$port" | grep -Eq '^[0-9]+$' || [ "$port" -lt 1 ] || [ "$port" -gt 65535 ]; then
    err "Invalid port: $port (expected 1..65535)"
    exit 1
  fi

  log "Generating cryptographically strong bootstrap keys and writing config.yaml..."
  .venv/bin/python - "$host" "$port" <<'PY'
import secrets
import sys
from pathlib import Path
from cryptography.fernet import Fernet

host = sys.argv[1]
port = int(sys.argv[2])
secret_key = secrets.token_urlsafe(32)
settings_key = Fernet.generate_key().decode("ascii")

content = (
    "# Generated by scripts/install.sh — keep this file private (chmod 600).\n"
    f'secret_key: "{secret_key}"\n'
    f'settings_key: "{settings_key}"\n'
    'db_path: "local-bachelor.db"\n'
    'data_dir: "data_dir"\n'
    f'host: "{host}"\n'
    f"port: {port}\n"
)
Path("config.yaml").write_text(content, encoding="utf-8")
PY
  chmod 600 config.yaml
  log "Created config.yaml (permissions 600, host=${host}, port=${port})."
}

run_migrations() {
  log "Running database migrations (.venv/bin/alembic upgrade head)..."
  .venv/bin/alembic upgrade head
}

setup_systemd_optional() {
  local port="$1"
  local host="$2"

  if ! command -v systemctl >/dev/null 2>&1; then
    log "systemd not detected — start manually with:"
    echo "  .venv/bin/python -m app.main --config config.yaml"
    return 0
  fi

  local answer="n"
  if [ -t 0 ]; then
    echo ""
    read -r -p "Install and start systemd service (${SERVICE_NAME}.service)? [Y/n]: " answer || true
    answer="${answer:-Y}"
  fi

  case "$answer" in
    y|Y|yes|YES)
      local svc_user="${SUDO_USER:-$(id -un)}"
      log "Installing ${SERVICE_NAME}.service for user '${svc_user}'..."
      if [ "$(id -u)" -eq 0 ]; then
        .venv/bin/python scripts/install_systemd.py --name "$SERVICE_NAME" --user "$svc_user" --force --apply
      else
        sudo .venv/bin/python scripts/install_systemd.py --name "$SERVICE_NAME" --user "$svc_user" --force --apply
      fi
      check_healthz "$port"
      print_ready_url "$host" "$port"
      ;;
    *)
      log "Skipping systemd service installation."
      echo "Start manually with:"
      echo "  .venv/bin/python -m app.main --config config.yaml"
      print_ready_url "$host" "$port"
      ;;
  esac
}

run_update() {
  local was_active="0"
  if command -v systemctl >/dev/null 2>&1; then
    if systemctl is-active --quiet "${SERVICE_NAME}.service" 2>/dev/null; then
      was_active="1"
      log "Stopping active ${SERVICE_NAME}.service..."
      if [ "$(id -u)" -eq 0 ]; then
        systemctl stop "${SERVICE_NAME}.service"
      else
        sudo systemctl stop "${SERVICE_NAME}.service"
      fi
    fi
  fi

  log "Syncing repository with origin/main..."
  git fetch origin main
  git pull --ff-only origin main

  ensure_venv_and_deps 1
  run_migrations

  local host port
  host="$(read_config_field host 127.0.0.1)"
  port="$(read_config_field port 8000)"

  if [ "$was_active" = "1" ]; then
    log "Restarting ${SERVICE_NAME}.service..."
    if [ "$(id -u)" -eq 0 ]; then
      systemctl start "${SERVICE_NAME}.service"
    else
      sudo systemctl start "${SERVICE_NAME}.service"
    fi
    check_healthz "$port"
    print_ready_url "$host" "$port"
  else
    log "Update complete. Start the server with:"
    echo "  .venv/bin/python -m app.main --config config.yaml"
  fi
}

run_install() {
  ensure_venv_and_deps 0
  generate_config_if_missing
  run_migrations

  local host port
  host="$(read_config_field host 127.0.0.1)"
  port="$(read_config_field port 8000)"

  setup_systemd_optional "$port" "$host"
}

if [ "$MODE" = "update" ]; then
  run_update
else
  run_install
fi
