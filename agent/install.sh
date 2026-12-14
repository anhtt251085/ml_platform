#!/usr/bin/env bash
# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
#
# SAI Platform lab agent installer for a Linux lab PC (docs/LAB_SETUP.md).
#
#   sudo agent/install.sh --server https://platform.example --token "$SAI_AGENT_TOKEN" \
#        --target cortex-m7 --driver pyocd --serial /dev/serial/by-id/usb-STMicroelectronics_STLINK-V3_...
#   sudo agent/install.sh --server URL --token TOKEN --boards my-boards.json
#   agent/install.sh --dry-run ...        # print every step, change nothing (no root needed)
#
# Steps: check the OS and Python, copy the agent (agent/, backend/hil.py, harness/) to --prefix, create a venv with
# the agent's Python dependencies, check the cross toolchains and probe tools, write boards.json (from --boards, the
# board flags, or the guided prompt), store the server and token in an env file readable by root only, register the
# boards once, install and start a systemd service, and finish with `board_agent.py doctor`.
set -euo pipefail

SERVER="${SAI_AGENT_SERVER:-}"
TOKEN="${SAI_AGENT_TOKEN:-}"
PREFIX=/opt/sai-agent
CONF_DIR=/etc/sai-agent
SERVICE=sai-agent
RUN_USER="${SUDO_USER:-${USER:-root}}"
BOARDS=""
DRY=0
NO_SERVICE=0
NO_REGISTER=0
PYTHON="${PYTHON:-python3}"
EXTRA_PIP=""
RISCV_GCC="${SAI_MD6605_GCC:-}"
INIT_ARGS=()

usage() {
  sed -n '4,15p' "$0" | sed 's/^# \{0,1\}//'
  cat <<'EOF'

Options:
  --server URL          platform URL (or $SAI_AGENT_SERVER)
  --token TOKEN         agent token from Admin -> Lab agents (or $SAI_AGENT_TOKEN)
  --boards FILE         an existing boards.json; otherwise the board flags below or the guided prompt
  --target T --driver D --serial PATH --id ID --name NAME --uid UID --jlink-device DEV --pyocd-target T
  --uhubctl "ARGS"      board flags passed to `board_agent.py init`
  --prefix DIR          install directory (default /opt/sai-agent)
  --conf-dir DIR        boards.json and agent.env (default /etc/sai-agent)
  --riscv-gcc PATH      riscv-none-elf-gcc when it is not on PATH (stored as SAI_MD6605_GCC)
  --user USER           user the service runs as (default: the sudo caller); must be in the dialout group
  --python PY           Python 3.10+ interpreter (default python3)
  --no-service          do not install the systemd service (run board_agent.py yourself)
  --no-register         skip the one-shot registration check
  --dry-run             print every step instead of running it
  -h, --help            this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --server) SERVER="$2"; shift 2 ;;
    --token) TOKEN="$2"; shift 2 ;;
    --boards) BOARDS="$2"; shift 2 ;;
    --prefix) PREFIX="$2"; shift 2 ;;
    --user) RUN_USER="$2"; shift 2 ;;
    --python) PYTHON="$2"; shift 2 ;;
    --conf-dir) CONF_DIR="$2"; shift 2 ;;
    --riscv-gcc) RISCV_GCC="$2"; shift 2 ;;
    --no-service) NO_SERVICE=1; shift ;;
    --no-register) NO_REGISTER=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --target|--driver|--serial|--id|--name|--uid|--jlink-device|--pyocd-target|--uhubctl|--port|--baud)
      INIT_ARGS+=("$1" "$2"); shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$PREFIX/venv"
PY="$VENV/bin/python"
AGENT="$PREFIX/agent/board_agent.py"
ENV_FILE="$CONF_DIR/agent.env"
TOKEN_FILE="$CONF_DIR/token/agent.token"
BOARDS_JSON="$CONF_DIR/boards.json"

step() { printf '\n==> %s\n' "$*"; }
run() {                      # run a command, or print it in dry-run mode
  if [ "$DRY" = 1 ]; then printf '[dry-run] %s\n' "$*"; else "$@"; fi
}
write_file() {               # write_file PATH MODE < content (secrets are masked in dry-run output)
  local path="$1" mode="$2" content
  content="$(cat)"
  if [ "$DRY" = 1 ]; then
    printf '[dry-run] write %s (mode %s):\n' "$path" "$mode"
    printf '%s\n' "$content" | sed -e 's/^SAI_AGENT_TOKEN=.*/SAI_AGENT_TOKEN=<hidden>/' -e 's/^/    /'
  else
    install -d "$(dirname "$path")"
    umask 077
    printf '%s\n' "$content" > "$path"
    chmod "$mode" "$path"
  fi
}
die() { echo "ERROR: $*" >&2; exit 1; }

step "Checking the system"
[ "$(uname -s)" = Linux ] || die "the lab agent installer supports Linux only"
command -v "$PYTHON" >/dev/null || die "$PYTHON not found: install Python 3.10 or newer"
"$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
  || die "Python 3.10 or newer is needed ($("$PYTHON" -V 2>&1))"
"$PYTHON" -c 'import venv' 2>/dev/null || die "python3-venv is missing (apt install python3-venv)"
[ -z "$SERVER" ] && [ "$DRY" = 0 ] && die "--server is required (or set SAI_AGENT_SERVER)"
[ -z "$TOKEN" ] && [ "$DRY" = 0 ] && die "--token is required: create one in Admin -> Lab agents (or set SAI_AGENT_TOKEN)"
if [ "$DRY" = 0 ] && [ "$(id -u)" != 0 ] && [ "$NO_SERVICE" = 0 ]; then
  die "run as root (sudo) to install the service, or pass --no-service with a --prefix you can write"
fi
echo "source $SRC -> $PREFIX, config $CONF_DIR, service user $RUN_USER"

step "Copying the agent"
run install -d "$PREFIX/agent" "$PREFIX/backend" "$PREFIX/harness"
run cp "$SRC/agent/board_agent.py" "$PREFIX/agent/"
run cp "$SRC/backend/__init__.py" "$SRC/backend/hil.py" "$SRC/backend/tokenkeeper.py" "$PREFIX/backend/"
run cp -r "$SRC/harness/." "$PREFIX/harness/"

step "Python environment (numpy, pyserial, pyocd)"
run "$PYTHON" -m venv "$VENV"
run "$PY" -m pip install --quiet --upgrade pip
run "$PY" -m pip install --quiet "numpy>=1.26" "pyserial>=3.5" "pyocd>=0.36" $EXTRA_PIP

step "Toolchains and probe tools"
for tool in arm-none-eabi-gcc riscv-none-elf-gcc pyocd JLinkExe uhubctl qemu-system-arm qemu-system-riscv32; do
  if command -v "$tool" >/dev/null || [ -x "$VENV/bin/$tool" ]; then echo "  found   $tool"; else echo "  missing $tool"; fi
done
echo "  (which ones a board needs: board_agent.py doctor, at the end; the RISC-V gcc may also be SAI_MD6605_GCC)"

step "boards.json"
if [ -n "$BOARDS" ]; then
  [ -f "$BOARDS" ] || die "$BOARDS not found"
  run install -d "$CONF_DIR"
  run install -m 0644 "$BOARDS" "$BOARDS_JSON"
elif [ "$DRY" = 1 ]; then
  if [ ${#INIT_ARGS[@]} -gt 0 ]; then
    "$PYTHON" "$SRC/agent/board_agent.py" init --dry-run --out "$BOARDS_JSON" "${INIT_ARGS[@]}" \
      | sed 's/^/    /' || die "invalid board flags"
  fi
  echo "[dry-run] $PY $AGENT init --out $BOARDS_JSON ${INIT_ARGS[*]:-(guided prompt)}"
else
  install -d "$CONF_DIR"
  "$PY" "$AGENT" init --out "$BOARDS_JSON" ${INIT_ARGS[@]+"${INIT_ARGS[@]}"}
fi

step "Server ($ENV_FILE) and token ($TOKEN_FILE, readable by the service user only)"
write_file "$ENV_FILE" 600 <<EOF
SAI_AGENT_SERVER=$SERVER
SAI_AGENT_TOKEN_FILE=$TOKEN_FILE${RISCV_GCC:+
SAI_MD6605_GCC=$RISCV_GCC}
EOF
# the agent rotates its token before it expires and writes the new one here (backend/tokenkeeper.py): the file and
# its directory belong to the service user
if [ "$DRY" = 1 ]; then
  printf '[dry-run] write %s (mode 600, owner %s): <hidden>\n' "$TOKEN_FILE" "$RUN_USER"
else
  install -d -m 700 -o "$RUN_USER" "$(dirname "$TOKEN_FILE")"
  ( umask 077; printf '%s\n' "$TOKEN" > "$TOKEN_FILE" )
  chown "$RUN_USER" "$TOKEN_FILE"
  chmod 600 "$TOKEN_FILE"
fi

if [ "$NO_REGISTER" = 0 ]; then
  step "Registering the boards"
  if [ "$DRY" = 1 ]; then
    echo "[dry-run] SAI_AGENT_TOKEN=<hidden> $PY $AGENT register --server $SERVER --boards $BOARDS_JSON"
  else
    SAI_AGENT_TOKEN="$TOKEN" "$PY" "$AGENT" register --server "$SERVER" --boards "$BOARDS_JSON" \
      || die "registration failed: check the server URL and the token (board_agent.py doctor)"
  fi
fi

if [ "$NO_SERVICE" = 0 ]; then
  step "systemd service $SERVICE"
  if [ "$RUN_USER" != root ] && ! id -nG "$RUN_USER" 2>/dev/null | grep -qw dialout; then
    run usermod -aG dialout "$RUN_USER"
  fi
  GROUPS_=dialout
  getent group plugdev >/dev/null 2>&1 && GROUPS_="dialout plugdev"     # probe udev rules often use plugdev
  write_file "/etc/systemd/system/$SERVICE.service" 644 <<EOF
[Unit]
Description=SAI Platform lab agent (board farm)
After=network-online.target
Wants=network-online.target

[Service]
User=$RUN_USER
SupplementaryGroups=$GROUPS_
EnvironmentFile=$ENV_FILE
WorkingDirectory=$PREFIX
Environment=PATH=$VENV/bin:/usr/local/bin:/usr/bin:/bin:/opt/SEGGER/JLink
ExecStart=$PY $AGENT run --boards $BOARDS_JSON
Restart=always
RestartSec=10
# the agent handles packages from a network peer: no privilege gain, a private /tmp, a read-only system (the work
# folder and the token folder, which rotation rewrites, stay writable)
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=full
ReadWritePaths=$PREFIX/agent_work $(dirname "$TOKEN_FILE")
UMask=0077

[Install]
WantedBy=multi-user.target
EOF
  run install -d -o "$RUN_USER" "$PREFIX/agent_work"
  run systemctl daemon-reload
  run systemctl enable --now "$SERVICE"
  echo "logs: journalctl -u $SERVICE -f"
fi

step "Doctor"
if [ "$DRY" = 1 ]; then
  echo "[dry-run] $PY $AGENT doctor --boards $BOARDS_JSON --server $SERVER"
else
  SAI_AGENT_TOKEN="$TOKEN" "$PY" "$AGENT" doctor --boards "$BOARDS_JSON" --server "$SERVER" || {
    echo "doctor reported failures: fix them, then: sudo systemctl restart $SERVICE" >&2; exit 1; }
fi
echo
echo "Done. Next: Board Farm -> the board is listed; press Calibrate on it (docs/LAB_SETUP.md, step 6)."
