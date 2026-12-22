#!/usr/bin/env bash
# Linux version of aimbot.bat. Extra args go to aimbot.py (e.g. --config other.json).
# double-clicked (no terminal attached): reopen in a terminal window that stays open, like a .bat
case "${TERM:-dumb}" in dumb) launched_from_gui=1;; *) launched_from_gui=;; esac
if [ -n "$launched_from_gui" ] && [ ! -t 0 ] && [ -z "$RDP_IN_TERM" ]; then
    export RDP_IN_TERM=1
    self="$(realpath "$0")"
    if command -v konsole >/dev/null; then exec konsole --hold -e "$self" "$@"; fi
    if command -v gnome-terminal >/dev/null; then exec gnome-terminal -- bash -c '"$0" "$@"; read -rp "Press Enter to close"' "$self" "$@"; fi
    if command -v xterm >/dev/null; then exec xterm -hold -e "$self" "$@"; fi
fi
here="$(cd "$(dirname "$0")" && pwd)"; cd "$here"
PY="$here/.venv/bin/python"; [ -x "$PY" ] || PY=python3
exec "$PY" -m src.aimbot.aimbot --config "config/cfg.json" "$@"
