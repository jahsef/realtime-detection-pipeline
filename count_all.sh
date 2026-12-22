#!/usr/bin/env bash
# Linux version of count_all.bat: counts non-empty, non-comment lines in all .py files (skips .venv and .git)
# double-clicked (no terminal attached): reopen in a terminal window that stays open, like a .bat
case "${TERM:-dumb}" in dumb) launched_from_gui=1;; *) launched_from_gui=;; esac
if [ -n "$launched_from_gui" ] && [ ! -t 0 ] && [ -z "$RDP_IN_TERM" ]; then
    export RDP_IN_TERM=1
    self="$(realpath "$0")"
    if command -v konsole >/dev/null; then exec konsole --hold -e "$self" "$@"; fi
    if command -v gnome-terminal >/dev/null; then exec gnome-terminal -- bash -c '"$0" "$@"; read -rp "Press Enter to close"' "$self" "$@"; fi
    if command -v xterm >/dev/null; then exec xterm -hold -e "$self" "$@"; fi
fi
cd "$(dirname "$0")"
echo "Counting lines of code in all .py files (skips .venv and .git)"; echo
find . \( -name .venv -o -name .git \) -prune -o -name '*.py' -type f -print | sort | while read -r f; do
    printf '%s: %s lines\n' "$f" "$(awk '{gsub(/[ \t\r]/,"")} $0!="" && substr($0,1,1)!="#"{n++} END{print n+0}' "$f")"
done | tee /dev/stderr | awk '{t+=$(NF-1)} END{print "\n========================================\nTotal lines of code: " t "\n========================================"}'
