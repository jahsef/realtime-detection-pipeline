#!/usr/bin/env bash
# Linux version of run_tests.bat. Manual test runner, no CI on purpose: these need a
# CUDA device and the local (gitignored) engine files.
#
#   ./run_tests.sh                            correctness only, fast
#   ./run_tests.sh perf                       correctness + perf, records tests/results/
#   ./run_tests.sh perf --update-baseline     ...and adopt these numbers as the baseline
#
# Structured numbers land in tests/results/latest.md + latest.json (committed). Raw
# console output goes to tests/results/console.txt (gitignored).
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
mkdir -p tests/results
OUT=tests/results/console.txt

echo "=== correctness ($(date)) ===" > "$OUT"
"$PY" -m pytest tests -q >> "$OUT" 2>&1
CORRECTNESS=$?
cat "$OUT"

if [ "${1,,}" = "perf" ]; then
    printf '\n=== perf (%s) ===\n' "$(date)" >> "$OUT"
    "$PY" -m pytest -m perf -q "${@:2}" >> "$OUT" 2>&1
    PERFRESULT=$?
    echo
    sed -n '/^=== perf/,$p' "$OUT"
    cat tests/results/latest.md
    if [ "$PERFRESULT" -ne 0 ]; then
        printf '\nPERF SUITE FAILED (a measurement errored -- regressions never fail)\n'
        exit "$PERFRESULT"
    fi
fi

if [ "$CORRECTNESS" -ne 0 ]; then
    printf '\nCORRECTNESS FAILURES -- see %s\n' "$OUT"
    exit "$CORRECTNESS"
fi
printf '\nall good\n'
