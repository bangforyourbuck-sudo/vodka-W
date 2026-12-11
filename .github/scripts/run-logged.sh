#!/usr/bin/env bash
# Runs one CI command and prints its output as usual. If the command fails,
# it also attaches the important part of the output (compiler errors, failed
# tests, and the last lines) to the run as an error note, so the reason
# shows on the pull request's Checks page without opening the full log.
#
# Usage: run-logged.sh "<title>" <command> [args...]
set -uo pipefail

title="$1"
shift
log="$(mktemp)"

"$@" 2>&1 | tee "$log"
status=${PIPESTATUS[0]}

if [ "$status" -ne 0 ]; then
  # Error lines and failed-test headers first, then the end of the output.
  important="$(grep -E '^error|panicked at|^---- .* ----$|^test .* FAILED$|^ERR|ERR_PNPM|error TS[0-9]+' "$log" | head -n 80)"
  body="$important"$'\n'"--- last lines ---"$'\n'"$(tail -n 40 "$log")"
  body="${body//'%'/'%25'}"
  body="${body//$'\r'/'%0D'}"
  body="${body//$'\n'/'%0A'}"
  echo "::error title=${title} failed (exit ${status})::${body}"
fi
exit "$status"
