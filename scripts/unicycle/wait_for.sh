#!/usr/bin/env bash
# wait (max ~9.5 min) until all given files exist; print which are still missing
end=$((SECONDS+570))
while [ $SECONDS -lt $end ]; do
  missing=0; for f in "$@"; do [ -e "$f" ] || missing=1; done
  [ $missing = 0 ] && break
  sleep 20
done
date +%H:%M; for f in "$@"; do [ -e "$f" ] && echo "ok   $f" || echo "wait $f"; done
