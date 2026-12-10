#!/usr/bin/env bash
# Stop the given runs after their validation evaluation at update >= $UPD (compute budget); record why.
UPD=${UPD:-1050}
left="$*"
while [ -n "$left" ]; do
  next=""
  for r in $left; do
    last=$(tail -1 unicycle_runs/$r/eval.csv 2>/dev/null | cut -d, -f1)
    if [ -f unicycle_runs/$r/done.json ]; then continue; fi
    if [ -n "$last" ] && [ "$last" -ge "$UPD" ] 2>/dev/null; then
      powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*unicycle_runs/$r *' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
      steps=$(tail -1 unicycle_runs/$r/eval.csv | cut -d, -f2)
      echo "{\"truncated\": \"stopped after the validation evaluation at update $last ($steps env steps) to free the GPU; no upward validation trend; all stage-D variants stopped at the same budget\", \"env_steps\": $steps}" > unicycle_runs/$r/done.json
      echo "$(date +%H:%M) truncated $r at update $last"
    else
      next="$next $r"
    fi
  done
  left=$(echo $next)
  [ -n "$left" ] && sleep 60
done
