#!/usr/bin/env bash
# Held-out evaluation matrix (test seeds 1000+, deterministic policy, best validation checkpoint).
# Idempotent: existing outputs are skipped. CPU=--cpu to keep the GPU free.
PY=${PY:-python}
R=unicycle_runs
O=unicycle_results
E="$PY scripts/unicycle/evaluate.py ${CPU:-}"
MIX="--set robot.visible=true --set unicycle.unaware_frac=0.5"
run() {
  local out=$1; shift
  [ -f $out ] && return
  local prev="" rd=""
  for x in "$@"; do [ "$prev" = "--run" ] && rd=$x; prev=$x; done
  # only finished (or deliberately truncated) runs; never cancelled or still-training ones
  if [ -n "$rd" ]; then
    [ -f $rd/done.json ] || return
    grep -q cancelled $rd/done.json && return
  fi
  "$@" --out $out > ${out%.json}.log 2>&1
}
for s in 1 2 3; do
  for ab in w024 raw lr15; do [ -f $R/C_${ab}_s$s/eval.csv ] && run $O/ablC_${ab}_s$s.json $E --run $R/C_${ab}_s$s --episodes 500; done
  run $O/mixC_ppo_s$s.json        $E --run $R/Cmix_s$s --episodes 500
  run $O/mixC_ppo-rn_s$s.json     $E --run $R/Cmixrn_s$s --episodes 500
  run $O/test_D_ppo_s$s.json      $E --run $R/D_s$s --episodes 500
  run $O/test_D_ppo-scratch_s$s.json $E --run $R/Dscr_s$s --episodes 500
  run $O/mixD_ppo_s$s.json        $E --run $R/Dmix_s$s --episodes 500
  run $O/mixD_ppo-rn_s$s.json     $E --run $R/Dmixrn_s$s --episodes 500
  run $O/mixD_ppo-rn-gst_s$s.json $E --run $R/Dmixgst_s$s --episodes 500
  [ -d $R/Dmixstd_s$s ] && run $O/mixD_ppo-rn-std_s$s.json $E --run $R/Dmixstd_s$s --episodes 500
  for sc in fast_humans dense7 static_obstacles long_goals oblivious_humans reactive_humans slow_actuator; do
    run $O/scen_${sc}_ppo-rn_s$s.json $E --run $R/Dmixrn_s$s --scenario $sc --episodes 200
  done
done
for st in C D; do for b in random stationary goal_p dwa; do
  run $O/mix${st}_${b}.json $E --baseline $b --stage $st $MIX --episodes 500 --cpu
done; done
for sc in fast_humans dense7 static_obstacles long_goals oblivious_humans reactive_humans slow_actuator; do
  for b in goal_p dwa; do run $O/scen_${sc}_m${b}.json $E --baseline $b --stage D $MIX --scenario $sc --episodes 200 --cpu; done
done
run $O/eval_corrD_traj.json $E --run $R/Dmixrn_s1 --episodes 60 --num-envs 20 --traj 60
run $O/eval_dwaD_traj.json  $E --baseline dwa --stage D $MIX --episodes 60 --num-envs 20 --traj 60 --cpu
echo done
