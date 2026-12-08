#!/usr/bin/env bash
# Reference controllers on held-out test seeds (500 episodes) for every stage and unseen scenario.
PY=${PY:-python}
OUT=unicycle_results
mkdir -p $OUT
for st in A B C D; do
  for b in random stationary goal_p dwa; do
    [ -f $OUT/test_${st}_${b}.json ] || $PY scripts/unicycle/evaluate.py --baseline $b --stage $st --episodes 500 --num-envs 20 --cpu --out $OUT/test_${st}_${b}.json > /dev/null 2>&1
  done
done
for sc in fast_humans dense7 static_obstacles long_goals reactive_humans slow_actuator; do
  for b in goal_p dwa; do
    [ -f $OUT/scen_${sc}_${b}.json ] || $PY scripts/unicycle/evaluate.py --baseline $b --stage D --scenario $sc --episodes 500 --num-envs 20 --cpu --out $OUT/scen_${sc}_${b}.json > /dev/null 2>&1
  done
done
$PY scripts/unicycle/evaluate.py --baseline dwa --stage D --episodes 60 --num-envs 20 --cpu --traj 60 --out $OUT/eval_dwaD_traj.json > /dev/null 2>&1
echo done
