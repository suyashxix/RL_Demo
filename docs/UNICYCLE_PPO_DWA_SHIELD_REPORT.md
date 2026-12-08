# PPO with a DWA safety shield

The shield is opt-in through `scripts/unicycle/evaluate.py --shield`. It uses the existing policy checkpoint and returns its exact proposed action when the predicted clearance passes the check. An unsafe proposal triggers a small dynamic-window search. Candidate commands use the native command mapper and roll forward copies of the Waffle actuator state for two seconds. This incorporates the 0.22 m/s forward command limit, 1.82 rad/s yaw command limit, 0.11 m/s maximum speed change per 0.25 s command, wheel limits, latency, acceleration from the actuator lag, and any configured rim acceleration cap.

The controller interpolates pedestrian tracks from the same observation given to PPO and extrapolates past the final sample using their mean velocity. The shield uses the configured 0.35 m upper pedestrian radius and a 0.06 m clearance margin. It checks relative closest approach between samples. Near an existing margin breach, it relaxes the threshold to 5 mm below the current clearance, with a floor at contact. When no candidate clears the threshold, it compares predicted time to contact and worst separation against the PPO proposal. This is a local filter with approximate forecasts and finite action sampling.

Robot inputs are estimated pose, footprint, goal, wheel speeds, and the pending wheel commands. The evaluation adapter reads the actuator model state, whose deployment equivalents are encoder feedback and local command history. The shield receives no simulator pedestrian objects or ground-truth future trajectories. Simulator contact and forecast-based intrusion statistics are recorded separately for evaluation. Standalone DWA retains its original ideal-motion search and goal cost, with vectorized evaluation and the shared observation-track helper.

## Held-out results

Every controller ran on seeds 1000–1199 with 20 simulator lanes and the constant-velocity predictor. The simulator uses shared NumPy state for pedestrian goal changes after reset, so subsequent pedestrian random draws can differ after rollout lengths diverge. Intervention rates count changed PPO actions over control steps and episodes with at least one change.

| Scenario | Controller | Success | Collision | Timeout | Steps changed | Episodes changed |
|---|---|---:|---:|---:|---:|---:|
| Empty | PPO | 100% | 0% | 0% | 0% | 0% |
| Empty | PPO + shield | 100% | 0% | 0% | 0% | 0% |
| Empty | DWA | 100% | 0% | 0% | 0% | 0% |
| Two standing | PPO | 70.5% | 29.0% | 0.5% | 0% | 0% |
| Two standing | PPO + shield | 83.5% | 16.0% | 0.5% | 3.3% | 41.0% |
| Two standing | DWA | 18.5% | 30.5% | 51.0% | 0% | 0% |
| Five moving, mixed awareness | PPO | 62.0% | 37.5% | 0.5% | 0% | 0% |
| Five moving, mixed awareness | PPO + shield | 69.5% | 30.0% | 0.5% | 4.7% | 52.5% |
| Five moving, mixed awareness | DWA | 70.5% | 29.5% | 0% | 0% | 0% |
| Five moving, non-yielding | PPO | 38.5% | 61.0% | 0.5% | 0% | 0% |
| Five moving, non-yielding | PPO + shield | 49.0% | 50.5% | 0.5% | 10.0% | 80.5% |
| Five moving, non-yielding | DWA | 45.5% | 54.5% | 0% | 0% | 0% |

The shield produced 62 fewer collisions across the 600 crowd episodes, with the same three timeouts as PPO. It gained 13 percentage points in two-standing success, 7.5 in mixed moving success, and 10.5 with non-yielding pedestrians. Standalone DWA led the shield by one point in the mixed moving scenario. The shield led DWA by 3.5 points in the non-yielding scenario and by 65 points in the two-standing scenario. Empty-arena PPO and shield outcomes and motion metrics were identical.

In a local CPU microbenchmark with one visible track and four padded slots, 500 calls each had a 95th-percentile latency of 0.14 ms for a clear proposal and 3.33 ms when searching the fallback grid. Timings exclude PPO inference and simulator work.

The existing PPO checkpoint and default evaluator behavior were preserved. Results cover simulation with the fixed predictor and no added sensor noise. The shield still collided in half of the fully non-yielding episodes.

## Regression checks

All 47 native-unicycle tests passed. Full discovery ran 100 tests and reproduced four missing-SciPy errors and the Linux CPU-affinity error on Windows. The vectorized standalone DWA matched its preceding implementation on 150 sampled inputs and reproduced the archived success, collision, and timeout rates on all four held-out scenarios.

Raw results are in `unicycle_results/shield_20261130/`.

## Static training with empty-arena replay

| Short fine-tune | Empty success | Two-standing success | Five-moving success |
|---|---:|---:|---:|
| Two-standing training only | 0/48 | 32/48 | 26/48 |
| Two-standing training with 25% empty replay | 48/48 | 37/48 | 27/48 |

The replay arm recovered empty-arena performance while reaching the starting checkpoint's 37/48 two-standing validation score. The shared starting checkpoint had already lost empty-arena goal reaching. These results demonstrate recovery in a single-seed pilot and leave long-run retention open. The inference-only shield already provided larger held-out crowd gains, so training stopped after the two 12,480-step trials.

## Reproduction

```powershell
$py = 'C:/Users/Suyash/RL_project/venvs/crowdnav/Scripts/python.exe'
$run = 'unicycle_runs/takeover_20261130_empty_replay_s11'
$mixed = @('--stage','D','--scenario','mixed_awareness','--set','unicycle.empty_episode_prob=0')
& $py scripts/unicycle/evaluate.py --run $run @mixed --episodes 200 --num-envs 20 --out unicycle_results/reproduce_ppo_mixed.json
& $py scripts/unicycle/evaluate.py --run $run @mixed --shield --episodes 200 --num-envs 20 --out unicycle_results/reproduce_shield_mixed.json
& $py scripts/unicycle/evaluate.py --baseline dwa @mixed --cpu --episodes 200 --num-envs 20 --out unicycle_results/reproduce_dwa_mixed.json
```

For two standing pedestrians, add `--set unicycle.static_human_frac=0.4`. For all non-yielding pedestrians, use `--scenario oblivious_humans`. For the empty arena, use `--stage A --scenario nominal`.

The replay comparison uses two short runs initialized from `Dstat_s2`, with the same seed and optimizer settings. Both use Stage E with `unicycle.moving_only_prob=0`, so all crowd episodes have two standing pedestrians. The replay arm uses `unicycle.empty_episode_prob=0.25`, and the control uses zero. Each runs for 12,480 steps with return normalization and paired crowd validation. Empty recovery uses another 48-episode validation pass with five parked slots.

```powershell
$init = 'trained_models/unicycle_waffle/Dstat_s2/checkpoints/best_val.pt'
foreach ($prob in @(0,0.25)) {
  $trial = "unicycle_runs/reproduce_static_empty_$prob"
  & $py scripts/unicycle/train.py --stage E --set unicycle.moving_only_prob=0 --set "unicycle.empty_episode_prob=$prob" --seed 11 --steps 12480 --paired-val --normalize-returns --init $init --out $trial
  & $py scripts/unicycle/evaluate.py --run $trial --stage D --set unicycle.parked_humans=true --set unicycle.empty_episode_prob=0 --phase val --episodes 48 --num-envs 16 --out "unicycle_results/reproduce_static_empty_$prob.json"
}
```
