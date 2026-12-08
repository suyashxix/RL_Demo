# Native-unicycle PPO follow-up

The reference checkpoint is `unicycle_runs/takeover_20261130_empty_replay_s11/checkpoints/best_val.pt`. The preceding shield is commit `ba490ef` on `unicycle-ppo-fix`. Checkpoints, trajectories, statistics, and logs from this pass are written under new local paths.

## Protocol

- The reference comparison reruns PPO, PPO with the existing shield, and DWA on 400 initial seeds per scenario, 1000–1399. Seeds 1000–1199 reproduce the previous panel and seeds 1200–1399 extend it. All PPO results for the incumbent are evaluations of one trained checkpoint. Episode uncertainty is not uncertainty across training runs.
- Report 95% Wilson intervals for individual success rates and approximate paired 95% intervals for success differences from resampling blocks of 20 consecutive seeds. Matching initial seeds does not freeze subsequent pedestrian randomness because the simulator shares a NumPy random stream across vector lanes.
- Short pilots use a common warm start, training seed 21, 3840 PPO transitions, eight lanes, return normalization and four-way checkpoint selection on seeds 0–31. Shielding is off in training and validation. Holdout selection occurs after ranking validation checkpoints.
- The control replays 25% empty episodes and otherwise samples mixed moving or two-standing crowds. Balanced replay changes the mix to about 25% each of empty, two standing, five mixed-moving, and five non-yielding. The clearance arm adds a small bounded clearance cost from visible constant-velocity tracks and nominal pedestrian radius. The imitation arm collects 2048 DWA transitions in moving crowds only, saves those observations, actions and recurrent masks, and warm-starts the unchanged attention PPO network before the same PPO fine-tune.
- Advancement requires 32/32 empty validation wins, two-standing validation within one episode of the incumbent, and at least four additional successes over both the incumbent and the control across the 128 pooled validation episodes. A promising result requires an independent training seed before extending the training budget.

## Results and checkpoint selection

The archived 200-episode rates were 100%, 70.5%, 62.0% and 38.5% with the incumbent PPO, and 100%, 83.5%, 69.5% and 49.0% with the shield, in empty, two-standing, mixed-moving and non-yielding settings respectively. Standalone DWA scored 100%, 18.5%, 70.5% and 45.5%.

### Reproduced and extended baseline

Each controller cell gives success, collision and timeout counts, followed by the 95% success interval. Each scenario has 400 episodes per controller.

| Scenario | PPO | PPO + shield | DWA | Shield vs PPO, paired percentage points |
|---|---|---|---|---|
| Empty | 400 / 0 / 0 [99.0%, 100%] | 400 / 0 / 0 [99.0%, 100%] | 400 / 0 / 0 [99.0%, 100%] | 0.0 [0.0, 0.0] |
| Two standing | 288 / 110 / 2 [67.4%, 76.2%] | 326 / 67 / 7 [77.4%, 85.0%] | 71 / 127 / 202 [14.3%, 21.8%] | +9.5 [+4.5, +14.3] |
| Mixed moving | 246 / 152 / 2 [56.6%, 66.1%] | 281 / 117 / 2 [65.6%, 74.5%] | 266 / 134 / 0 [61.7%, 70.9%] | +8.8 [+3.3, +14.5] |
| All non-yielding | 148 / 249 / 3 [32.4%, 41.8%] | 181 / 216 / 3 [40.4%, 50.1%] | 184 / 216 / 0 [41.2%, 50.9%] | +8.2 [+3.0, +13.7] |

The first 200 outcomes matched the archived episode outcomes in all twelve controller/scenario combinations. The shield reduced collisions versus PPO in all three crowd settings. Two-standing timeouts increased from two to seven. The shield had the highest mixed-moving point estimate at 70.25%, and DWA had the highest non-yielding point estimate at 46.0%.

The 400-episode expansion uses `unicycle_results/next_20261130/`. Valid pilot runs use `unicycle_runs/next_isolated_20261130_*`. Each pilot has `run.json`, `progress.csv`, `eval.csv`, a console log and its own `checkpoints/best_val.pt`. The incumbent remains the reference until pilot results warrant promotion.

Initial diagnostic runs under `unicycle_runs/next_20261130_*` exposed shared inherited config objects. Constructing the non-yielding validation config changed mixed-awareness validation in the same process. Those artifacts are preserved and excluded from selection. The corrected constructor copies inherited configuration sections per instance, and the rerun uses a shorter budget.

### Isolated training pilots

Each validation cell is successes out of 32. The four separately executed trials share training seed 21 and a common starting checkpoint, so these results measure one matched training seed per configuration.

| Arm | Empty | Two standing | Mixed moving | All non-yielding | Total / 128 |
|---|---:|---:|---:|---:|---:|
| Incumbent before fine-tuning | 32 | 20 | 21 | 12 | 85 |
| PPO control | 32 | 23 | 18 | 10 | 83 |
| Balanced replay | 32 | 23 | 21 | 7 | 83 |
| Anticipatory clearance | 32 | 19 | 22 | 10 | 83 |
| DWA cloning then PPO | 0 | 6 | 17 | 5 | 28 |

Balanced replay preserved empty and two-standing performance in validation, and traded three non-yielding successes for three mixed-moving successes relative to the control. Clearance produced the best mixed-moving result while tying the control on pooled success. Behavior cloning reduced the demonstration loss during its pass over 2048 transitions, then the resulting fine-tuned policy failed all empty-arena validation episodes. The replay and clearance variants retained the architecture and avoided imitation of DWA in two-standing scenes.

None passed the advancement rule. No second seed, combined variant or longer run was launched. Clearance was carried to a diagnostic held-out comparison because it tied for highest pooled validation and led mixed-moving validation. The incumbent remains the deployment reference.

### Held-out clearance challenger

The challenger is `unicycle_runs/next_isolated_20261130_clearance_s21/checkpoints/best_val.pt`. Comparison uses the common 200-seed subset, 1000–1199. Each cell gives successes, collisions, and timeouts. Deltas compare success against the incumbent with the same shield setting and give paired 95% intervals in percentage points.

| Scenario | Clearance PPO | PPO delta | Clearance PPO + shield | Shield delta |
|---|---|---|---|---|
| Empty | 200 / 0 / 0 | 0.0 [0.0, 0.0] | 200 / 0 / 0 | 0.0 [0.0, 0.0] |
| Two standing | 138 / 62 / 0 | −1.5 [−9.0, +6.0] | 147 / 42 / 11 | −10.0 [−14.5, −5.5] |
| Mixed moving | 127 / 73 / 0 | +1.5 [−8.5, +11.5] | 143 / 57 / 0 | +2.0 [−7.5, +11.5] |
| All non-yielding | 80 / 120 / 0 | +1.5 [−4.0, +6.5] | 101 / 99 / 0 | +1.5 [−6.0, +9.5] |

The unshielded moving-crowd gains are inconclusive, and the shielded challenger lost 20 successes in the two-standing scenario. The incumbent at `unicycle_runs/takeover_20261130_empty_replay_s11/checkpoints/best_val.pt` remains the best all-around checkpoint. This campaign did not reach the mixed and non-yielding success targets. Longer local or server training is unwarranted for these pilot configurations.

[Validation change plot](../unicycle_results/next_20261130/validation_summary.png) · [Training diagnostics](../unicycle_results/next_20261130/training_diagnostics.png)

The final paired intervals and outcome counts are saved in `unicycle_results/next_20261130/isolated_final_statistics.txt`. The demonstrations and post-imitation checkpoint remain in the imitation run directory alongside the PPO checkpoint.

## Reproduce or continue locally

Run from the repository root in PowerShell. A new tag keeps existing artifacts intact. A phase with a partially completed training directory requires a new tag. Run GPU training phases serially.

```powershell
$py = 'C:/Users/Suyash/RL_project/venvs/crowdnav/Scripts/python.exe'
$tag = 'next_reproduction'
& $py scripts/unicycle/next_phase.py baseline --tag $tag
& $py scripts/unicycle/next_phase.py validation --tag $tag
& $py scripts/unicycle/next_phase.py pilots --tag $tag --seed 21
# Reproduce the diagnostic clearance challenger from this report.
& $py scripts/unicycle/next_phase.py candidate --tag $tag --candidate "unicycle_runs/${tag}_clearance_s21"
$runs = (Get-ChildItem "unicycle_runs/${tag}_*_s21" -Directory).FullName
& $py scripts/unicycle/next_phase_summary.py "unicycle_results/$tag" --runs $runs --plot "unicycle_results/$tag/validation_curves.png" --training-plot "unicycle_results/$tag/training_diagnostics.png"
& $py -m unittest tests.test_unicycle_deployment tests.test_unicycle_shield tests.test_unicycle_dynamics tests.test_unicycle_env tests.test_unicycle_learning
```

## Offline deployment preparation

`scripts/unicycle/deployment.py` converts synchronized pose, goal, body-frame forward velocity and yaw rate, and observed pedestrian tracks to the native PPO inputs. Transform poses, goals, tracks and track velocities into a common odometry frame upstream. Pass world-axis relative pedestrian displacements into the policy and shield. The attention network performs its own robot-frame transform. The adapter produces velocity in m/s and yaw rate in rad/s, reconstructs wheel speeds from odometry, and tracks locally queued commands for the shield. Reset the adapter and recurrent state together.

Offline tests check the simulator's empty observation shape and values, nonzero-yaw axes, pedestrian forecasts, clipping and reset. This adapter has no ROS publisher. A future Humble node still needs timestamp and transform checks, track and odometry freshness limits, command timeout and independent safety gating. Constant-velocity estimates and clean simulated detections leave limitations under noise, dropout, unexpected motion and actuator mismatch. No physical robot or shared server was used.

The native-unicycle regression suite passed 52 tests. Full discovery ran 105 tests and reproduced the five existing SciPy and Windows CPU-affinity errors. The pilot and offline adapter code landed in `2d56a56`, and the config isolation fix landed in `39ba64a`.
