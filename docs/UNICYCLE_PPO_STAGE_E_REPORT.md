# Native-unicycle PPO Stage E

## Experiment

Stage E holds the crowd at five pedestrians and samples each episode from two compositions with equal probability. One has five moving pedestrians. The other has three moving and two standing near the direct path to the goal. Moving pedestrians independently ignore the robot with probability 0.5. The robot, observations, predictor, reward, and recurrent PPO architecture follow the corrected Waffle setup.

The fixed two-standing control and the Stage E run both started from `Dstat_s2`. It led the three static checkpoints on mean success across the two fixed validation scenarios. On seeds 0–47, `Dstat_s1`, `Dstat_s2`, and `Dstat_s3` scored 47.9%, 64.6%, and 31.3% in the moving-only crowd and 77.1%, 77.1%, and 60.4% in the two-standing crowd.

All runs used seed 11, 16 environments, 30 steps per rollout, 5 PPO epochs, 2 minibatches, a learning rate of 4e-5, and return normalization. `--init` loaded the full policy state dictionary with strict shape checks. Adam, rollout state, and the running return statistics started fresh. Checkpoint selection used pooled success over 48 validation episodes per composition.

The clearance pilot adds a bounded cost when a visible pedestrian is predicted to approach the robot's current unicycle arc inside the existing discomfort margin. It uses the executed linear and angular velocities and the constant-velocity predictions already in the simulator. A fourth pilot samples empty episodes with probability 0.25 while retaining the five-slot observation shape. Both pilots ran for 12,480 steps, matching the first Stage E validation point. Longer training requires an increase in both moving-only and pooled validation success, with at most one extra failure in the 48 two-standing episodes.

## Held-out results

Each cell gives success and collision percentages on the same 200 initial episode seeds, 1000–1199. The DWA and earlier `Dmixrn_s2` rows use the matching seeds from the archived evaluations. The incumbent and clearance pilot used CPU inference and the other fresh policies used CUDA. The in-process simulator uses shared NumPy state for pedestrian goal changes after reset, so the initial seeds are paired and subsequent pedestrian random draws can differ as rollout lengths diverge.

| Policy | Mixed, five moving | Mixed, two standing | Five non-yielding | Empty |
|---|---:|---:|---:|---:|
| DWA | 70.5 / 29.5 | 18.5 / 30.5 | 45.5 / 54.5 | 100 / 0 |
| Empty-arena reference, `A_corr_s2` | — | — | — | 100 / 0 |
| Earlier moving-only PPO, `Dmixrn_s2` | 62.0 / 38.0 | 47.5 / 52.5 | 28.5 / 71.5 | — |
| Incumbent, `Dstat_s2` | 62.5 / 37.5 | 66.0 / 34.0 | 45.5 / 54.5 | 0 / 0 |
| Stage E, best at 12,480 steps | 63.5 / 36.5 | 75.0 / 24.5 | 35.0 / 65.0 | 0 / 0 |
| Fixed two-standing control | 61.5 / 38.5 | 74.0 / 25.5 | — | — |
| Stage E with clearance shaping | 63.5 / 36.5 | 60.5 / 39.5 | — | — |
| Stage E with 25% empty replay | 62.0 / 37.5 | 70.5 / 29.0 | 38.5 / 61.0 | 100 / 0 |

Stage E gained 18 successes on the two-standing test and two on the moving-only test, compared with the incumbent. It lost 21 successes on the non-yielding test. The control gained 16 successes on the two-standing test, so the experiment gives limited evidence for a benefit specific to composition sampling. DWA timed out on 51% of the two-standing episodes. The incumbent and Stage E both timed out on 100% of empty episodes.

On validation, the incumbent averaged 70.8% across moving and two-standing episodes. The best Stage E checkpoint reached 68.8%, the control reached 63.5%, clearance shaping reached 59.4%, and empty replay reached 65.6%. Stage E finished at 61.5% after 24,000 steps. None met the crowd validation criteria for a longer run. The strongest static result came from `unicycle_runs/takeover_20261130_retry_E_s11/checkpoints/best_val.pt` at 12,480 steps.

`Dstat_s2`, Stage E, and the older `Dmixrn_s2` checkpoint also timed out on all 40 episodes each with five parked slots. The empty-arena reference reached all 200 goals. This check isolates the loss of goal-reaching from the change in observation capacity between the Stage A and D defaults.

Empty replay reached 48 of 48 validation goals with five parked slots and 200 of 200 held-out goals under the standard Stage A protocol. It gained 4.5 percentage points in two-standing success over the incumbent, gave up 0.5 point in the moving-only scenario, and gave up 7 points with all non-yielding pedestrians. The replay checkpoint is the best new choice when the same policy must handle empty and crowded scenes. It is stored at `unicycle_runs/takeover_20261130_empty_replay_s11/checkpoints/best_val.pt`. The incumbent remains strongest among these PPO policies for all non-yielding pedestrians. The results cover one fine-tuning seed in simulation.

## Collision diagnosis

In a fresh moving-only Stage D evaluation of `Dstat_s2`, all 75 collisions were with robot-unaware pedestrians. The pedestrian contributed more closing speed in 72 of 75 contacts. Median executed robot speed at impact was 0.113 m/s. No collision included a step below 0.03 m/s and at or above 0.5 rad/s within the last second. Stage E also had zero stop-and-spin contacts by this threshold. These measurements concern the last second, while the earlier Stage C report describes a different model and setting. In the logged training batches, roughly 99% of raw linear actions exceeded the normalized clip bounds. For one verified empty-arena trajectory, the incumbent commanded raw linear increments around 8 and drove away from the goal.

## Reproduce

```powershell
$py = 'C:/Users/Suyash/RL_project/venvs/crowdnav/Scripts/python.exe'
$init = 'trained_models/unicycle_waffle/Dstat_s2/checkpoints/best_val.pt'
& $py scripts/unicycle/train.py --stage E --seed 11 --steps 24000 --paired-val --normalize-returns --eval-interval 25 --init $init --out unicycle_runs/E_reproduction
& $py scripts/unicycle/train.py --stage E --set unicycle.moving_only_prob=0 --seed 11 --steps 24000 --paired-val --normalize-returns --eval-interval 25 --init $init --out unicycle_runs/control_reproduction
& $py scripts/unicycle/train.py --stage E --set unicycle.future_clearance_weight=0.5 --seed 11 --steps 12480 --paired-val --normalize-returns --eval-interval 25 --init $init --out unicycle_runs/clearance_reproduction
& $py scripts/unicycle/train.py --stage E --set unicycle.empty_episode_prob=0.25 --seed 11 --steps 12480 --paired-val --normalize-returns --eval-interval 25 --init $init --out unicycle_runs/replay_reproduction
& $py scripts/unicycle/evaluate.py --run unicycle_runs/E_reproduction --stage D --scenario mixed_awareness --set unicycle.static_human_frac=0 --set unicycle.moving_only_prob=0 --episodes 200 --num-envs 20 --out unicycle_results/E_moving_reproduction.json
& $py scripts/unicycle/plot_paired_validation.py unicycle_runs/E_reproduction unicycle_runs/control_reproduction unicycle_runs/clearance_reproduction unicycle_runs/replay_reproduction --initial 0.6458333333333334 0.7708333333333334 --out unicycle_results/E_validation_reproduction.png
& $py -m unittest tests.test_unicycle_dynamics tests.test_unicycle_env tests.test_unicycle_learning
```

For the two-standing evaluation, set `unicycle.static_human_frac=0.4`. For the non-yielding evaluation, use `--scenario oblivious_humans` and a static fraction of zero. For empty-arena evaluation, use `--stage A --scenario nominal` and set the static fraction to zero. For fixed-composition evaluation of a replay run, also set `unicycle.empty_episode_prob=0`. The test runs use deterministic actions and seeds 1000–1199.

The local evaluation JSON and validation plot are under `unicycle_results/takeover_20261130/`. The native-unicycle suite passed 44 tests. Full discovery ran 97 tests with the five errors recorded in the earlier report. Four require SciPy and one uses Linux CPU affinity on Windows.
