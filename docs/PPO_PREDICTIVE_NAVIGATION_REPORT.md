# Predictive and risk-aware unicycle navigation

The reference is the PPO checkpoint at `unicycle_runs/takeover_20261130_empty_replay_s11/checkpoints/best_val.pt` with the original two-second DWA shield from `ba490ef`. This round keeps both available and adds opt-in predictive controllers. Simulator geometry, goals, collision thresholds, and pedestrian policies follow the earlier protocol.

## Collision audit

The original shield checks a constant feasible command, then samples four forward-speed and nine yaw-rate targets. Each candidate is projected through the native actuator, including lag and queued commands. Only its decision and observed tracks are used by the controller. The audit logs the recorder's realized robot motion separately and replays the final four seconds of the original shield's failed validation episodes.

On the 18 non-yielding failures, 18/18 recorded states roughly four seconds before contact still had a clear sampled forecast. This dropped to 11/18 at two seconds, 7/18 at one second and 2/18 on the final control tick. In mixed moving crowds the corresponding counts were 11/11, 7/11, 3/11 and 0/11. Timing is based on end-of-tick simulator contact. The median first intervention was 3.38 s before non-yielding contact and 2.50 s before mixed contact. An early intervention can concern a different encounter in the same episode.

At two seconds before contact, the expanded bank found an additional forecast-clear path in one non-yielding failure and one mixed failure over the same constant-target bank. At the final tick, expanding the search and removing lag in the replay added no clear paths in those two groups. The replay found no tick in those moving-crowd validation failure windows where the robot moved below 0.03 m/s and the bank offered a forecast-clear first command above 0.03 m/s. One of nine two-standing failures had such a tick. Planner-only also timed out in many stationary-obstacle episodes.

Replaying the executed command reconstructed the next robot position to within about 0.11 micrometres at p95 on the moving panels. Treating the command as an immediately achieved twist instead missed the next position by about 22–27 mm at p95. The lag and action conversion matter physically. The existing simulator shield already models them, and the remaining failures cannot be attributed to the ideal-twist error.

In 10/18 final-tick non-yielding states, an observed constant-velocity track covered the entire optimistic `0.22t` robot reach disk at some future time even using the smallest configured pedestrian radius, 0.25 m. This is a sufficient local obstruction under that forecast and assumes an omnidirectional robot with immediate full speed. The same small-radius test found zero such states two seconds before those failures.

The independent audit of 60 fresh non-yielding failures confirmed the timing pattern. Forecast-clear samples fell from 36/60 at two seconds to 2/60 on the final tick. Small-radius reach-disk obstructions rose from 0/60 to 37/60. In 3/60 final ticks, the observed tracks predicted the actual executed motion would clear the next 0.25 s, but contact occurred. In 4/60 failure windows it also recorded a stopped tick with a forecast-clear moving alternative. These are local forecasts. A finite sampled bank and non-interactive pedestrian forecasts cannot establish whole-episode infeasibility.

## Predictive controller and ablations

The optional controller samples 36 constant targets and up to 60 turn, yield, straight and counter-turn templates. It enforces the per-tick forward command ramp and projects every candidate through the Waffle model at 0.05 s spacing with vectorized wheel and arc propagation. Clearance checks cover closest approach within each segment. The score combines terminal goal progress and heading, first-command smoothness, difference from PPO, and near-clearance cost. The margin grows at 0.035 m/s for moving tracks. When no candidate meets the margin, contact timing and physical clearance take precedence. The VO variant adds a terminal one-second relative-velocity risk cost. It uses a constant-velocity pedestrian forecast, without assuming the pedestrian will reciprocate.

These are small adaptations of the heading guidance in [DRL-VO](https://arxiv.org/abs/2301.06512) and its [project repository](https://github.com/TempleRAIL/drl_vo_nav), the learned and model-based separation in [DR-MPC](https://arxiv.org/abs/2410.10646), and the forecast-based avoidance of freezing zones in [Frozone](https://arxiv.org/abs/2003.05395). The separate attention ablation adds a bounded closing-velocity and closest-approach prior to the existing attention logits, inspired by [risk-aware interaction features](https://www.mdpi.com/2079-9292/12/23/4744).

Validation uses seeds 0–35 and 12 lanes. Counts are successes out of 36 per scenario.

| Controller | Two standing | Mixed moving | Non-yielding | Total / 108 |
|---|---:|---:|---:|---:|
| Original shield, 2 s | 26 | 22 | 18 | 66 |
| Predictive sequences, 1.25 s | 23 | 23 | 9 | 55 |
| Predictive sequences, 2.5 s | 26 | 24 | 14 | 64 |
| Predictive sequences, 3.75 s | 28 | 26 | 10 | 64 |
| Constant targets with ramp, 2.5 s | 26 | 28 | 16 | 70 |
| Sequences + VO, 2.5 s | 26 | 27 | 15 | 68 |
| Planner-only, 2.5 s | 11 | 27 | 16 | 54 |

The constant-target variant led pooled validation. Sequences plus VO led the multi-command variants and was carried to the fresh panel as the sequence comparison. Planner-only substitutes a goal controller for PPO and uses the same predictive model without the safe-PPO pass-through.

## Fresh evaluation

Fresh seeds are 1800–1919. Confidence intervals use matched 12-seed blocks, with 10,000 bootstrap resamples. Block intervals are approximate because vector lanes share the simulator RNG after reset. The clean panel is separate from validation and the earlier 1000–1499 panels. The noise and delay comparison uses the first 48 of these fresh seeds.

Each cell below gives successes, collisions and timeouts out of 120.

| Controller | Empty | Two standing | Mixed moving | Non-yielding |
|---|---|---|---|---|
| PPO | 120 / 0 / 0 | 86 / 33 / 1 | 81 / 39 / 0 | 49 / 70 / 1 |
| PPO + original shield | 120 / 0 / 0 | 94 / 21 / 5 | 94 / 25 / 1 | 60 / 60 / 0 |
| PPO + ramped constant targets | 120 / 0 / 0 | 90 / 29 / 1 | 93 / 24 / 3 | 59 / 60 / 1 |
| PPO + sequences and VO | 120 / 0 / 0 | 94 / 25 / 1 | 88 / 32 / 0 | 57 / 61 / 2 |
| Planner-only | 120 / 0 / 0 | 30 / 22 / 68 | 94 / 26 / 0 | 69 / 51 / 0 |
| Standalone DWA | 120 / 0 / 0 | 19 / 36 / 65 | 83 / 37 / 0 | 54 / 66 / 0 |

Paired success differences against the original shield in percentage points.

| Variant | Two standing | Mixed moving | Non-yielding |
|---|---:|---:|---:|
| Ramped constant targets | −3.3 [−15.0, +9.2] | −0.8 [−9.2, +8.3] | −0.8 [−11.7, +9.2] |
| Sequences and VO | 0.0 [−10.8, +13.3] | −5.0 [−12.5, +2.5] | −2.5 [−13.3, +9.2] |
| Planner-only | −53.3 [−61.7, −43.3] | 0.0 [−9.2, +8.3] | +7.5 [−2.5, +16.7] |

The original shield's success estimates were 100%, 78.3%, 78.3%, and 50.0%, with Wilson intervals of 96.9–100%, 70.1–84.8%, 70.1–84.8%, and 41.2–58.8%. The differences from the earlier 400-seed estimates reflect a different panel. Planner-only reached 57.5% against non-yielding pedestrians but timed out in 56.7% of two-standing episodes. PPO contributes substantially in the standing scenario. The VO terminal penalty gained four successes across the three validation settings versus the same 2.5 s sequence search without that penalty. Its held-out results did not justify replacing the original shield.

### Sensor stress and timing

Each cell gives successes, collisions and timeouts out of 48. Perturbations were separate.

| Stress and controller | Two standing | Mixed moving | Non-yielding |
|---|---|---|---|
| 0.10 m noise, original | 39 / 9 / 0 | 34 / 12 / 2 | 24 / 24 / 0 |
| 0.10 m noise, constant targets | 40 / 8 / 0 | 36 / 10 / 2 | 25 / 21 / 2 |
| 0.10 m noise, sequences + VO | 38 / 10 / 0 | 38 / 10 / 0 | 19 / 28 / 1 |
| 0.25 s delay, original | 39 / 9 / 0 | 36 / 11 / 1 | 26 / 22 / 0 |
| 0.25 s delay, constant targets | 38 / 9 / 1 | 33 / 15 / 0 | 26 / 21 / 1 |
| 0.25 s delay, sequences + VO | 40 / 6 / 2 | 36 / 12 / 0 | 20 / 26 / 2 |

The constant-target variant was competitive with noisy tracks but did not sustain a clear advantage across clean and delayed panels. No time-series noise correlation, missing track identities, or stale odometry was modeled. The clean crowd CPU planner p95 ranged from 0.45–4.08 ms for the original shield, 1.30–1.39 ms for constant targets, 2.02–4.50 ms for sequences plus VO, and 2.07–2.64 ms for planner-only. The observed stress-test p95 stayed below 8 ms, versus the 250 ms control period. These are per-call planning measurements under concurrent local evaluation.

### Adaptive planning follow-up

The planner-only ablation suggested a useful dynamic-crowd behavior and a strong standing-obstacle regression. A follow-up variant uses goal-led predictive planning when observed moving tracks are within 3 m and no standing track is within that radius. The original PPO safety shield handles nearby standing tracks. The heuristic observes track motion only, so it does not know simulator scenario labels or pedestrian awareness. It scored 23, 30 and 18 validation successes in the two-standing, mixed and non-yielding settings.

An independent transfer split uses seeds 1600–1671. Each outcome cell gives successes, collisions and timeouts out of 72.

| Scenario | Original shield | Adaptive | Paired success delta, pp [95%] |
|---|---|---|---:|
| Empty | 72 / 0 / 0 | 72 / 0 / 0 | 0.0 [0.0, 0.0] |
| Two standing | 61 / 11 / 0 | 58 / 12 / 2 | −4.2 [−6.9, −1.4] |
| Mixed moving | 56 / 14 / 2 | 51 / 21 / 0 | −6.9 [−16.7, +2.8] |
| Non-yielding | 32 / 39 / 1 | 44 / 28 / 0 | +16.7 [+4.2, +29.2] |

Adaptive planning cleared the 60% non-yielding point target on this panel with 61.1% success and a 49.6–71.5% Wilson interval. It changed 92.1% of non-yielding PPO proposals and had a 6.56 ms planner p95. It missed the other crowd targets in the same comparison. The best all-around configuration remains the incumbent checkpoint with the original `--shield`. The adaptive mode stays an opt-in research variant.

On the first 48 transfer seeds, both controllers reached 23/48 with 0.10 m position noise. With one-tick delay, adaptive planning reached 30/48 compared with 24/48 for the original shield (+12.5 pp, 95% paired interval −4.2 to +31.3). The clean gain disappeared under position noise, and the delayed comparison remains imprecise. Both perturbation panels had zero timeouts.

## Learned-policy experiment

The 2.5 s constant-target teacher beat bare PPO by 10.0 points in fresh mixed crowds (95% paired interval +4.2 to +15.8), and by 8.3 points with non-yielding pedestrians (+0.8 to +15.0). This justified a single selective DAgger pilot. Training inputs were observed PPO roll-in states on separate 500,000-series simulator seeds. The collector kept proposed, teacher and executed controls separate and executed about a quarter of corrections during collection. It used unmodified PPO targets on static anchors. The pilot archive saved proposals and labels, and the revised collector also persists the executed controls. The small residual learns from closing velocity, time to closest approach, clearance and a collision-course indicator. It is gated off with no moving threat. The original PPO was frozen. No shielded action was treated as a PPO sample or assigned an on-policy log probability.

The pilot saved 950 observations and 271 corrections under `unicycle_runs/predict_20261130_selective_s31`. On 36 validation episodes per scenario the unshielded student scored 36, 20, 19 and 8 successes in empty, static, mixed and non-yielding scenarios, compared with 36, 19, 27 and 7 from the reference PPO. The separate analytic attention bias scored 36, 19, 19 and 6. The student with the original shield scored 36, 24, 27 and 14, trading away standing and non-yielding successes for mixed successes relative to the shield alone. The learned residual fell by eight unshielded mixed successes. It did not qualify for a three-seed replication, longer training, or a reward-shaping experiment. The residual checkpoint and labeled data are experimental artifacts.

## Reproduction and limits

Run from the repository root. Use a new tag to keep all earlier results. A repeat of an existing tag resumes missing scenario JSONs and retains earlier console logs.

```powershell
$py = 'C:/Users/Suyash/RL_project/venvs/crowdnav/Scripts/python.exe'
& $py scripts/unicycle/predictive_bench.py shield --tag predict_repro_audit --episodes 36 --scenes static mixed oblivious --audit
& $py scripts/unicycle/predictive_audit.py unicycle_results/predict_repro_audit/oblivious.json
& $py scripts/unicycle/predictive_bench.py mpc --tag predict_repro_val_125 --episodes 36 --horizon 1.25 --scenes static mixed oblivious
& $py scripts/unicycle/predictive_bench.py hold --tag predict_repro_val_hold --episodes 36 --horizon 2.5 --scenes static mixed oblivious
& $py scripts/unicycle/predictive_bench.py shield --tag predict_repro_old --phase test --seed-offset 800 --episodes 120
& $py scripts/unicycle/predictive_bench.py vo --tag predict_repro_vo --phase test --seed-offset 800 --episodes 120 --horizon 2.5
& $py scripts/unicycle/predictive_summary.py unicycle_results/predict_repro_old unicycle_results/predict_repro_vo
& $py scripts/unicycle/predictive_bench.py adaptive --tag predict_repro_transfer --phase test --seed-offset 600 --episodes 72 --horizon 2.5
& $py scripts/unicycle/predictive_distill.py --out unicycle_runs/predict_repro_student --seed 31
& $py scripts/unicycle/predictive_bench.py ppo --tag predict_repro_student_val --episodes 36 --risk-residual unicycle_runs/predict_repro_student/risk_residual.pt
& $py -m unittest tests.test_unicycle_predictive tests.test_unicycle_deployment tests.test_unicycle_shield tests.test_unicycle_dynamics tests.test_unicycle_env tests.test_unicycle_learning
```

For robustness add `--noise 0.1` or `--delay 1` and use 48 episodes. Noise is zero-mean independent Gaussian position noise in each axis at each tick, held across a track's forecast samples so it does not manufacture velocity. Delay is one 0.25 s tick, with stale tracks transformed to the current robot-relative origin. These are observation stress tests with unchanged pedestrian dynamics and exact simulated robot state. Both the candidate and the underlying PPO receive the perturbed observations. Measured CPU planning latency does not include tracking or sensor transport. No shared server or physical robot was used.

The predictive implementation is in `232a7f9` on `unicycle-ppo-fix`. Raw panels and console logs are under `unicycle_results/predict_20261130_*`. The `predict_20261130_summary` directory holds paired estimates and the fresh contact-tick audit. All 60 native-unicycle tests passed. Full discovery ran 113 tests and reproduced five existing SciPy and Windows CPU-affinity errors.
