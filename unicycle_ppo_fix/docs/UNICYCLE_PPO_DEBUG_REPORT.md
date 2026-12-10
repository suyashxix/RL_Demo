# Native-unicycle PPO for TurtleBot3 Waffle Pi — debugging report

Branch `unicycle-ppo-fix` (git worktree `.claude/worktrees/ucf`, based on `main` @ d9789f4). Nothing is committed
or pushed. Every number below was produced by code in this branch on the laptop (RTX 4060 Laptop GPU,
torch 2.5.1+cu121, Python 3.12 venv with gym 0.26.2 and a locally compiled Python-RVO2). The commands in §8
regenerate every table and figure. No server logs or checkpoints from the teammate's run were available, so
"previous" means the committed `kinematics='unicycle'` code path, re-run here under the same protocol.

## Summary

* **Why it failed.** The committed native-unicycle path could not be learned. It simulates a TurtleBot2 whose wheel
  deadband makes in-place turning impossible (0.00 rad/s) and costs 30 % of the speed. It clips actions to
  ±0.06 rad / step and [−0.1, 0.087] m/s while the Gaussian policy starts at std 1, giving bang-bang control
  with a frozen log-std. It changes the actuator filter only at test time, samples goals up to 14 m away so that
  only 38 % are reachable in 49 s, and leaks the velocity command across resets. Retrained here for 3 × 1M steps,
  the committed path reaches **0.1 %** success; in an *empty* arena with Waffle dynamics its policy reaches
  **0.3 %** and drives in 0.65 m circles.
* **Fixed.** A Waffle Pi wheel model (firmware per-wheel limit, measured latency/lag, exact integration), a scaled
  (Δv, Δθ) action space, reward and termination after the motion, command reset, robot-frame graph inputs, feasible
  episodes, and pedestrian attributes from the user's LiDAR walk-by capture (median 0.54 m/s). 41 regression tests.
* **Result.** Stage A (turn to and reach goals): **100 % success, 0 collisions** on 1,500 held-out episodes (3 seeds),
  learned in 10–20k steps. With pedestrians, PPO keeps goal-reaching through the curriculum. Without the curriculum,
  stage D gets 2.6 %. In crowds it matches a pedestrian-ignoring goal-directed controller but stays below a DWA planner
  (mixed-awareness stage D: **57 %** vs goal-P 57 %, DWA 67 %, previous path 0.4 %). **The moving-crowd stages have
  not converged.** Where collisions are avoidable it does learn avoidance. Adding standing pedestrians as a single
  factor for 300k steps raises static-obstacle success from 34 % to **66 %** (goal-P 28 %, DWA 18 %), with no loss in
  the nominal crowd.
* **Found along the way.** (a) The upstream assumption that pedestrians never see the robot makes collisions
  unavoidable for a 0.22 m/s robot: a *stationary* robot is hit in 88 % of 5-pedestrian episodes. A mixed
  "50 % aware" crowd is used as the realistic protocol. (b) Unnormalised returns make every PPO update 60–300×
  gradient-clipped once pedestrians appear. Return normalisation fixes the resulting drift toward a freezing robot,
  but does not lift the plateau. (c) GST vs constant-velocity prediction makes no significant difference
  (58 % vs 57 %).

## 1. Why native-unicycle PPO failed

Each bug was found by inspecting the code and then measured on the unmodified environment
(`scripts/unicycle/diagnose_previous.py` → `unicycle_results/diagnose_previous.json`). Where possible, its effect on
learning is isolated by reverting it alone in the corrected setup (§4). The causes are listed in order of impact.

| # | Defect in the committed unicycle path | Evidence (measured) | Effect on learning |
|---|---|---|---|
| 1 | **Wrong robot model.** `CrowdSim.smooth_action` still models a TurtleBot2: 0.035 m wheels, 0.23 m track, ±17.5 rad/s wheel clip, a ~1.8 rad/s per-wheel *deadband* (`left - N(1.8, 0.15)`). The Waffle Pi (0.033 m, 0.287 m track, 0.267 m/s per-wheel limit) is not modelled anywhere on this path. | In-place turn: **0.00 rad/s** for the largest command the policy can issue. Commanding Δv=+0.05 leaves the robot stationary. At v_pref=0.22 the robot drives at **0.155 m/s** (−30 %). At the default v_pref=1 both wheels saturate, so turning while driving yields **0.006 rad/s** (89 m turn radius). | The robot cannot rotate toward a goal behind it and cannot make small corrections. Large parts of the action space have no effect. |
| 2 | **Turning limit and action scale.** `SRNN.clip_action` clips Δv to [−0.1, 0.087] m/s and Δθ to ±0.06 rad per 0.25 s step (= 0.24 rad/s). The Gaussian policy starts at std 1.0 in those *physical* units. | 95 % of initial Δθ samples and 93 % of Δv samples are clipped. ∂E[executed]/∂mean is only 0.05 for turning. After 1M steps (3 seeds) the legacy runs' log-std is still −0.01 to −0.04. Its deterministic Δv sits at the +0.087 bound (always full speed), and one seed's Δθ sits at +0.06 (it drives circles, 0.65 m net displacement per episode). | Bang-bang control with nearly no gradient on the action mean. The deterministic test policy (the mean) differs from the stochastic behaviour PPO learned from. A 90° turn takes 6.5 s, so a pedestrian at 0.5–0.8 m/s cannot be dodged. |
| 3 | **Test-only actuator filter.** `smooth_action` low-pass filters the wheels (β=0.1) only when `phase == 'test'`. Training uses `phase='train'`. | Time to 90 % speed: 0.5 s in training vs **6 s** in testing. Yaw rate while driving: 0.23 vs 0.15 rad/s. | The evaluated dynamics are not the trained dynamics, which also explains why zero-shot transfer and test results disagree. |
| 4 | **Infeasible episodes.** The legacy unicycle reset puts the robot on the 6 m circle and the goal anywhere in a 12×12 m box (≥4 m away): mean 8.2 m, p90 11.4 m, max 14.1 m. Timeout fires at 49 s. | Lower bound on travel time (turn, then drive): only **37.7 %** of episodes are reachable at the legacy 0.155 m/s, and 88 % even for an ideal 0.22 m/s Waffle Pi. | Most episodes end in Timeout whatever the policy does. The return is dominated by unreachable goals. |
| 5 | **Velocity command survives reset.** `self.desiredVelocity` (the Δv integrator) is never reset on this path. | After a reset the integrator still holds 0.22 m/s while the observation says speed 0. The first step with a zero action moves 0.17 m/s. | Episodes start in an unobserved state. The robot starts moving toward the new episode's pedestrians before acting. |
| 6 | **Reward and termination one step late.** `calc_reward` runs *before* `robot.step`. | The robot is inside the goal radius after step 13, but `done`/ReachGoal arrives at step 14. Collisions behave the same way (the robot overlaps a pedestrian for one step). | Delayed credit, and penetration before termination. Holonomic training tolerated it, but it adds noise. |
| 7 | **World-frame robot observation.** The robot node is `[px, py, r, gx, gy, v_pref, θ]` plus world (vx, vy). θ wraps at 2π, and human edges are world-frame offsets. | Stage-A ablation (§4.1): with everything else corrected, world-frame inputs reach 49.9 % held-out success after 150k steps (never ≥ 95 % in validation), against 100 % within 10–20k steps for robot-frame inputs. | A holonomic robot does not need its heading, but a unicycle must learn rotations of every input from raw angles. |
| 8 | **Pedestrian settings silently ignored or unrealistic.** With `randomize_attributes=True`, `humans.v_pref` is overwritten by a hard-coded U(0.5, 1.5) and radius U(0.3, 0.5). The unicycle branch adds one-sided spawn noise (+[0, 2] m). The robot is invisible to pedestrians. | Setting `humans.v_pref=0.5` in the config has no effect. ORCA walks at min(1, v_pref) = 0.5–1.0 m/s. The walk-by LiDAR capture gives 0.44–0.96 m/s (median 0.54 m/s, 7 tracks). | Pedestrians are faster than intended and up to 1.0 m wide, against a robot that can neither turn in place nor exceed 0.155 m/s. |
| 9 | **Holonomic weights load silently.** The legacy unicycle network has exactly the holonomic tensor shapes. | `load_state_dict(holonomic_41665.pt, strict=True)` succeeds (test `test_holonomic_checkpoint_compatibility`). | Reusing holonomic weights would initialise an action head that outputs (vx, vy) as (Δv, Δθ) without any error. |
| 10 | Minor: GST history is not cleared per environment on episode end (the legacy deque). The predicted-collision penalty is added to terminal transitions using the *next* episode's first observation. Evaluation path length includes the jump to the reset position. Bool `Box` spaces with infinite bounds break gym ≥ 0.26. Released GST weights do not load under NumPy 2 with torch < 2.6. | Code inspection and tests. | Small biases. The last two are environment compatibility issues. |

The straight-line bug the user mentioned (R=0 for |Δθ|<1e-4 → zero displacement) is already fixed on `main`:
`Agent.compute_position` uses the exact `sinc` chord. A regression test now covers it
(`test_agent_compute_position_straight`).

## 2. What was changed (branch `unicycle-ppo-fix`)

The holonomic path and the legacy unicycle path behave exactly as before; everything new is switched on by
`config.unicycle.model == 'waffle'` (`crowd_nav/configs/config_unicycle.py`). Regression tests:
`tests/test_unicycle_dynamics.py` (17), `tests/test_unicycle_env.py` (16), `tests/test_unicycle_learning.py` (8).

| Fix | Where | Justification | Test |
|---|---|---|---|
| Waffle Pi drive model: per-wheel 0.2667 m/s firmware clip, 0.287 m track, 0.10 s latency, 0.15 s first-order lag, exact arc integration in 0.05 s substeps; replaces TurtleBot2 `smooth_action` (no deadband, no phase-dependent filter) | `crowd_sim/envs/utils/waffle_actuator.py`, `CrowdSimVarNum.step_waffle_unicycle` | OpenCR firmware constrains each wheel; 0.1 s + 0.15 s reproduces the on-robot 0.6 s pulse tests (model 59 %, robot 55-63 % of ideal distance) | `WaffleActuatorTests` (in-place turn, steady speed, wheel clip, latency/lag, pulse, reset) |
| Normalised action space: a ∈ [−1,1]² → Δv = a₀·0.11 m/s, Δθ = a₁·ω_max·dt (ω_max 1.82 rad/s), forward-only v ≤ 0.22 m/s; same (Δv, Δθ) semantics, physically scaled | `UnicycleCommand` | unit-std Gaussian matches the clip box (68 % inside vs 4.8 %); 1.82 rad/s is the Waffle Pi limit | `CommandMapping` |
| Command integrator, wheel state and latency queue reset every episode | `CrowdSimVarNum.reset` | the next episode must start from rest, as observed | `test_reset_clears_command_and_wheels` |
| Reward, collision and goal evaluated after the motion; predicted-collision penalty from the new observation and not on terminal steps | `step_waffle_unicycle`, `CrowdSimPred.future_penalty`, `VecPretextNormalize` | terminal reward belongs to the transition that caused it | `test_goal_terminates_on_arrival_step`, `test_collision_terminates_on_contact_step`, `GSTWrapper` |
| Observation: robot node + [v_cmd, ω_cmd, ω_actual]; network option `--robot-frame-obs` rotates goal, robot velocity and all current/predicted pedestrian positions into the heading frame (padded slots untouched); attention graph, GRU and PPO unchanged | `selfAttn_srnn_temp_node.robot_frame_features` | heading-invariant inputs for a non-holonomic robot; integrator state observable | `RobotFrameFeatures`, `test_observation_layout` |
| Feasible episodes: start on a 3 m circle, goal 2-6 m away (≤ 27 s at 0.22 m/s), 50 s limit, pedestrians cross a 4 m circle with symmetric spawn noise and 1 m clearance; config validation rejects infeasible settings | `generate_waffle_episode`, `UnicycleConfig.validate` | every episode solvable in time | `test_start_goal_feasible` |
| Pedestrian attributes honoured (`humans.v_pref_range` 0.3-0.8 m/s from the walk-by capture, radius 0.25-0.35 m); optional static pedestrians/obstacles; optional per-pedestrian robot awareness | `Agent.sample_random_attributes`, `generate_static_human`, `get_human_actions` | measured speeds 0.44-0.96 m/s (median 0.54) | `test_human_attribute_ranges_are_used`, `test_static_obstacles_do_not_move`, `PedestrianAwareness` |
| Robot-visible crashes fixed in const-vel and ground-truth predictors | `calc_human_future_traj` | both crashed for `robot.visible=True` | `test_visible_robot_const_vel_predictor` |
| GST ring history cleared per finished env | `VecPretextNormalize` | predictions must not mix two episodes | `GSTWrapper` |
| Proper time-limit handling: Timeout marked `bad_transition`, advantage of the truncated step zeroed | `scripts/unicycle/vec.py`, `RolloutStorage` (existing branch) | time is not observed; timeouts are truncation, not failure | `test_timeout_is_truncation`, `test_proper_time_limit_zeroes_truncated_advantage` |
| PPO instrumentation (clip fraction, pre-clip grad norm; trainer logs explained variance, KL, entropy, log-std, action saturation, executed v/ω, success/collision/timeout) | `rl/ppo/ppo.py`, `scripts/unicycle/train.py` | diagnose instead of guessing | `test_ppo_update_diagnostics` |
| Compatibility: bool mask spaces with finite bounds (gym ≥ 0.26); restricted GST checkpoint loading under NumPy 2 + torch < 2.6 | env `set_robot`, `waffle_pi/checkpoints.py` | local reproduction | GST tests |

## 3. Training configuration (realistic Waffle Pi) and curriculum

`UnicycleConfig(args, stage, overrides)` in `crowd_nav/configs/config_unicycle.py`. Every run writes its full
resolved config, CLI and git-independent settings to `unicycle_runs/<run>/run.json`.

* **Robot.** Radius 0.25 m. v ∈ [0, 0.22] m/s, ω ∈ [−1.82, 1.82] rad/s commanded, then the per-wheel 0.2667 m/s limit.
  Δv ≤ 0.11 m/s per 0.25 s step. 0.10 s latency, 0.15 s lag, 0.05 s integration substeps. 360° perception of
  pedestrians up to 4 m (centre-to-surface gap).
* **Observation.** Robot node [px, py, r, gx, gy, v_pref, θ, v_cmd, ω_cmd, ω_actual] plus world velocity. The
  network converts these to robot-frame features (goal vector, distance, heading error as cos/sin, forward and
  lateral speed, commands) and rotates pedestrian current and 5 predicted positions (0.25-1.25 s) into the heading
  frame. The predictor is constant-velocity (`CrowdSimPred-v0`), or GST (`CrowdSimPredRealGST-v0`, ring history
  cleared per episode).
* **Episodes.** Start on a 3 m circle with random heading; goal 2-6 m away inside a 6×6 m box; goal radius 0.3 m;
  50 s limit (timeout at 49 s, treated as truncation).
* **Pedestrians.** ORCA, v_pref U(0.3, 0.8) m/s, radius U(0.25, 0.35) m, crossing a 4 m circle, random goal changes
  (upstream). **Awareness** (`robot.visible`, `unicycle.unaware_frac`): *oblivious* = upstream (nobody yields);
  *mixed* = each pedestrian independently aware of the robot with p = 0.5. *Mixed* is the main realistic setting.
* **Reward.** +10 goal, −20 collision, 3·(progress in m), discomfort −10·(0.25 − gap)·dt inside 0.25 m,
  predicted-collision penalty −20/2^(k+1) for overlapping the constant-velocity/GST prediction k steps ahead,
  spin −1·Δθ². There is no reward for stopping or spinning, and moving away is penalised (test
  `test_no_reward_for_stopping_or_spinning`).
* **PPO.** Upstream values: 16 envs × 30 steps, 2 minibatches, 5 epochs, clip 0.2, lr 4e-5, γ 0.99, λ 0.95,
  max-grad-norm 0.5, entropy 0. The only PPO change in the final configuration is `--normalize-returns` (§4.4).
* **Curriculum.** One factor (pedestrians) changes per stage. Each stage initialises from the previous stage's
  best-validation checkpoint. Validation uses seeds 0-47 (model selection); test uses seeds 1000-1499 (never
  seen in training, which uses seeds ≥ 3000).

| Stage | Pedestrians | Steps | Pass criterion (held-out, 500 episodes/seed) |
|---|---|---|---|
| A | none (1 parked far outside sensing) | 150k | ≥ 95 % success and 0 collisions, all seeds |
| B | 1 moving | 300k | at least goal-P (pedestrian-ignoring) success |
| C | 3 moving | 500k | at least goal-P; aim: DWA |
| D | 5 moving | 1M planned; 0.4-0.5M run (§6) | at least goal-P; aim: DWA. Unseen-scenario generalisation reported |

## 4. Results (all held-out: test seeds 1000-1499, deterministic policy, best-validation checkpoint, 500 episodes per seed)

Values are percentages: mean over seeds (min-max). "Ped.-induced" counts collisions in which the pedestrian's
closing speed exceeded the robot's. Full tables: `unicycle_results/table_*.md`.

### 4.1 Stage A: turning to and reaching goals (no pedestrians)

![legacy vs Waffle dynamics](unicycle_figures/dynamics_legacy_vs_waffle.png)

| Policy (3 seeds × 500 episodes unless noted) | Success | Timeout | Nav. time [s] | Path / straight line | First val. ≥ 95 % [steps] |
|---|---|---|---|---|---|
| **Corrected PPO** | **100.0 (100-100)** | 0.0 | 18.8 | 0.97 | 10k-20k |
| goal-P / DWA (1 × 500) | 100 / 100 | 0 / 0 | 18.2 / 19.3 | 0.93 / 1.00 | – |
| random / stationary (1 × 500) | 0.8 / 0.0 | 99.2 / 100 | – | – | – |
| Legacy-trained policy in the Waffle simulator | 0.3 (0-0) | 99.7 | – | 1.41 | never |
| Ablation, one legacy factor restored: world-frame obs | 49.9 (42-56) | 50.1 | 31.2 | 1.76 | never (150k) |
| … legacy arena / goal range (4-20 m) | 83.3 | 16.7 | 34.2 | 0.98 | never |
| … TurtleBot2 wheel model | 98.8 (98-99) | 1.2 | 29.6 | 1.03 | 20k |
| … legacy action clip (physical units, std 1) | 98.9 (97-100) | 1.1 | 22.2 | 1.05 | 10k-48k |
| … turn limit 0.24 rad/s | 100.0 | 0.0 | 23.9 | 1.08 | 20k-39k |
| … spin penalty 4.5 / reward one step late / command kept across reset / no command in obs | 100 / 100 / 100 / 100 | 0 | 19.6 / 19.7 / 19.8 / 19.0 | 1.03 / 1.02 / 1.06 / 0.97 | ≤ 20k |

**Stage A criterion (≥ 95 % success, 0 collisions on every seed) is met.** Without pedestrians, the legacy factors that
matter most are the frame of the observation and the infeasible arena. The others only slow the robot down
(TurtleBot2 model: +57 % navigation time; 0.24 rad/s: +27 %). Their real cost appears in combination, and with
pedestrians (§4.2).

![stage A ablations](unicycle_figures/stageA_ablations.png)

### 4.2 Pedestrians: the robot-awareness assumption decides feasibility

Reference controllers act through the same Waffle actuator as PPO (`scripts/unicycle/controllers.py`):

| Stage | Pedestrian awareness | stationary robot: collision | goal-P success / coll. | DWA success / coll. (ped.-induced) |
|---|---|---|---|---|
| B (1) | oblivious (upstream) | 35.4 | 79.2 / 20.8 | 83.2 / 16.8 |
| C (3) | oblivious | 72.6 | 48.8 / 51.2 | 62.2 / 37.8 (37.4) |
| D (5) | oblivious | 88.0 | 31.6 / 68.4 | 45.0 / 55.0 (54.6) |
| B-D | fully reactive ORCA (200 ep.) | 0 | 100 / 0 | 100 / 0 |
| C (3) | mixed, 50 % aware | 44.2 | 71.0 / 29.0 | 83.0 / 17.0 (17.0) |
| D (5) | mixed, 50 % aware | 62.0 | 56.8 / 43.2 | 66.6 / 33.4 (33.4) |

The upstream assumption that pedestrians never see the robot was designed for a holonomic robot at 1 m/s, as fast as
the pedestrians. A 0.22 m/s robot cannot outrun 0.3-0.8 m/s pedestrians who walk through it. A *stationary* robot
is hit in 88 % of stage-D episodes, and almost all of DWA's collisions are pedestrian-induced. This is an
impossible training condition rather than a learning failure. Fully reactive ORCA pedestrians go to the other
extreme and make the task trivial. The mixed setting is used as the main realistic protocol, and both extremes are
reported.

### 4.3 Stages B-D (PPO vs baselines vs previous)

| Stage / protocol | Corrected PPO (3 seeds) | goal-P | DWA | Previous (legacy policy, same simulator) |
|---|---|---|---|---|
| B, oblivious | 78.2 (77-79) / coll. 21.7 | 79.2 | 83.2 | – |
| C, oblivious | 50.1 (49-52) / coll. 49.9 | 48.8 | 62.2 | – |
| C, mixed | 71.4 (68-73); return-norm. 72.3 (70-76) | 71.0 | 83.0 | – |
| D, oblivious (curriculum) | 29.6 (27-33) / coll. 70.4 | 31.6 | 45.0 | 0.3 (0-0) |
| D, oblivious, same budget **from scratch** | 2.6 (1-6) | | | |
| **D, mixed (final config, return-norm.)** | **57.1 (53-60)** / coll. 42.9 (ped.-ind. 36.1) | 56.8 | 66.6 | 0.4 (0-1) |
| D, mixed, upstream PPO | 57.7 (55-60) | | | |
| D, mixed, return-norm. + GST | 58.3 (57-60) | | | |
| D, mixed, return-norm. + std 0.37 (2 seeds) | 59.9 (59-61) | | | |

![curriculum learning curves](unicycle_figures/curriculum_learning_curves.png)

Read together with the validation curves:
* **The corrected PPO learns goal-directed unicycle control and transfers it through the curriculum.** In every
  crowded stage it matches goal-P. Without the curriculum it does not learn stage D at all (2.6 %).
* **It does not yet beat goal-P or reach DWA in crowds.** Validation curves are flat after each stage switch. With
  upstream PPO settings they *decline* in stage D: oblivious 24 % → 9 % (last five evaluations), mixed 52 % → 38 %,
  and the robot slows from 0.14 to 0.10 m/s (freezing). Best-validation model selection hides that decline in the
  test numbers.
* Failure analysis (stage C, mixed, 100 episodes): 25 of 29 collisions were pedestrian-induced. In most of them the
  robot had stopped and was rotating in place (v = 0, |ω| ≈ 1.3-1.5 rad/s) when an unaware pedestrian walked into it.
  The learned avoidance is reactive rather than anticipatory, which is the main remaining gap to DWA (2 s look-ahead).

### 4.4 PPO diagnostics and the return-normalisation fix

![training diagnostics](unicycle_figures/training_diagnostics.png)

With pedestrians, the unnormalised returns (−20 collisions, +10 goals) make the critic's loss dominate the shared
recurrent trunk. Pre-clip gradient norms are 30-150 against `max_grad_norm = 0.5`, so every update is shrunk 60-300×
in direction-distorting ways. Stage A had norms of 2-4. The policy log-std therefore barely moves (std ≈ 1 after
2M cumulative steps), and KL spikes up to 0.27 appear. Scaling rewards by the running std of the discounted return
(`--normalize-returns`; PPO update unchanged) brings gradient norms to 5-10, the value loss to O(1) and the explained
variance to 0.5-0.65. It also **removes the stage-D decline**: mixed validation is 54 % → 53 % instead of 52 % → 38 %,
and the robot keeps 0.15 m/s instead of slowing to 0.10. It does not raise the plateau within 0.3-0.4M steps, and
neither does a lower initial exploration noise (std 0.37: held-out 59.9 % from its best checkpoint, but validation drifts down to 39 % over the last five evaluations). Raising lr to 1.5e-4 without
normalisation collapsed stage C into a stop-and-spin policy (v = 0).

### 4.5 Restoring GST

GST (released `..._rand` checkpoint, ring history reset per episode) trains and evaluates through the same corrected
path. Initialised from the constant-velocity stage-C policy, it starts lower (validation 25-48 % vs 54-62 %) but
recovers within 50k steps. Held out, it gives 58.3 % (57-60) against 57.1 % (53-60) for constant velocity. There is no
significant difference at this training budget, so GST neither caused nor fixes the unicycle failure.

### 4.6 Generalisation to unseen scenarios (final policy: stage D, mixed, return-normalised)

Never used for training or model selection. goal-P and DWA rows are 200 episodes (nominal: 500).

| Unseen scenario | What changes | PPO success (3 seeds × 200) | PPO collision (ped.-induced) | goal-P success | DWA success |
|---|---|---|---|---|---|
| nominal | held-out seeds, mixed awareness, 5 pedestrians | 57.1 (53-60) | 42.9 (36.1) | 56.8 | 66.6 |
| fast_humans | pedestrians 0.6-1.0 m/s (trained 0.3-0.8) | 56.2 (55-60) | 43.8 (39.0) | 52.0 | 62.0 |
| dense7 | 7 pedestrians (trained 5) | 47.0 (47-47) | 53.0 (43.2) | 47.0 | 57.0 |
| long_goals | goals 6-8 m, 4 m start circle, 5 m crowd circle | 50.3 (47-52) | 46.8 (42.3) | 55.0 | 64.0 |
| static_obstacles | 2 of 5 pedestrians stand still near the path | 37.8 (30-48) | 62.2 (10.3) | 27.5 | 18.5 |
| oblivious_humans | no pedestrian yields (upstream) | 32.2 (28-36) | 67.7 (55.3) | 33.5 | 45.5 |
| reactive_humans | every pedestrian yields | 100.0 (100-100) | 0.0 (0.0) | 100.0 | 100.0 |
| slow_actuator | latency 0.15 s, lag 0.30 s (trained 0.10/0.15) | 58.8 (56-62) | 41.2 (34.2) | 53.5 | 64.5 |

* The policy is robust to actuator mismatch (slow actuator 58.8 %) and to faster or more numerous pedestrians, at
  roughly goal-P level. It solves the fully reactive crowd perfectly.
* Its weakness is **static obstacles**: 62 % collisions, of which only 10 % are pedestrian-induced. It drives into
  people who stand still, because no training pedestrian ever did.

**Single-factor follow-up: add static pedestrians to training.** Fine-tune each final stage-D checkpoint for 300k
steps with 40 % static pedestrians (`unicycle.static_human_frac=0.4`; everything else unchanged; runs
`unicycle_runs/Dstat_s*`). Held-out, 500 episodes × 3 seeds:

| Policy | Static-obstacle scenario: success / collision (ped.-induced) | Nominal mixed D: success / collision | Nav. time [s] (nominal) |
|---|---|---|---|
| Final policy before fine-tune | 34.4 (26-46) / 65.6 (11.0) | 57.1 (53-60) / 42.9 | 18.3 |
| **+ 300k steps with static pedestrians** | **65.5 (60-69) / 32.4 (24.7)** | 56.7 (45-64) / 40.8 | 24.3 |
| goal-P / DWA | 28.0 / 72.0 and 18.2 / 31.8 (DWA 50 % timeouts) | 56.8 / 66.6 success | 15.6 / 28.0 (static) |

Robot-caused collisions with static obstacles fall from 54.6 % to 7.7 %, with no loss on the nominal crowd. Here PPO
clearly beats both classical baselines. **Where collisions are avoidable, the corrected pipeline learns
avoidance within a few hundred thousand steps.** The remaining gap in the moving crowd comes from the non-yielding,
faster pedestrians (§4.2) and from reactive rather than anticipatory avoidance (§4.3).


### 4.7 Behaviour

![trajectories](unicycle_figures/trajectories_corrected_PPO_stage_D_mixed.png)
![actions](unicycle_figures/actions_corrected_PPO_stage_D_mixed.png)
![action distributions](unicycle_figures/action_distributions.png)

The corrected policy turns toward the goal at the start (peaks at |ω| ≈ 1.1 rad/s) and then drives at the
0.22 m/s limit with small heading corrections. Its speed and yaw-rate distribution is close to DWA's. The legacy
policy, in its own simulator, is pinned at 0.155 m/s (the TurtleBot2 deadband speed) with ω ≈ −0.24 rad/s (its clip
bound), so it drives in 0.65 m circles from its start pose (§5 figure).

## 5. Previous vs corrected under the same protocol

The same held-out test seeds, deterministic policies, and 500 episodes per seed × 3 seeds. "Previous" is the committed
unicycle path trained here for 1M steps per seed (best-validation checkpoint). In the Waffle simulator its physical
(Δv, Δθ) actions are passed through unchanged (`--in-corrected-sim`).

| Evaluation simulator / stage | Previous: success / collision / timeout | Corrected PPO: success / collision / timeout | goal-P | DWA |
|---|---|---|---|---|
| Previous simulator, upstream test protocol (phase `test`, stage D, 1-5 pedestrians) | 0.1 / 32.6 / 67.3 | – | – | – |
| Waffle simulator, stage A (no pedestrians) | 0.3 / 0.0 / 99.7 | **100.0 / 0.0 / 0.0** | 100 | 100 |
| Waffle simulator, stage D, oblivious pedestrians | 0.3 / 75.5 / 24.1 | 29.6 / 70.4 / 0.0 | 31.6 | 45.0 |
| Waffle simulator, stage D, mixed awareness | 0.4 / 52.7 / 46.9 | **57.1 / 42.9 / 0.0** | 56.8 | 66.6 |

![legacy trajectories](unicycle_figures/trajectories_legacy_PPO_legacy_sim_D.png)

## 6. Limitations and remaining work

* **Moving-crowd stages have not converged.** PPO reliably learns to turn toward and reach goals (stage A: 100 %), and
  in stages B–D it matches the pedestrian-ignoring goal-P controller. It stays below DWA, and its validation
  curves are flat within the 0.3–0.5M steps per crowded stage that fit on this laptop. The released holonomic
  checkpoint was trained for 20M steps (`trained_models/GST_predictor_rand/progress.csv`). The learned avoidance is reactive (stop and turn in place), which fails
  against pedestrians who do not yield.
* **The pedestrian model dominates the outcome.** Oblivious ORCA pedestrians (upstream setting) make collisions
  largely unavoidable for a 0.22 m/s robot. Fully reactive ORCA pedestrians make the task trivial. The 50 % awareness
  mix is a modelling assumption, not a measurement. The walk-by capture constrains pedestrian speed, not
  yielding behaviour.
* **The sensing model is idealised.** Pedestrian positions are ground truth within 4 m over 360°. The real LDS
  (223–230 beams, 13–31 % null returns, a moving forward blind wedge, scan gaps up to 1.1 s) and the people
  detector are not modelled on this crowd_sim path. Static obstacles exist only as standing pedestrians. The
  static fine-tune (§4.6) is a separate checkpoint set (`Dstat_s*`), not yet a curriculum stage.
* **Actuator parameters** are a fit to the pulse-test summary (55–63 %), not to raw odometry. The
  `slow_actuator` scenario bounds the sensitivity.
* **Budget truncation.** All stops are recorded in each run's `done.json`:
  * Oblivious stage D: stopped at 504k steps (curriculum) and 288k (scratch).
  * Mixed stage D: 408k, or 504k for upstream PPO.
  * A simultaneous GPU fault stopped `Dmixrn_s3` at 288k and `Dmixgst_s2` at 192k. Their curves and best checkpoints
    up to that point are used.
  * CUDA OOMs: `A_w024_s3` was re-run, and `C_lr15_s3` is kept truncated at 312k.
  * Stage-C ablations ran on 2 seeds.
  * A duplicate queue launch overwrote the stdout `log.txt` of `D_s*`; `progress.csv` / `eval.csv` are intact.

Suggested next steps, in order:
1. Make static pedestrians part of the curriculum (stage E = D + `static_human_frac`). It is shown to work (§4.6).
2. Pretrain the attention-graph policy by behaviour cloning from DWA in the corrected simulator, then fine-tune with
   PPO (return-normalised). DWA reaches 67–83 % success in mixed D/C, and PPO's goal-reaching is solid.
3. Penalise time or reward clearance explicitly, to counter the freezing/stop-and-spin local optimum. Test it as one
   factor against the current reward.
4. Replace ground-truth pedestrian states with the repository's scan-based detector/tracker, using the measured
   LiDAR statistics (beam count, nulls, blind wedge, 0.1 s period with gaps).
5. Train longer on the server once (1)-(3) show an upward validation trend locally. The configuration and trainer are
   unchanged between laptop and server.

## 7. What to request from the teammate (only if their run must be diagnosed specifically)

Their exact command line and `config.py`/`arguments.py` (in particular `robot.v_pref`, `sim.human_num`,
`humans.v_pref`, `env.time_limit`, `action_space.kinematics`, and whether `--resume` loaded holonomic weights). Also
the git commit, `progress.csv` (or the tensorboard scalars: episode reward, policy entropy, value loss), and the
latest checkpoint. With these, `scripts/unicycle/evaluate.py` can evaluate that checkpoint under the same protocol.
None of it is needed to reproduce the diagnosis above.


## 8. Reproducing everything

Environment (Windows, or Linux with a C++ compiler). Torch comes from the global install:

```powershell
python -m venv --system-site-packages C:\Users\Suyash\RL_project\venvs\crowdnav
C:\Users\Suyash\RL_project\venvs\crowdnav\Scripts\python.exe -m pip install "gym==0.26.2" pandas Cython setuptools wheel
# Python-RVO2 (github.com/sybrenstuvel/Python-RVO2 @ c2c46ba): compile src/*.cpp + src/rvo2.pyx with setuptools
#   Extension('rvo2', ['rvo2.pyx','Agent.cpp','KdTree.cpp','Obstacle.cpp','RVOSimulator.cpp'], language='c++')
```

Run all commands from the repository root with `$PY` set to the venv python:

```bash
PY=/c/Users/Suyash/RL_project/venvs/crowdnav/Scripts/python.exe
# tests (39 new; the 5 pre-existing waffle errors are Linux-only/optional-dependency imports, identical on main)
$PY -m unittest tests.test_unicycle_dynamics tests.test_unicycle_env tests.test_unicycle_learning
# failure modes of the committed unicycle path
$PY scripts/unicycle/diagnose_previous.py --out unicycle_results/diagnose_previous.json
# pedestrian speeds from the TurtleBot3 walk-by capture
$PY scripts/unicycle/lidar_walkby.py tb3_people_walkby.jsonl --out unicycle_results/lidar_walkby.json
# curriculum (one seed shown; jobs files hold the exact list run here)
$PY scripts/unicycle/train.py --variant corrected --stage A --seed 1 --steps 150000 --eval-interval 20 --out unicycle_runs/A_corr_s1
$PY scripts/unicycle/train.py --variant corrected --stage B --seed 1 --steps 300000 --init unicycle_runs/A_corr_s1/checkpoints/best_val.pt --eval-interval 25 --out unicycle_runs/B_s1
$PY scripts/unicycle/train.py --variant corrected --stage C --seed 1 --steps 500000 --init unicycle_runs/B_s1/checkpoints/best_val.pt --eval-interval 50 --out unicycle_runs/C_s1
$PY scripts/unicycle/train.py --variant corrected --stage D --seed 1 --steps 1000000 --init unicycle_runs/C_s1/checkpoints/best_val.pt --eval-interval 50 --out unicycle_runs/D_s1
# GST restored (same stage-D protocol)
$PY scripts/unicycle/train.py --variant corrected --stage D --pred gst --seed 1 --steps 1000000 --init unicycle_runs/C_s1/checkpoints/best_val.pt --eval-interval 50 --out unicycle_runs/Dgst_s1
# previous (committed) unicycle path under the same protocol
$PY scripts/unicycle/train.py --variant legacy --stage D --seed 1 --steps 1000000 --eval-interval 50 --out unicycle_runs/legD_s1
# whole matrix as run here (bounded parallelism, dependency-aware)
$PY scripts/unicycle/queue_runs.py unicycle_runs/jobs_A.json --workers 6
$PY scripts/unicycle/queue_runs.py unicycle_runs/jobs_2a.json --workers 3
$PY scripts/unicycle/queue_runs.py unicycle_runs/jobs_2b.json --workers 4
# held-out evaluation (500 test episodes), baselines, scenarios, tables, figures
PY=$PY bash scripts/unicycle/eval_baselines.sh
PY=$PY bash scripts/unicycle/final_eval.sh
$PY scripts/unicycle/summarize.py --glob "unicycle_results/test_D_*.json" --out unicycle_results/table_D.md
$PY scripts/unicycle/plots.py --out docs/unicycle_figures
```

## 9. Files

* Code: `crowd_sim/envs/utils/waffle_actuator.py`, `crowd_nav/configs/config_unicycle.py`, changes in
  `crowd_sim/envs/{crowd_sim,crowd_sim_var_num,crowd_sim_pred,crowd_sim_pred_real_gst}.py`,
  `crowd_sim/envs/utils/agent.py`, `rl/networks/selfAttn_srnn_temp_node.py`, `rl/ppo/ppo.py`,
  `rl/vec_env/vec_pretext_normalize.py`, `waffle_pi/checkpoints.py`, `arguments.py` (`--robot-frame-obs`).
* Tools: `scripts/unicycle/` (`train.py`, `evaluate.py`, `controllers.py`, `vec.py`, `runcfg.py`,
  `diagnose_previous.py`, `lidar_walkby.py`, `dynamics_figure.py`, `plots.py`, `summarize.py`, `queue_runs.py`,
  `final_eval.sh`, `eval_baselines.sh`; job lists in `unicycle_runs/jobs_*.json`).
* Tests: `tests/test_unicycle_dynamics.py`, `tests/test_unicycle_env.py`, `tests/test_unicycle_learning.py`.
* Results: `unicycle_results/*.json` (per-episode outcomes, `summary` blocks, trajectories), `table_*.md`;
  figures in `docs/unicycle_figures/`.
* Checkpoints: every run in `unicycle_runs/<run>/checkpoints/` (git-ignored). The selected best-validation
  checkpoints, with `run.json`, curves and stop reason, are in `trained_models/unicycle_waffle/<run>/`. Existing
  models in `trained_models/` are untouched.
