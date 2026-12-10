# Handoff: native-unicycle PPO, from simulation to the lab robot demo

Branch `unicycle-ppo-fix` on `github.com/suyashxix/RL_Demo`, as of 10 December 2026. This continues from `README_HANDOFF.md`, the earlier handoff of commit `8ff41c8`. It covers what has been reproduced, what was learned, the code added for the robot, the state of the lab robot integration through your PV relay, and what to do next.

## 1. Where things stand

| Area | State |
|---|---|
| Original 61.1% result | Reproduced exactly (576/576 episodes). On 200 fresh seeds the same controller scores 52.5% non-yielding. |
| ICRA 2023 paper (GST policies) | Reproduced: success within 1-2 points of Tables I-II. The non-randomized config was broken; fixed. |
| Policy improvement | The ceiling is about 96% with perfect forecasts. GST forecasts help on clean tracks but not under realistic tracking. The incumbent with constant-velocity forecasts remains the robot choice. |
| Robot code | Laptop controller for your PV relay (`waffle_pi/relay_controller.py`), leg detector with background subtraction, runtime parity-checked against the simulator. |
| Lab robot | Two sensor-only runs through the relay worked (no commands sent). **No driving trial yet.** The robot went offline at the end of the session. |
| Pi | Nothing of ours is installed. One SSH public key from Sara's laptop is in `~ubuntu/.ssh/authorized_keys`; remove it if not wanted. |

The full relevant test suite passes: 86 tests across `tests.test_relay_controller`, `test_leg_detector`, `test_unicycle_*` and `test_waffle_safety`.

## 2. Environment

A Python 3.12 environment matching `README_HANDOFF.md` (torch, gym 0.26.2, numpy 2.1, the bundled RVO2) runs everything in `scripts/unicycle/`. On Linux, build RVO2 from `vendor/Python-RVO2` (`pip install --no-build-isolation ./vendor/Python-RVO2`, needs Cython and a compiler). The Windows cp312 module is in `vendor/win_amd64_cp312/`.

The robot controller alone (`waffle_pi.relay_controller`) needs only `torch`, `numpy` and `scipy`. Without RVO2 the runtime loads just the drive model and skips the simulator package (`scripts/unicycle/runtime.py`, `_robot_imports`). Without gym it uses a shape-only `Box`.

The paper's GST policies need a separate environment with `gym==0.15.7`, numpy 1.26 and OpenAI Baselines at `ea25b9e` on the path. See "Reproduce the ICRA 2023 paper results" in `README_HANDOFF.md`. Run them through `scripts/run_paper_test.py`, not `test.py`: `test.py` always renders, and `get_args()` re-parses the command line.

## 3. Reproduction

- **61.1%.** `predictive_bench.py adaptive --phase test --seed-offset 600 --episodes 72 --num-envs 12 --horizon 2.5` and the matching `shield` run reproduce the archived JSONs episode for episode. That panel was favourable: on fresh seeds 1500-1599 and 1700-1799 (200 per scene), adaptive scores 78.5 / 73.5 / 52.5% (two standing / mixed / non-yielding), and the shield 78.5 / 65.5 / 46.0%.
- **Paper.** 500 test cases: randomized humans SR 88.0 vs 89.0 reported, non-randomized 92.0 vs 94.0. The randomized checkpoint intrudes about twice as often as reported (ITR 8.34% vs 4.18%) with shorter, faster paths. Cause not investigated. `trained_models/GST_predictor_non_rand` shipped with `predict_method='none'`, which cannot load `41200.pt`; it now uses `'inferred'`.
- **Lane count matters.** Twelve lanes share NumPy's random stream after reset, so the same seeds give different mid-episode pedestrian behaviour from a single-lane run (adaptive: 61.1% with 12 lanes, 55.6% with one). Compare controllers only at the same lane count, and treat 72-seed differences under about 5 points as noise.

## 4. What was learned about the policy

All non-yielding numbers below are on seeds 1600-1671, single lane, unless stated.

**Ceiling.** Non-yielding pedestrians ignore the robot, so their futures can be computed exactly (`scripts/unicycle/oracle.py`; exact apart from goals resampled near the robot, see `tests/test_unicycle_oracle.py`). A planner given true futures succeeds in 76.4% of episodes at a 2.5 s horizon and 95.8% at 4 s, forward-only at 0.22 m/s. Allowing reverse adds nothing. The bottleneck is forecasting, not PPO, the planner's search or robot physics.

| Planner forecast | 2.5 s | 4 s |
|---|---:|---:|
| Constant velocity | 54.2% | 50.0% (55.6% without margin) |
| Intent (true goals and speeds, no interactions) | 44.4% | 48.6% |
| GST (5 steps, 1.25 s) | 59.7% | 50.0% |
| Ground truth | 76.4% | 95.8% |

Knowing goals is worse than constant velocity. What's missing is pedestrian-pedestrian interaction over 2-4 s. Both forecasters stop at 1.25 s and are extended linearly beyond that.

**GST.** GST's 90th-percentile error at 1.25 s is 40 cm against 53 cm for constant velocity (`scripts/unicycle/forecast_error.py`). Its stated uncertainty is miscalibrated on these pedestrians: 1-sigma covers 74-89% instead of 39%, and 3-sigma covers 92-97% instead of 99%. Margins scaled by it cause freezing. `scripts/unicycle/gst_side.py` gives the planner GST forecasts while PPO keeps its constant-velocity inputs, which is the structure a robot would use.

**Fresh seeds and realistic perception.** On seeds 1500-1599 and 1700-1799 (200 per scene, 12 lanes), success in two standing / mixed / non-yielding:

| Controller | Perfect tracks | Simulated LiDAR + Kalman tracker |
|---|---|---|
| Original shield | 78.5 / 65.5 / 46.0 | 69.5 / 64.5 / 45.0 |
| Adaptive, constant velocity | 78.5 / 73.5 / 52.5 | **71.0 / 73.0 / 51.5** |
| Adaptive, GST side channel, 4 s | **85.5 / 77.0 / 58.0** | 51.0 / 63.5 / 37.0 |

GST is the best controller with perfect tracks and the worst with a tracker. Its input histories (tracker noise, dropouts, merged detections, reassigned IDs) are unlike its training data. Constant-velocity adaptive barely changes. The simulated perception (`scripts/unicycle/perception.py`) models the measured scanner: 228 beams, 10 Hz, leg-pair beam counts, occlusion, range-dependent noise, merging, false positives and persistent clutter, through `waffle_pi/tracking.py` with two-hit confirmation. Its parameters are guesses until fitted to real data (section 8).

**Conclusion.** On realistic tracks, no tested change beats the incumbent with constant-velocity forecasts. A real improvement needs an interaction-aware forecaster that predicts 2-4 s ahead and is robust to tracker noise. That is a research task, not a tuning task.

## 5. Code added on this branch

| Path | Purpose |
|---|---|
| `scripts/unicycle/oracle.py` | Ground-truth and intent forecasts, for headroom measurement in simulation only |
| `scripts/unicycle/gst_side.py` | GST forecasts and spreads for the planner, from observed tracks or tracker IDs |
| `scripts/unicycle/forecast_error.py` | Forecast error and sigma coverage against realised positions |
| `scripts/unicycle/perception.py` | Simulated LiDAR person detector and `ConfirmedTracker`, shared with the robot runtime |
| `scripts/unicycle/runtime.py` | ROS-free robot control loop: `scan()` per scan, `control()` per 0.25 s tick, optional output caps, command and drive models from the checkpoint's own config |
| `waffle_pi/leg_detector.py` | Geometric leg detector for sparse 360-degree scans, `BackgroundMap` and test ray-caster |
| `waffle_pi/relay_controller.py` | Laptop controller for the PV relay (section 6) |
| `waffle_pi/ros2_leg_detector.py`, `waffle_pi/ros2_unicycle_policy.py` | ROS 2 nodes for a plain TurtleBot3. Not used on the lab robot and never run on real ROS. |
| `waffle_pi/safety.py`, `ros2_safety_gate.py` | Gate caps can come from the commissioning record (`max_v`, `max_w`, bounded by 0.22 m/s and 1.82 rad/s). Defaults unchanged. |
| `scripts/run_paper_test.py` | Headless runner for the paper's `test.py` |

New flags in `scripts/unicycle/evaluate.py`, most also on `predictive_bench.py`:
- `--predictive oracle|intent` (single lane only)
- `--pred gst`, `--gst-side`, `--sigma-scale K`
- `--perception [--perception-config JSON]`
- `--robot-runtime`, which drives every lane through `runtime.py` and makes the simulator execute exactly the published command
- `--cap-v`, `--cap-w`
- `--set` on the bench, which now refuses to resume a tag whose settings differ

**Runtime parity.** Single-lane, `--robot-runtime` matches the evaluated controller exactly (30/30 mixed episodes). With 12 lanes, two-standing and non-yielding match 100/100. Mixed matches 29-30/100 with success within noise (62 vs 64, 71 vs 74). This is consistent with batched versus unbatched inference rounding, amplified through the shared random stream.

## 6. The lab robot and your relay

Facts from `wafflepi-anushk-03`, all read-only:
- Hardware: Raspberry Pi 4 (4 GB), Ubuntu 22.04, Python 3.10, numpy 1.21.5, LDS-02 (LD08 driver).
- Disk: the SD card was at 94% before anything was copied.
- ROS settings: Meridian runs ROS with `ROS_DOMAIN_ID=30`, `ROS_LOCALHOST_ONLY=1` and `FASTRTPS_DEFAULT_PROFILES_FILE=/etc/meridian/fastdds-loopback.xml`. The `ROS_DOMAIN_ID=32` in `~/.bashrc` is stale.
- `/cmd_vel`: `meridian_turtlebot3_bridge` is its only publisher and takes commands from Unix sockets in `/run/meridian/robot`.
- Load: about 9 on 4 cores, from the camera container and the bridge. One policy decision took 170-220 ms on the Pi (138 ms in the network), so the controller runs on the laptop.

**Controller.** `waffle_pi/relay_controller.py` polls `{"op":"sample"}`, runs the leg detector on each new scan, places detections in `odom` with the odometry nearest the scan stamp and the laser offset (`base_scan` at -0.064 m in `base_footprint`), and feeds the runtime every 0.25 s.
- Sensor-only by default. With `--drive` it commands only while `motion_ready` is true.
- Repeats the last command every 0.1 s, inside your 0.22 s watchdog.
- Sends `stop` at the goal, on stale data (over 0.5 s), on any error or refusal, and on exit.
- Its default caps match the relay's (0.05 m/s, 0.30 rad/s).
- Tested against a fake relay with the same protocol (`tests/test_relay_controller.py`).

```bash
ssh -6 -N -L [::1]:18766:127.0.0.1:18766 ubuntu@wafflepi-anushk-03.local                       # tunnel, leave running
python -m waffle_pi.relay_controller --goal-forward 2.5 --background-file robot_logs/room.json --log shadow.jsonl
python -m waffle_pi.relay_controller --goal-forward 2.0 --background-file robot_logs/room.json --drive --log run01.jsonl
```

**Background subtraction is required.** The first sensor-only minute found 7-10 static "people": furniture that a 1.6-degree scanner cannot tell from legs. One object 1.82 m ahead appeared in every scan. With the room empty, the controller learns its static returns for `--learn-background` seconds (default 10, no decisions or commands meanwhile). It saves them with `--background-file` and drops detections within 25 cm of them.
- On 30 s of recorded real scans: false detections fell from 6.87 to 0.00 per scan.
- A synthetic walker mixed into those scans was found in 51/51 scans (1.2 cm median error).
- Live: the next run showed at most 3 tracks, following people walking at 0.5-0.7 m/s and standing nearby.
- A person standing in the area while the background is learned becomes background. Odometry drift over a long run will slowly misalign the map; relearn per session.

**Handover**, from your notes: stop PV-STAM, send `stop`, confirm `motion_ready: false`, keep the relay and tunnel up, run sensor-only, then you arm and the controller is the only command source, then `stop` and confirm the disarm. During the sensor-only runs `motion_ready` was **true**, so the robot was armed by another session. Only `sample` was sent.

## 7. What to expect in the demo

Predictions in a demo-sized layout (pedestrians on a 2 m circle, start 1.5 m from the centre, goals 2-3 m away), through `--robot-runtime` with simulated LiDAR and tracking. Seeds 1700-1799, 100 episodes each, success:

| Limits | Empty | 1 crossing | 2 crossing | 1 standing | 1 non-yielding |
|---|---:|---:|---:|---:|---:|
| **Relay caps 0.05 m/s, 0.30 rad/s** | 92% | 57% | 29% | 93% | 24% |
| 0.10 m/s, 0.5 rad/s | 91% | 59% | 43% | 92% | 40% |
| 0.10, 0.5 with the capped fine-tune | 96% | 70% | 54% | 93% | 43% |
| 0.15 m/s, 1.0 rad/s | 95% | 76% | 59% | 96% | 50% |

The capped fine-tune is `unicycle_runs/demo_capped_v010_w05_s12`. It doesn't help at the relay caps (96/55/33/94/21).

At the relay caps a 2.5 m goal takes about a minute. Goal reaching and passing a standing person are reliable. Crossings fail mostly because pedestrians walk into the slow robot, and half the simulated crossing pedestrians ignore it. Real volunteers usually step around a slow robot, so the real crossing numbers should be better. The cap sweep shows 0.15 m/s with 1.0 rad/s recovering nearly full-speed performance; the 0.5 rad/s and lower turn limits cost most. Raising your relay's caps is your and the lab's decision.

Suggested demo order: empty area to a 2-2.5 m goal; a person standing in the path; one person crossing at a relaxed pace. Do two people crossing only with higher caps.

## 8. Next steps, in order

1. **Validate the tracks.** Repeat a sensor-only run while someone walks set paths, and record a phone video. Compare with `tracks` in the log. Watch for one person split into two tracks about 25 cm apart (legs apart). If it happens often, tune `pair_distance` and `leg_width` in `LegDetectorParams`.
2. **First driving trial.** Do it after the handover: empty area, `--goal-forward 1.5`, background map learned first. Check the relay acknowledgements, that commands never lapse beyond 0.22 s, and that `stop` disarms on Ctrl+C.
3. **Fit the simulated perception.** Use `robot_logs/scans01.jsonl` (30 s of raw scans plus odometry, stationary robot) and the two shadow logs on Sara's laptop. Fit detection probability against range and centre noise, set them in a `--perception-config` JSON, and rerun the demo predictions.
4. **Step response at real speeds.** The pulse tests (1.33 cm, 4.34 degrees) match the actuator model only up to the end of the command; the model then coasts to the full distance. A bag of `/cmd_vel` and `/odom` steps at 0.05-0.2 m/s settles whether braking is faster than modelled. `waffle_pi/identify.py` can fit it.
5. **Speed limits.** If the lab approves more than 0.05 m/s, the predictions above say 0.15 m/s with 1.0 rad/s is the useful target.
6. **Research, optional.** A longer-horizon, interaction-aware forecaster trained on real trajectories and robust to tracker noise. Retraining PPO alone is unlikely to help; earlier fine-tunes never beat the incumbent.

## 9. Where the results are

All under `unicycle_results/` unless noted. Each JSON holds per-episode outcomes and its exact settings in `meta`.
- `ceil_1lane_*`: ceiling, intent, GST and constant-velocity planners
- `forecast_error/`: forecast error and sigma coverage
- `tune_val_*`: GST validation grid
- `final_*`: fresh-seed comparison with noise and delay stress
- `perc_*`: simulated perception
- `check_*`, `dbg_*`: refactor and runtime parity checks
- `demo_prediction/`: first demo layout and the cap sweep
- `demo_capped_compare/`: fine-tunes, 0.15/1.0 and the relay caps
- `unicycle_runs/demo_capped_v010_w05_s1{1,2}/`: capped fine-tunes, `best_val.pt` only
- `robot_logs/`, on Sara's laptop, not committed: `shadow01.jsonl` (no background filter), `scans01.jsonl` (raw scans), `shadow02.jsonl` and `background01.json` (with the filter). Copy them if you need them.

## 10. Pitfalls

- PowerShell mangles quotes in `ssh host '...'`. Send scripts on stdin (`ssh host 'bash -s' <<'EOF'`) from Git Bash, using Windows OpenSSH for `.local` names.
- The robot's name resolves only when the laptop is on the robot's network (192.168.0.x). The robot can drop off without warning; the tunnel then exits with "server not responding".
- Never add a second `/cmd_vel` publisher on the robot. Meridian detects and flags conflicts.
- Do not install into `~/.local` on the Pi: Meridian's Python processes run as the same user and would load those packages.
- Oracle and intent runs need `--num-envs 1`; goal changes draw from the shared random stream.
- `predictive_bench.py` resumes an existing tag only when its settings match. Use a new tag for a new setting.
- Console logs (`*.console.log`) and intermediate checkpoints are deliberately not committed.
