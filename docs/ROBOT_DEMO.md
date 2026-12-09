# Robot demo runbook: native-unicycle PPO on the TurtleBot3 Waffle Pi

This runs the incumbent checkpoint (`unicycle_runs/takeover_20261130_empty_replay_s11`) with the DWA shield on the robot, using a geometric LiDAR leg detector and the same tracker, observation and controller code that `scripts/unicycle/evaluate.py --perception --robot-runtime` evaluates in simulation. Work through the stages in order. Do not skip one because the previous one "looked fine".

## What runs where

Detection, tracking, the policy and the shield run on the laptop. The robot's Raspberry Pi keeps running only its existing drivers. On `wafflepi-anushk-03` the Pi is already heavily loaded by the lab's camera and bridge services, so the policy is not run there and nothing is installed on it. Its ROS graph is localhost-only and is exported by the lab's managed stack (see below) through a zenoh bridge. How a laptop subscribes to `/scan`, `/odom` and `/tf` and sends velocity commands must come from that stack's owner. The nodes below run unchanged on the laptop once those topics are available there. With a plain TurtleBot3 instead, a laptop under WSL2 needs mirrored networking (`networkingMode=mirrored` under `[wsl2]` in `%UserProfile%\.wslconfig`, then `wsl --shutdown`), UDP allowed through the Windows firewall, and the robot's `ROS_DOMAIN_ID`.

```
/scan ──> waffle_pi.ros2_leg_detector ──> /crowdnav/person_detections (PoseArray, scan frame)
                                                    │
/odom, /tf, /crowdnav/goal ──> waffle_pi.ros2_unicycle_policy ──> /crowdnav/cmd_vel_shadow     (stages 2)
                                                    └──────────────> /crowdnav/cmd_vel_requested (stages 3-4)
/crowdnav/cmd_vel_requested, /scan, /odom ──> waffle_pi.ros2_safety_gate ──> /crowdnav/cmd_vel_gate_dry_run (stage 3)
                                                                         └──> /cmd_vel   (stage 4, --arm only)
```

Only the safety gate ever writes `/cmd_vel`, and only when armed. Nothing else (teleop, Nav2) may publish `/cmd_vel` while it runs.

## Before anything on a shared robot

The lab's `wafflepi-anushk-03` is run by a managed stack ("meridian", `/opt/meridian`). It owns the bringup, publishes `/cmd_vel` through `meridian_turtlebot3_bridge`, and bridges topics to another machine. Agree with whoever runs it how your controller may command the robot (for example pausing their bridge during your session) before stage 3. Never run a second `/cmd_vel` publisher alongside theirs. Do not change other users' files or the system Python.

## Lab robot: through Suyash's PV relay (current plan)

On `wafflepi-anushk-03`, Meridian owns `/cmd_vel`. Suyash's relay (`pv_robot_safety_relay.py`, on the robot at `127.0.0.1:18766`) serves the latest `/scan` and `/odom` and forwards velocity requests into Meridian's guarded movement socket. It clamps to 0.05 m/s and ±0.30 rad/s, refuses reverse, checks scan clearance, and stops and disarms 0.22 s after the last accepted command. `waffle_pi/relay_controller.py` runs the leg detector, tracker, policy and shield on the laptop and talks to that relay. Nothing is installed on the robot.

The laptop needs only this repository's Python environment and an SSH tunnel to the relay. Suyash's own tunnel works too.

```bash
ssh -6 -N -L [::1]:18766:127.0.0.1:18766 ubuntu@wafflepi-anushk-03.local     # leave running
python -m waffle_pi.relay_controller --goal-forward 2.5 --log shadow01.jsonl    # sensor-only: never sends a command
```

Check the log: tracks follow people, commands point to the goal, `compute_ms` is small. Driving needs Suyash's and the lab's approval for each session. Follow the handover:

1. Stop the PV-STAM process. Send stop through the relay. Confirm the robot is stationary and the probe reports `motion_ready: false`. Leave the relay and tunnel running.
2. Run the controller sensor-only (above) for a minute.
3. Suyash arms the robot. Run with `--drive` (`python -m waffle_pi.relay_controller --goal-forward 2.5 --drive --log run01.jsonl`). It is then the only process sending commands. It sends commands only while Meridian reports `motion_ready`, repeats the latest every 0.1 s, and sends `stop` at the goal, on stale data, on any error and on exit.
4. Confirm the disarm afterwards. Ctrl+C also sends `stop`.

At the relay's caps the robot crosses a 2.5 m room in about a minute. Faster limits are a decision for Suyash and the lab owner. `--max-v`/`--max-w` only lower what the controller asks for, never the relay's caps.

## Optional: running on the Pi instead (not the current plan)

Measured on `wafflepi-anushk-03` under its normal load (load average about 9 on 4 cores), one control decision took 170-220 ms, most of it in the network. That is too close to the 250 ms control period. Use this section only on a lightly loaded robot. On a laptop, the robot code needs only the repository's normal Python environment.

The robot code needs only `torch`, `scipy` and the system's `numpy` (1.21.5 on Ubuntu 22.04). The simulator packages are not needed. Copy the slim bundle (about 20 MB) from a development machine instead of cloning the whole repository:

```bash
git archive --format=tar -o crowdnav_demo.tar HEAD -- arguments.py crowd_nav/__init__.py crowd_nav/configs \
  crowd_sim/envs/utils/waffle_actuator.py rl/__init__.py rl/networks rl/ppo scripts/unicycle waffle_pi docs/ROBOT_DEMO.md \
  unicycle_runs/takeover_20261130_empty_replay_s11/run.json unicycle_runs/takeover_20261130_empty_replay_s11/checkpoints/best_val.pt \
  unicycle_runs/demo_capped_v010_w05_s12/run.json unicycle_runs/demo_capped_v010_w05_s12/checkpoints/best_val.pt
scp -6 crowdnav_demo.tar ubuntu@[wafflepi-anushk-03.local]:/tmp/
ssh -6 ubuntu@wafflepi-anushk-03.local 'mkdir -p ~/crowdnav_demo && tar -xf /tmp/crowdnav_demo.tar -C ~/crowdnav_demo && rm /tmp/crowdnav_demo.tar'
```

On the Pi, install into an isolated virtual environment, not `--user`. Packages in `~/.local` are seen by every Python process of the `ubuntu` user, including the lab's own nodes. `--system-site-packages` keeps ROS's `rclpy` and the system numpy visible. The Pi has no `ensurepip`, so pip is bootstrapped inside the environment. Check free space first: torch needs about 0.5 GB.

```bash
df -h ~
python3 -m venv --system-site-packages --without-pip ~/crowdnav_venv
curl -sSf https://bootstrap.pypa.io/pip/get-pip.py -o /tmp/get-pip.py && ~/crowdnav_venv/bin/python /tmp/get-pip.py --no-cache-dir && rm /tmp/get-pip.py
echo "numpy==1.21.5" > /tmp/keep-numpy.txt
~/crowdnav_venv/bin/python -m pip install --no-cache-dir -c /tmp/keep-numpy.txt "torch==2.1.2" "scipy==1.10.1"
df -h ~
```

Every command below assumes this environment (the meridian values are read from its running nodes; the `ROS_DOMAIN_ID` in `~/.bashrc` is stale):

```bash
cd ~/crowdnav_demo
source /opt/ros/humble/setup.bash && source ~/crowdnav_venv/bin/activate
export ROS_DOMAIN_ID=30 ROS_LOCALHOST_ONLY=1 FASTRTPS_DEFAULT_PROFILES_FILE=/etc/meridian/fastdds-loopback.xml
python3 -c "import sys; sys.path.insert(0, 'scripts/unicycle'); import runtime; \
  runtime.UnicycleRuntime('unicycle_runs/takeover_20261130_empty_replay_s11'); print('runtime ok')"
```

Because these nodes run localhost-only, watch them over SSH on the Pi (`ros2 topic echo`); a laptop will not see them directly.

## Stage 0: recordings (robot still, no policy)

These calibrate the simulator and are worth doing before anything else.

```bash
# People walk past the stationary robot within 3 m for 1-2 minutes, crossing, approaching, standing.
ros2 bag record -o walkby /scan /odom /tf /tf_static
# Step responses (fits in a 1 m clear radius). Record, then run each command, then publish zero.
ros2 bag record -o steps /cmd_vel /odom
timeout 1 ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.1}}"
timeout 1 ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}}"
timeout 1.5 ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{angular: {z: 1.0}}"
ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{}"
```

## Stage 1: detector only

```bash
python3 -m waffle_pi.ros2_leg_detector
ros2 topic echo /crowdnav/person_detections     # or show it in RViz (PoseArray, frame base_scan)
```

Walk around the robot. Expect one detection per person out to about 2.5 m, fewer near 3 m, none for walls. Note chairs, table legs or bags that are detected as people. They will appear to the policy as standing pedestrians. Detector thresholds can be changed with `--params detector.json` (fields of `LegDetectorParams` in `waffle_pi/leg_detector.py`).

## Stage 2: shadow mode (robot does not move)

```bash
python3 -m waffle_pi.ros2_unicycle_policy --controller shield --log shadow.jsonl
ros2 topic echo /odom --once        # note the current x, y; odom starts where the robot booted
ros2 topic pub --once /crowdnav/goal geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: odom}, pose: {position: {x: <x + 2.5>, y: <y>}, orientation: {w: 1.0}}}"
ros2 topic echo /crowdnav/cmd_vel_shadow
```

Check that: commands point toward the goal; with someone walking in front, the command turns or slows; `/crowdnav/tracks` (RViz, frame `odom`) follows people; and `compute_ms` in `shadow.jsonl` stays well under 200 ms. The node stops and resets itself when odometry or detections are older than 0.5 s, when a new goal arrives, or when the goal is within 0.3 m. Send `shadow.jsonl` back for analysis.

## Stage 3: safety gate, dry run

```bash
python3 -m waffle_pi.ros2_safety_gate                  # dry run: publishes /crowdnav/cmd_vel_gate_dry_run
python3 -m waffle_pi.ros2_unicycle_policy --controller shield --enable-requests --log gate_dry.jsonl
ros2 topic echo /crowdnav/cmd_vel_gate_dry_run
```

The gate caps every command at 0.10 m/s and 0.5 rad/s, outputs zero when anything is closer than about 0.5 m in any direction (footprint 0.25 + sensor offset 0.064 + margin 0.15 m plus a speed-dependent braking term), and outputs zero unless at least half the beams in every 45 degree sector return a range. Expect zero output in a large open space with distant walls. Confirm it zeroes when someone stands next to the robot and when `ros2 topic pub --once /crowdnav/estop std_msgs/msg/Bool "{data: true}"` is sent (the estop latches until the gate restarts).

## Stage 4: supervised driving at 0.10 m/s

Arming needs a commissioning record. The gate refuses `--arm` without it. Fill in measured values. `supervised_validated` and `firmware_watchdog_tested` are your own attestations that you checked stopping in person and that the robot stops when commands stop arriving.

```json
{"schema": "waffle_safety_commissioning_v1",
 "footprint": 0.25, "sensor_offset": 0.064, "margin": 0.15, "latency": 0.5, "braking": 0.3,
 "supervised_validated": false, "firmware_watchdog_tested": false}
```

`latency` must be at least 0.5 s and `footprint` at least 0.20 m. Measure braking from the step bag.

```bash
python3 -m waffle_pi.ros2_safety_gate --arm --safety-calibration commissioning.json
python3 -m waffle_pi.ros2_unicycle_policy --controller shield --enable-requests --log run01.jsonl
```

Keep a hand on the power switch. Start with no people, then one person crossing slowly, then walking normally. The policy was trained at 0.22 m/s; at the 0.10 m/s cap it moves less than it plans to, so expect hesitant but safe behaviour.

## Stage 5: demo speed (0.15 m/s, 1.0 rad/s)

Only after stage 4 works, and only with whatever approval your lab requires for powered runs above 0.10 m/s. Add the caps to the commissioning record. The gate refuses values above 0.22 m/s or 1.82 rad/s and logs the caps in force at startup:

```json
{"schema": "waffle_safety_commissioning_v1",
 "footprint": 0.25, "sensor_offset": 0.064, "margin": 0.15, "latency": 0.5, "braking": 0.3,
 "max_v": 0.15, "max_w": 1.0,
 "supervised_validated": true, "firmware_watchdog_tested": true}
```

```bash
python3 -m waffle_pi.ros2_safety_gate --arm --safety-calibration commissioning_demo.json
python3 -m waffle_pi.ros2_unicycle_policy --controller shield --enable-requests --max-v 0.15 --max-w 1.0 --log demo01.jsonl
```

The stopping envelope grows with speed automatically, so the gate stops for obstacles slightly farther away (about 0.55 m instead of 0.51 m with these settings). Commands that would drive the outer wheel past its limit are scaled down together, keeping the turn radius. Repeat the estop and person-next-to-robot checks at this speed before the demo.

In simulation of a demo-sized room (`unicycle_results/demo_capped_compare`), the incumbent policy at 0.15 m/s and 1.0 rad/s succeeded in 95% of empty-room runs, 76% with one person crossing, 59% with two, 96% with one person standing and 50% with one person who ignores the robot. At the commissioning caps it managed 91%, 59%, 43%, 92% and 40%. If the caps must stay at 0.10 m/s and 0.5 rad/s, run `--run unicycle_runs/demo_capped_v010_w05_s12` instead, a fine-tune for those limits (96%, 70%, 54%, 93%, 43%).

## Demo scenario

Use at least 4 m x 4 m of clear floor with walls or boards around it. The policy cannot see walls; only the gate stops for them. Place the goal 2-3 m ahead. Run in order: empty room; one person crossing at walking pace; one person standing on the path; two people crossing. For each, record a log and a phone video, and repeat several times. Compare the success counts with the simulator prediction for the same layout.

## Known limits

The detector and tracker parameters are provisional until fitted to the walk-by bag. Clutter that looks like legs is treated as standing people. Detection beyond about 2.5 m is unreliable with this LiDAR. The policy has no wall or map awareness. This is not a certified safety system. Someone must supervise every powered run.
