# CrowdNav PPO: Meridian hardware inference adapter

## Scope

This is the laptop-to-robot inference adapter for the original attention-based native-unicycle CrowdNav PPO policy. It is a deployment prototype, separate from the PV-STAM controller and separate from the Gazebo training path. It loads the existing policy and checkpoint; it does not train or modify weights.

The package root is this unicycle_ppo_fix directory. The scripts use that directory as their default original-policy root, so a separate clone or hard-coded Windows worktree is not required.

## Included files

- scripts/crowdnav_unicycle_shadow.py: strict checkpoint loading, observation construction, LiDAR clustering and tracking, recurrent policy inference, predictive shield, capped command proposal, Meridian relay sample/command handling, JSONL logging, and trajectory SVG output. Shadow mode is the default.
- scripts/crowdnav_unicycle_replay.py: replay recorded relay scan and odometry samples offline through the same runtime.
- scripts/crowdnav_unicycle_kinematic_sim.py: offline ray-cast circular-obstacle simulation using the same policy path and caps. Its obstacle geometry is approximate.
- scripts/crowdnav_static_route.py: LiDAR-derived static route planner, available in shadow/offline analysis only. Physical execute mode rejects planner overrides and keeps PPO in control.
- scripts/pv_robot_safety_relay.py: robot-side relay process that reads Meridian sensor and movement sockets and exposes the existing guarded relay protocol.
- scripts/pv_hardware_guard.py: shared scan quality, freshness, clearance, speed, and watchdog checks used by the relay.
- scripts/pv_relay_probe.py: read-only relay readiness and scan/odometry quality probe.

## Checkpoint and policy contract

Default checkpoint: unicycle_runs/demo_capped_v010_w05_s12/checkpoints/best_val.pt

SHA-256: 32113af4baf7e7114c0ab88a97060f57daa540b07ef8fabeb1ab9a489a2f5441

The checkpoint is already part of the self-contained unicycle_ppo_fix folder; this adapter adds no duplicate weights. The inference runtime imports the original policy implementation from this folder and loads the state dictionary strictly.

The policy uses deterministic Gaussian-mean actions with delta_v semantics and recurrent attention/GRU state. Its trained limits are 0.10 m/s forward, 0.50 rad/s yaw, and 0.05 m/s increments, at a 0.25 s decision interval. The hardware adapter preserves the native observation/action processing, then clamps the actual command to 0.05 m/s and 0.30 rad/s. Command-history observation fields follow the capped command.

The policy observation includes the native 10-value robot node, planar velocity, detected-agent count, and up to five constant-velocity tracks at the policy's forecast spacing. The adapter forms these tracks from contiguous raw LiDAR clusters and transforms them into odometry coordinates. It does not subtract a static background: static returns can become stationary pseudo-agents.

## Relay and safety behavior

The laptop adapter communicates with the existing Meridian relay over TCP, normally through an authenticated loopback tunnel at 127.0.0.1:18766. It requests scan and odometry snapshots and sends commands only through the relay. It does not publish directly to ROS /cmd_vel or call Meridian's Unix sockets itself.

The relay uses Meridian's lidar.sock and movement.sock, checks motion readiness and sensor health, and keeps Meridian motor power control, dead-man timeout, arbitration, and emergency stop in the command path. The current guard values in pv_hardware_guard.py are 0.05 m/s maximum linear speed, 0.30 rad/s maximum angular speed, 0.20 m raw LiDAR clearance, 0.30 s sensor freshness, 0.33 s command timeout, 87% valid rays, and a maximum invalid cluster of seven beams.

Default shadow mode sends only sample requests. The --execute flag is required to send commands. Errors and operator interrupts use the relay's stop operation, which sends zero velocity and requests disarm. The optional --keep-armed-on-goal flag sends a zero-velocity command on successful arrival instead of explicitly requesting disarm; it does not override Meridian's dead-man or safety interlocks. In hardware use, Meridian reported disarmed shortly after one successful run even though the adapter used this zero-command goal stop, so persistent armed state is not guaranteed.

## Setup and commands

Run from unicycle_ppo_fix with the ROS/PyTorch environment required by the existing policy code. Start the robot-side relay under its ROS 2 Humble environment and establish the already-authorized laptop tunnel before probing.

    python .\scripts\pv_relay_probe.py --host 127.0.0.1 --port 18766

Choose the goal in the fresh odometry frame reported by the probe. Shadow inference example:

    python .\scripts\crowdnav_unicycle_shadow.py --host 127.0.0.1 --port 18766 --goal X Y --frames base_scan odom base_footprint --laser-yaw 0 --seconds 10 --log .\validation\crowdnav_shadow.jsonl

Approved, supervised movement example (do not run without separate operator approval):

    python .\scripts\crowdnav_unicycle_shadow.py --host 127.0.0.1 --port 18766 --execute --keep-armed-on-goal --goal X Y --frames base_scan odom base_footprint --laser-yaw 0 --seconds 120 --goal-radius 0.10 --log .\validation\crowdnav_hardware.jsonl

Each run writes JSONL traces and a sibling trajectory SVG. The logs include policy observations/actions, proposed and executed twists, timing, scan/odometry snapshots, tracker state, shield and cap events, and issues. The relay does not expose contact/bump events, so collision count remains unknown.

## Hardware evidence and limitations

A supervised 3 m straight run using this checkpoint reached a 0.10 m goal radius in 65.063 s. Recorded metrics were: 3.000 m initial goal distance; 3.077 m odometry path; 0.098 m final error; 0.371 m minimum raw LiDAR return; 26 shield interventions; 259 cap events across 261 cycles; tracker overflow on all 261 samples. Collision status was not observable through the relay. After the zero-velocity goal command, Meridian status reported disarmed; the trigger was not identified.

Tracker overflow on every sample means these runs do not establish reliable pedestrian tracking. LiDAR clusters have not been validated against ground truth or classified as people versus static clutter. The goal run is not evidence of collision-free pedestrian avoidance. Hardware collision sensing is not exposed by the current relay.

Use the progression of live shadow, supervised empty-floor goals, single static obstacles, multiple static obstacles, then a controlled single pedestrian crossing. Inspect each log before advancing. The route planner is shadow/offline only; no handcrafted planner replaces PPO during physical execution.

Raw hardware JSONL logs and trajectory files are intentionally not included in this source package; they contain lab sensor and odometry traces. Summarized results above are documentation, not a substitute for the original local artifacts.
