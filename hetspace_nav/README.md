# hetspace_nav

Object-Goal navigation for the Unitree Go1 quadruped on a Jetson Orin.
Real-robot counterpart to the Habitat-sim decision loop in
`HetSpace/main.py`. Bridges a remote SpaceOm/Qwen VLM HTTP server to the
existing discrete-action layer (`hetspace_discrete_ctrl`) and semantic
mapper (`hetspace_mapping`).

## What this package does

Given a target object class (e.g. `chair`), the orchestrator drives the
robot toward the closest detected instance. **Exploration is geometric** —
frontier detection on the mapper's `/map/occupancy`, ranked by BFS path
distance from the robot. The VLM does only one job: the perception gate
("is the goal visible from here?"). This split between geometric
exploration and learned perception follows the Co-NavGPT2 design.

```
PRECHECK -> STAND_UP -> SCAN (rotate ~360°, mapper fills occupancy + targets)
         -> VLM perception gate
              hit  + map target -> PURSUE (turn-then-go to centroid) -> DONE
              hit  + no target  -> nudge forward, rescan
              miss              -> SELECT_FRONTIER
                                     none -> DONE (room fully explored)
                                     else -> MOVING_TO_FRONTIER -> SCAN
```

A frontier is a pixel on the boundary between known-free (`occupancy=0`)
and unknown (`occupancy=-1`) cells, far enough from inflated obstacles
to be approachable. Candidates are connected components on this mask,
ranked by 4-connected BFS path-distance from the robot — the closest
reachable centroid wins.

Safety on every state: TF watchdog, action-failure watchdog, max-steps,
max-time, exception-safe tick, STOP + STAND_DOWN on abort or Ctrl+C.

## Why no goal_projector node

The sim has a `mapping/goal_projector.py` that lifts detection bbox+depth
into a BEV heatmap. On the real robot, `semantic_mapper_node` already does
exactly that lift and publishes per-instance projected `(x, y)` on
`/map/targets` every frame. Adding a parallel projector duplicates work. If
we ever need per-frame goal grounding decoupled from the mapper, it slots in
as a service `goal_projector_node` calling depth + camera_info + TF; the
orchestrator already only consumes `(x, y)` so the swap is local.

## Package layout

```
hetspace_nav/
├── package.xml                     ament + rosidl
├── CMakeLists.txt
├── srv/
│   └── VLMQuery.srv                mirrors SpaceOmHTTPWrapper endpoints
├── scripts/
│   ├── vlm_client_node.py          ROS service wrapping the HTTP server
│   ├── nav_orchestrator_node.py    state machine + frontier exploration
│   ├── nav_frontier.py             frontier detection (cv2 + BFS)
│   └── nav_prompts.py              VLM perception prompt builder
├── launch/
│   ├── full_demo.launch.py         real_robot.launch.py + nav nodes
│   └── vlm_only.launch.py          VLM-client only, for connectivity tests
└── config/
    └── nav_params.yaml             all tunables
```

## Network / VLM contract

The VLM server is the same `SpaceOmHTTPWrapper`-compatible HTTP server used
by the sim (`HetSpace/VLM/spaceom_http.py`). It runs on the dev machine,
**not** on the Jetson — Jetson Orin's compute is reserved for perception +
mapping + control.

| Item             | Value                              |
|------------------|------------------------------------|
| Default URL      | `http://192.168.50.185:8008`       |
| Endpoints used   | `/simple_image_chat`, `/cot2`      |
| Image transport  | base64 JPEG (q=85), in JSON body   |
| Per-request timeout | 20 s (orchestrator gives up at 15)|

The Jetson and dev machine must be on the same LAN; verify with
`ping 192.168.50.185` before launching the full demo. The VLM server can be
offline at orchestrator startup — `vlm_client_node` logs `WARN` and returns
`ok=false` per call until the server comes online; the orchestrator counts
consecutive failures and aborts at `vlm_max_consecutive_failures`.

## Topic / service surface

| Direction | Topic / Service                                    | Type                                    |
|-----------|----------------------------------------------------|-----------------------------------------|
| Sub       | `/camera/camera/color/image_raw`                   | `sensor_msgs/Image` (BestEffort)        |
| Sub       | `/map/occupancy`                                   | `nav_msgs/OccupancyGrid`                |
| Sub       | `/map/targets`                                     | `visualization_msgs/MarkerArray`        |
| Sub       | `/ctrl/status`                                     | `hetspace_discrete_ctrl/ActionStatus`   |
| Pub       | `/cmd/discrete_action`                             | `hetspace_discrete_ctrl/DiscreteCmd`    |
| Pub       | `/nav/done`                                        | `std_msgs/String`                       |
| Service   | `/vlm/query`                                       | `hetspace_nav/srv/VLMQuery`             |
| TF        | `world_frame -> robot_frame`                       | (default `map -> vicon/unitree`)        |

## Running

### Build

```bash
cd ~/ros2_ws
TMPDIR=/dev/shm colcon build --packages-select hetspace_nav
source install/setup.bash
```

(`TMPDIR=/dev/shm` only matters if `/` is tight on space.)

### Connectivity test (no robot)

```bash
ros2 launch hetspace_nav vlm_only.launch.py vlm_url:=http://192.168.50.185:8008
# In another terminal:
ros2 service list | grep vlm   # should show /vlm/query
```

Look for `VLM server reachable at ...` in the log. If you see
`Connection refused`, the dev-machine server isn't running; bring it up and
restart this launch (or just leave it — the orchestrator will retry).

### Full demo

Vicon must be running and reachable at `192.168.50.74` before launching
(otherwise PRECHECK will time out and the robot will refuse to move — by
design).

```bash
xvfb-run -a ros2 launch hetspace_nav full_demo.launch.py \
    goal_class:=chair \
    stop_distance_m:=1.0 \
    vlm_url:=http://192.168.50.185:8008
```

`xvfb-run -a` is required because the RealSense SDK opens an OpenGL window
even on headless Jetson. Drop it if you're on a desktop session.

### Watching it

```bash
ros2 topic echo /nav/done            # final success/failure message
ros2 topic echo /ctrl/status         # per-action SUCCESS / FAILED
ros2 topic echo --no-arr /map/targets  # detected goal candidates
```

## Tuning

Edit `config/nav_params.yaml` (or pass overrides on the command line).
Most useful knobs:

| Parameter                              | Default | Effect                                                |
|----------------------------------------|---------|-------------------------------------------------------|
| `goal_class`                           | `chair` | matches `target_<class>` namespace in `/map/targets`  |
| `stop_distance_m`                      | `1.0`   | terminate distance from object border (not centroid)  |
| `facing_tolerance_rad`                 | `0.35`  | terminate facing threshold (~20°)                     |
| `scan_rotations`                       | `8`     | spin coverage before each VLM perception              |
| `vlm_perception_threshold`             | `0.6`   | min `P(Yes)` to count as a hit                        |
| `vlm_perception_required_yes`          | `1`     | consecutive YES verdicts before pursue                |
| `vlm_call_timeout_s`                   | `15.0`  | orchestrator-side timeout per VLM call                |
| `vlm_max_consecutive_failures`         | `3`     | abort threshold                                       |
| `frontier_min_area_cells`              | `10`    | drop frontier components smaller than this            |
| `frontier_obstacle_inflate_cells`      | `3`     | wall padding before BFS planning (×0.05 m grid → 15 cm) |
| `frontier_arrive_d_m`                  | `0.4`   | "arrived at frontier" radius before next scan         |
| `forward_nudge_distance_m`             | `0.4`   | step size when VLM says YES but mapper hasn't fused yet |
| `max_time_s` / `max_steps`             | 240/120 | episode caps                                          |

## Failure modes (and what they mean)

| Log line                                           | Cause                                   | Fix                                       |
|----------------------------------------------------|-----------------------------------------|-------------------------------------------|
| `PRECHECK timeout: TF never resolved`              | Vicon server unreachable / not tracking | Check Vicon Tracker + LAN to 192.168.50.74 |
| `VLM server NOT reachable`                         | Dev-machine HTTP server down            | Start SpaceOm server; orchestrator retries |
| `vlm_failure_threshold (3): timeout`               | VLM responding too slowly               | Increase `vlm_call_timeout_s` or shrink prompt |
| `tf_failure_threshold (5)`                         | Vicon dropped mid-mission               | Check Vicon connection + battery on robot |
| `action_failure_threshold (2)`                     | Controller rejected commands repeatedly | Inspect `discrete_action_node` logs        |
| `executable 'X.py' not found`                      | Source script missing `+x`              | `chmod +x ~/ros2_ws/src/hetspace_nav/scripts/*.py` (install dir is symlinked) |

## Provenance — what was ported

| From upstream                                          | Realised here                                                        |
|--------------------------------------------------------|----------------------------------------------------------------------|
| `HetSpace/VLM/spaceom_http.py` HTTP client             | `vlm_client_node.py` (same payload shape)                            |
| `HetSpace/main.py` per-step decision pattern           | `nav_orchestrator_node.py` state machine                             |
| `HetSpace/src/SystemPrompt.py` perception prompt       | `nav_prompts.build_perception_prompt()` (placement-aware)            |
| `Co-NavGPT2/utils/explored_map_utils.detect_frontier`  | `nav_frontier.detect_frontiers()` (cv2 + BFS, no skfmm/skimage)      |
| `Co-NavGPT2/utils/fmm_planner.FMMPlanner` distance     | 4-connected BFS over the navigable grid (sufficient for 240×240 lab) |
| `HetSpace/mapping/goal_projector.py` BEV lift          | **not ported** — `semantic_mapper_node` already does it              |
| `Multi_Agent_Env.step()` action interface              | `DiscreteCmd` + `ActionStatus` (existing)                            |

## Out of scope (deferred)

- Multi-agent — current phase is single-agent. The package has no per-agent
  namespacing yet; that's a refactor for the multi-robot phase.
- VLM-ranked frontier selection — currently we always pick the closest
  reachable frontier. Co-NavGPT2's `system_prompt.py` has a frontier-rank
  prompt that biases choice toward target-likely directions; can be
  reintroduced once we test in multi-region environments.
- Image-goal / language-goal — only object-goal is implemented. The other
  two GOAT modalities require new prompt templates and (for image-goal) a
  CLIP/DINOv2 reference embedding stage.
