# `imu_corrector_node`

Rotates a Unitree-style IMU message (FRD body convention) into ROS FLU body
convention so RTAB-Map's visual-inertial odometry gets a correct gravity
vector, motion guess, and (optionally) attitude prior.

Source: [`hetspace_mapping/imu_corrector_node.py`](../hetspace_mapping/imu_corrector_node.py)
Entry point: `ros2 run hetspace_mapping imu_corrector_node`

---

## Why this node exists

Unitree Go1 / Go2 / B1 publish IMU data in the robot body frame using
**Forward-Right-Down (FRD)** axes, matching their SDK internals. ROS and
RTAB-Map assume **Forward-Left-Up (FLU)** per [REP-103][rep103], with gravity
measured as `+9.81 m/s²` on the Z axis when the robot is level. Without
correction, a stationary robot reports gravity on `-Z`, and any downstream VIO
(RTAB-Map, robot_localization, ORB-SLAM) interprets this as "the robot is
upside down."

### Why a static transform does not fix this

A `static_transform_publisher` rotates **frames** in the TF tree — it does
**not** rotate the floats inside `sensor_msgs/Imu`. RTAB-Map reads
`linear_acceleration`, `angular_velocity`, and `orientation` from the message
payload directly (for gravity alignment and motion priors); the values of
those fields don't change just because TF says "this frame is 180° rolled."
The only correct fix is to rewrite the message payload, which is what this
node does.

---

## What it does, concretely

For every incoming `sensor_msgs/Imu`:

1. Rotates `linear_acceleration` and `angular_velocity` by the body-vector
   rotation `R` (3×3).
2. Right-multiplies the `orientation` quaternion by `q_delta` (so if the
   original was `world → body_FRD`, the output is `world → body_FLU`).
3. Rotates each 3×3 covariance block: `C' = R · C · Rᵀ`.
4. Re-stamps `frame_id` to the configured output frame (default `imu_link`).

The default mode `frd_to_flu` is the 180° rotation about X:
`R = diag(1, −1, −1)`, `q_delta = (x=1, y=0, z=0, w=0)`. This flips both Y
and Z, converting FRD body → FLU body (or NED world → ENU world — same
matrix).

Sanity check on rest: an IMU sitting still in FRD reads
`linear_acceleration ≈ (0, 0, −9.81)`. Applied flip → `(0, 0, +9.81)`, which
is the expected REP-103 specific force. ✓

### Covariance handling

Per [REP-145][rep145]:

- `cov[0] == -1` → "unknown"; passed through untouched.
- Otherwise → rotated as `R · C · Rᵀ` (valid because `R` is orthogonal).
- When `ignore_orientation: true`, the output's `orientation_covariance[0]`
  is forced to `-1` so RTAB-Map (and anything else honoring REP-145) skips
  the orientation channel entirely. Useful because Unitree's on-board
  attitude estimator drifts during gait cycles — letting VIO derive gravity
  from accel/gyro directly is usually more robust.

---

## Parameters

| Parameter | Type | Default | Purpose |
|---|---|---|---|
| `input_topic` | string | `/imu` | Raw IMU topic from the robot driver. |
| `output_topic` | string | `/imu/corrected` | Rewritten IMU topic consumers subscribe to. |
| `output_frame_id` | string | `imu_link` | `frame_id` stamped on the output message. Must have a TF path to the SLAM root (`map`/`odom`). |
| `rotation_mode` | string | `frd_to_flu` | Which rotation to apply. See below. |
| `synthesize_identity_if_zero` | bool | `true` | If the driver's orientation is all zeros (no attitude estimator), emit `(0,0,0,1)` instead. |
| `ignore_orientation` | bool | `false` | Set `orientation_covariance[0] = -1` on output so downstream ignores the orientation channel (gyro+accel only). **Recommended `true` for legged robots.** |

### Available `rotation_mode` values

| Mode | `R` | `q_delta` (x,y,z,w) | When to use |
|---|---|---|---|
| `identity` | `I` | `(0,0,0,1)` | **Driver already publishes FLU** (verified: `z ≈ +9.81` at rest). No vector rotation applied; corrector is still useful for `frame_id` stamping and `ignore_orientation`. |
| `frd_to_flu` | `diag(1,−1,−1)` | `(1,0,0,0)` | Unitree body FRD → ROS body FLU. Use if raw `/imu` shows `z ≈ −9.81`. |
| `ned_to_enu` | `diag(1,−1,−1)` | `(1,0,0,0)` | Same matrix, NED world → ENU world framing. |
| `nwu_to_enu` | 90° about Z | `(0,0,√½,√½)` | Driver publishes NWU instead of FRD (some Go2 firmware variants). |

> **Empirical result (Orin + this driver):** `ros2 topic echo /imu` showed
> `linear_acceleration.z ≈ +9.82` at rest, confirming the driver already
> outputs FLU. The launch file uses `rotation_mode: identity`.

---

## Topics

| Direction | Topic | Type | QoS |
|---|---|---|---|
| Sub | `input_topic` (default `/imu`) | `sensor_msgs/Imu` | `BEST_EFFORT`, depth 50 |
| Pub | `output_topic` (default `/imu/corrected`) | `sensor_msgs/Imu` | `BEST_EFFORT`, depth 50 |

Matches the sensor-driver convention most ROS 2 IMU publishers use; keeps
latency low and drops-on-backup rather than queuing.

---

## Launch usage

Wired into [`launch/mapping_rtabmap.launch.py`](../launch/mapping_rtabmap.launch.py):

```python
imu_corrector = Node(
    package='hetspace_mapping',
    executable='imu_corrector_node',
    name='imu_corrector',
    output='screen',
    parameters=[{
        'input_topic':        '/imu',
        'output_topic':       '/imu/corrected',
        'output_frame_id':    'imu_link',
        'rotation_mode':      'frd_to_flu',
        'ignore_orientation': True,
    }],
)
```

Order matters: the corrector must start before `rgbd_odometry`, since
`wait_imu_to_init: true` blocks odometry until it receives a valid IMU
message on `/imu/corrected`.

RTAB-Map remapping:

```python
remappings=[
    ...
    ('imu', '/imu/corrected'),
]
```

---

## TF tree

The corrector does not touch the TF tree. A separate
`static_transform_publisher` provides `base_link → imu_link`:

```python
static_base_to_imu = Node(
    package='tf2_ros',
    executable='static_transform_publisher',
    arguments=[
        '--x', '0.0', '--y', '0.0', '--z', '0.0',
        '--roll', '0.0', '--pitch', '0.0', '--yaw', '0.0',
        '--frame-id', 'base_link', '--child-frame-id', 'imu_link',
    ],
)
```

Identity because the IMU is assumed at the body origin. Update `xyz` if the
chip sits elsewhere on the chassis — never set a non-zero rotation here, or
you'll be double-correcting the data.

> **Conflict check:** if the Unitree driver already publishes
> `base_link → imu_link`, you'll get a multi-publisher TF warning. Either
> drop the static publisher, or rename `output_frame_id` (e.g. `imu_link_ros`)
> and add a matching static TF.

---

## Verification

With the robot standing still on a level floor and `colcon build && source`
done:

```bash
# 1. Raw IMU: gravity on -Z (FRD)
ros2 topic echo --once /imu | grep -A3 linear_acceleration
# expect: z: ~-9.81

# 2. Corrected IMU: gravity on +Z (FLU)
ros2 topic echo --once /imu/corrected | grep -A3 linear_acceleration
# expect: z: ~+9.81

# 3. Frame_id
ros2 topic echo --once /imu/corrected | grep frame_id
# expect: frame_id: imu_link

# 4. No messages dropped (ros2 topic hz takes one topic at a time in Humble)
ros2 topic hz /imu
ros2 topic hz /imu/corrected
# expect: identical rates (~50 Hz observed on this system)

# 5. Orientation-unknown flag (if ignore_orientation=True)
ros2 topic echo --once /imu/corrected | grep -A1 orientation_covariance
# expect first element to be -1.0
```

### Tilt test

Lift the robot 90° nose-up. In the corrected topic:
- `linear_acceleration.x` → `+9.81`
- `linear_acceleration.z` → `~0`

If tilting nose-up moves gravity to `y` or `-z` instead, the default FRD
assumption is wrong for your driver variant — switch `rotation_mode` to
`nwu_to_enu` (or add a new entry to `_ROTATIONS` in the node source).

### TF sanity

```bash
ros2 run tf2_ros tf2_echo base_link imu_link
# expect identity: translation (0,0,0), rotation (0,0,0,1)

ros2 run tf2_ros tf2_echo map camera_color_optical_frame
# expect smooth updates as the robot walks; big discrete jumps = VIO drifting
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Corrected gravity still negative on Z | Driver not FRD (Go2 firmware may be NWU) | Set `rotation_mode: 'nwu_to_enu'`. |
| RTAB-Map hangs at startup | `wait_imu_to_init: true` but corrector not running, or topic name mismatch | `ros2 topic list \| grep imu`; `ros2 topic hz /imu/corrected`; confirm launch includes `imu_corrector` before `rgbd_odom`. |
| TF warning: two publishers for `base_link → imu_link` | Unitree driver already publishes this edge | Remove `static_base_to_imu`, or rename `output_frame_id`. |
| VIO diverges on gait (big drift, map tearing) | On-board attitude estimate polluting the graph | Set `ignore_orientation: true` (the default in our launch). |
| Output topic rate lower than input | `BEST_EFFORT` overrun (unlikely) or the node is CPU-starved | Check `top`; on Jetson Orin CPU-starving this node is essentially impossible — investigate upstream. |
| All zeros on output `orientation` | Driver never populates orientation; `synthesize_identity_if_zero: false` | Leave it as `true` (default), or downstream must tolerate zero quaternion. |

---

## Performance

On Jetson Orin the hot path is:
- 2× `R @ v` — `(3×3) · (3,)` mat-mul, negligible.
- 1× Hamilton product — 16 scalar ops.
- Up to 3× `R · C · Rᵀ` — `(3×3) · (3×3) · (3×3)`, a few hundred FLOPs each.
- 1× `create_publisher().publish()` — dominated by ROS middleware, not math.

End-to-end callback cost is sub-millisecond; budget well under the <5 ms
requirement. At 500 Hz IMU that's ~0.1 % of a single Orin core.

---

## References

- [REP-103: Standard Units of Measure and Coordinate Conventions][rep103]
- [REP-145: Conventions for IMU Sensor Drivers][rep145]
- [RTAB-Map — IMU usage notes](https://github.com/introlab/rtabmap_ros/wiki/IMU)

[rep103]: https://www.ros.org/reps/rep-0103.html
[rep145]: https://www.ros.org/reps/rep-0145.html
