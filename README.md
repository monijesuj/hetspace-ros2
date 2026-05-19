# HetSpace ROS2 — Real-Robot Deployment

ROS2 packages for single-agent semantic object-goal navigation on a **Unitree Go1** quadruped with a **Jetson AGX Orin** companion computer. The robot is localised via **Vicon** motion-capture and perceives its environment through an **Intel RealSense D455** RGB-D camera.

## Package Overview

| Package | Role |
|---|---|
| `hetspace_discrete_ctrl` | High-level discrete-action controller. Translates `MOVE_FORWARD / TURN_LEFT_* / STAND_UP / STAND_DOWN` commands into `/cmd_vel` Twist messages with state-machine, watchdog and `ActionStatus` feedback. |
| `hetspace_mapping` | Occupancy + semantic grid mapper. Consumes D455 RGB-D, YOLO-World detections and MobileSAM masks; publishes a 17-channel top-down grid and a labelled point cloud. |
| `hetspace_nav` | VLM-driven Object-Goal navigation orchestrator. Bridges a remote SpaceOm/Qwen VLM HTTP server to the discrete action layer via a frontier-exploration + perception-gate state machine. |
| `path_plan_pkg` | Low-level path follower using Ruckig for smooth trajectory generation. |

## Hardware Requirements

- Unitree Go1 quadruped
- NVIDIA Jetson AGX Orin (companion computer, on-robot)
- Intel RealSense D455 RGB-D camera
- Vicon motion-capture system (server at `192.168.50.74`)
- Dev machine on the same LAN running the VLM HTTP server (default `192.168.50.185:8008`)

## Software Requirements

- Ubuntu 22.04
- ROS2 Humble
- Python 3.10
- OpenCV (`cv2 >= 4.9`)
- NumPy (`>= 1.26`)
- Ultralytics (`>= 8.4`) — for YOLO-World detection in `hetspace_mapping`

Install Python deps:
```bash
pip install ultralytics numpy opencv-python
```

---

## Workspace Setup

### 1. Create the workspace

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
```

### 2. Clone this repo

```bash
git clone https://github.com/monijesuj/hetspace-ros2
# Packages live inside the cloned directory; symlink them up so colcon finds them:
for pkg in hetspace_discrete_ctrl hetspace_mapping hetspace_nav path_plan_pkg; do
  ln -s ~/ros2_ws/src/hetspace-ros2/$pkg ~/ros2_ws/src/$pkg
done
```

> **Alternative:** colcon also discovers packages recursively, so you can skip the symlinks and just build from `ros2_ws` — colcon will find packages inside `hetspace-ros2/`.

### 3. Install third-party packages

Each package below must be cloned at the pinned commit and then patched with the corresponding file from `patches/`.

#### 3a. realsense-ros

```bash
cd ~/ros2_ws/src
git clone https://github.com/IntelRealSense/realsense-ros.git
cd realsense-ros
git checkout bafc2108
git apply ~/ros2_ws/src/hetspace-ros2/patches/realsense-ros.patch
```

**What the patch does:**
- Sets colour and depth stream profiles to `424×240 @ 15 fps` (bandwidth-safe on Jetson USB)
- Enables GPU acceleration with GLSL by default
- Enables point-cloud and aligned-depth outputs by default
- Removes the rotation filter (causes artefacts on the D455 mounting orientation used)

**USB buffer tweak (required on Jetson):**
```bash
echo 1000 | sudo tee /sys/module/usbcore/parameters/usbfs_memory_mb
```
To make this permanent, add `usbcore.usbfs_memory_mb=1000` to your kernel boot parameters.

#### 3b. unitree_ros

```bash
cd ~/ros2_ws/src
git clone https://github.com/snt-arg/unitree_ros.git
cd unitree_ros
git checkout 1638966
git apply ~/ros2_ws/src/hetspace-ros2/patches/unitree_ros.patch
```

**What the patch does:**
- Adds `ament_cmake_python`, `rclcpp_action`, `std_srvs`, `nav2_msgs`, and Python exec-dependencies to `package.xml`
- Disables the hard-shutdown-on-low-battery behaviour in `unitree_ros.cpp` (logs a warning instead)

#### 3c. unitree_ros2

```bash
cd ~/ros2_ws/src
git clone https://github.com/unitreerobotics/unitree_ros2.git
cd unitree_ros2
git checkout 3ff13ea
git apply ~/ros2_ws/src/hetspace-ros2/patches/unitree_ros2.patch
```

**What the patch does:**
- Fixes `CMakeLists.txt` install rules so all example targets (including B2/B2W) install to `lib/${PROJECT_NAME}` correctly.

#### 3d. vicon_bridge2

```bash
cd ~/ros2_ws/src
git clone https://github.com/Rooholla-KhorramBakht/vicon_bridge2.git
cd vicon_bridge2
git checkout 5229ceb
git apply ~/ros2_ws/src/hetspace-ros2/patches/vicon_bridge2.patch
```

**What the patch does:**
- Adds `nav_msgs/Odometry` publishing alongside the existing `PoseStamped`
- Adds a `subject_filter` parameter so only the tracked robot subject is published (avoids flooding when multiple Vicon objects are present)
- Adds a configurable `frame_id` parameter
- Extends `vicon.launch.py` with these new parameters

### 4. Install ROS dependencies

```bash
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -r -y
```

### 5. Build

```bash
cd ~/ros2_ws
TMPDIR=/dev/shm colcon build --symlink-install
source install/setup.bash
```

> `TMPDIR=/dev/shm` avoids `/tmp` space issues on the Jetson's rootfs. `--symlink-install` means Python script changes take effect without rebuilding.

---

## Running

### Mapping only

```bash
ros2 launch hetspace_mapping real_robot.launch.py
```

### Full navigation demo

Vicon must be tracking the robot before launching:

```bash
xvfb-run -a ros2 launch hetspace_nav full_demo.launch.py \
    goal_class:=chair \
    stop_distance_m:=1.0 \
    vlm_url:=http://192.168.50.185:8008
```

> `xvfb-run -a` is required because the RealSense SDK opens an OpenGL context even on a headless Jetson. Drop it if running in a desktop session.

### VLM connectivity test (no robot required)

```bash
ros2 launch hetspace_nav vlm_only.launch.py vlm_url:=http://192.168.50.185:8008
ros2 service list | grep vlm   # should show /vlm/query
```

---

## Network Layout

| Component | Address |
|---|---|
| Vicon server | `192.168.50.74` |
| VLM HTTP server (dev machine) | `192.168.50.185:8008` |

Verify connectivity before launching:
```bash
ping 192.168.50.74       # Vicon
ping 192.168.50.185      # VLM server
```

---

## Key Topics

| Topic / Service | Type | Direction |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/Twist` | ctrl → unitree_ros |
| `/cmd/discrete_action` | `hetspace_discrete_ctrl/DiscreteCmd` | nav → ctrl |
| `/ctrl/status` | `hetspace_discrete_ctrl/ActionStatus` | ctrl → nav |
| `/map/occupancy` | `nav_msgs/OccupancyGrid` | mapping → nav |
| `/map/targets` | `visualization_msgs/MarkerArray` | mapping → nav |
| `/nav/done` | `std_msgs/String` | nav → operator |
| `/vlm/query` | `hetspace_nav/VLMQuery` | nav → VLM client |
| `/vicon/unitree/...` | `geometry_msgs/PoseStamped` + `nav_msgs/Odometry` | vicon_bridge2 → all |
