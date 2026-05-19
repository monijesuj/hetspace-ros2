#!/usr/bin/env python3
"""HetSpace frontier-driven Object-Goal navigation orchestrator (real robot).

Single-room counterpart to the sim's `main.py`. The VLM does *one* job —
the perception gate ("is the goal visible?"). Exploration is geometric:
frontier detection on the mapper's OccupancyGrid, ranked by BFS distance
from the robot. This is the Co-NavGPT2 design adapted to the real-robot
stack (depth + Vicon + semantic_mapper).

State machine
-------------
  PRECHECK -> verify TF (world->robot) before any motion
  STANDING -> issue STAND_UP, wait for SUCCESS
  SCANNING -> spin in place; the mapper fills /map/occupancy and /map/targets
  AWAITING_PERCEPTION -> RGB to VLM with the perception prompt; wait on future
     hit  + target in /map/targets   -> PURSUING (object centroid)
     hit  + no map target yet        -> nudge forward, rescan
     miss                            -> SELECT_FRONTIER
  SELECT_FRONTIER     -> synchronous: detect frontiers on the latest occupancy
                          grid, pick the closest reachable one
     no frontiers     -> DONE (room fully explored)
     one              -> MOVING_TO_FRONTIER
  MOVING_TO_FRONTIER  -> turn-then-go to the frontier centroid (reuses the
                          same primitive as PURSUING, smaller arrival radius);
                          on arrival -> SCANNING
  PURSUING            -> turn-then-go to nearest /map/targets cylinder;
                          terminate at stop_distance from border + facing tol.
  DONE / FAILED       -> terminal; STOP (and STAND_DOWN on FAILED).

All motion is gated on ActionStatus completion. VLM perception calls are
non-blocking (call_async) — the tick polls future.done(). Frontier
detection is synchronous on the latest cached OccupancyGrid (a few ms).
"""
from __future__ import annotations

import math
import os
import sys
from enum import IntEnum

import numpy as np

# nav_frontier.py lives next to this script in lib/<pkg>/ (symlinked to src).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nav_frontier import detect_frontiers, Frontier  # noqa: E402
from nav_fmm_planner import plan_step as fmm_plan_step  # noqa: E402
from nav_prompts import build_perception_prompt  # noqa: E402

import rclpy
import tf2_ros
from cv_bridge import CvBridge
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from hetspace_discrete_ctrl.msg import ActionStatus, DiscreteCmd
from hetspace_nav.srv import VLMQuery


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    return math.atan2(2 * (qw * qz + qx * qy),
                      1 - 2 * (qy * qy + qz * qz))


class State(IntEnum):
    PRECHECK = 0
    STANDING = 1
    WAITING_MAPPER = 2       # hold still until semantic_mapper publishes
    SCANNING = 3
    AWAITING_PERCEPTION = 4
    MOVING_TO_FRONTIER = 5   # turn-then-go to selected frontier centroid
    MOVING = 6               # one-shot DiscreteCmd in flight (forward nudge)
    PURSUING = 7             # turn-then-go to /map/targets centroid
    DONE = 8
    FAILED = 9


# Sensor-topic QoS — RealSense uses BestEffort/KeepLast(1).
SENSOR_QOS = QoSProfile(depth=1)
SENSOR_QOS.reliability = ReliabilityPolicy.BEST_EFFORT


class NavOrchestratorNode(Node):
    def __init__(self):
        super().__init__('nav_orchestrator_node')

        self.declare_parameters(namespace='', parameters=[
            # Goal
            ('goal_class',                 'chair'),
            ('stop_distance_m',            1.0),
            ('facing_tolerance_rad',       0.35),  # ~20°
            ('turn_threshold_rad',         0.26),  # ~15°

            # Frames / topics
            ('world_frame',                'map'),
            ('robot_frame',                'vicon/unitree'),
            ('rgb_topic',                  '/camera/camera/color/image_raw'),
            ('targets_topic',              '/map/targets'),
            ('occupancy_topic',            '/map/occupancy'),
            ('cmd_topic',                  '/cmd/discrete_action'),
            ('status_topic',               '/ctrl/status'),
            ('done_topic',                 '/nav/done'),
            ('vlm_service',                '/vlm/query'),

            # Loop
            ('decision_period_s',          0.2),
            ('max_steps',                  120),
            ('max_time_s',                 240.0),
            ('issue_stand_up',             True),

            # Scan behaviour
            ('scan_rotations',             8),     # 8 * 45° = 360°
            ('scan_action',                int(DiscreteCmd.TURN_LEFT_LARGE)),
            ('post_scan_settle_s',         0.5),   # let mapper catch up after each turn

            # VLM perception gate (the only VLM call in the loop).
            # Set vlm_enabled:=false to bypass VLM completely and use the
            # mapper's /map/targets as the sole oracle (useful for debugging
            # frontier exploration when the VLM server is unavailable).
            ('vlm_enabled',                True),
            # Prompt is built by nav_prompts.build_perception_prompt(); tokens
            # control which token scores the server returns.
            ('vlm_perception_tokens',      'Yes,No'),
            ('vlm_perception_threshold',   0.6),   # P(Yes) above this => visible
            ('vlm_perception_required_yes', 1),    # consecutive YES needed to pursue
            ('vlm_call_timeout_s',         15.0),
            ('vlm_max_consecutive_failures', 3),

            # Frontier exploration (replaces VLM heading pick).
            # A frontier is the boundary between explored-free and unknown
            # cells in /map/occupancy. We rank candidates by BFS distance
            # from the robot and drive to the closest reachable centroid.
            ('frontier_min_area_cells',    10),
            ('frontier_max_candidates',    5),
            ('frontier_obstacle_inflate_cells', 7),
            ('frontier_arrive_d_m',        0.4),
            ('forward_nudge_distance_m',   0.4),

            # Robot footprint: used to derive minimum obstacle clearance in
            # the frontier planner (effective_inflate = max(inflate_cells,
            # ceil(robot_radius_m / resolution))). Set to Go1 half-width
            # (290 mm) plus a 30 mm safety margin.
            ('robot_radius_m',             0.32),

            # Scan rotations used when re-scanning *after* frontier arrival.
            # Shorter than the initial scan_rotations (full 360°) to avoid
            # spending the whole step budget on in-place spinning.
            ('scan_rotations_after_frontier', 4),

            # FMM path planner (obstacle-aware short-term goal)
            ('fmm_step_size',              5),     # STG ring radius in cells
            ('fmm_unknown_is_obstacle',    True),  # treat unknown cells as blocked

            # Safety
            ('pre_flight_timeout_s',       5.0),
            # Hold still after STAND_UP until the semantic mapper warms up
            # (YOLO-World + MobileSAM load take ~10-15s on Jetson). Gated
            # on first /map/occupancy arrival.
            ('mapper_ready_timeout_s',     45.0),
            ('tf_failure_threshold',       5),
            ('action_failure_threshold',   2),
            ('stand_down_on_abort',        True),
            ('shutdown_after_done_s',      2.0),
            # Reject TF transforms older than this many seconds — prevents
            # acting on stale Vicon data when tracking drops.
            ('tf_max_age_s',               0.5),
        ])
        p = self.get_parameter
        self.goal_class      = str(p('goal_class').value)
        self.stop_d          = float(p('stop_distance_m').value)
        self.facing_tol      = float(p('facing_tolerance_rad').value)
        self.turn_th         = float(p('turn_threshold_rad').value)
        self.world_frame     = str(p('world_frame').value)
        self.robot_frame     = str(p('robot_frame').value)
        self.max_steps       = int(p('max_steps').value)
        self.max_time        = float(p('max_time_s').value)
        self.issue_stand     = bool(p('issue_stand_up').value)

        self.scan_rotations  = int(p('scan_rotations').value)
        self.scan_action     = int(p('scan_action').value)
        self.post_scan_settle = float(p('post_scan_settle_s').value)

        self.vlm_enabled     = bool(p('vlm_enabled').value)
        self.percep_tokens   = str(p('vlm_perception_tokens').value)
        self.percep_thresh   = float(p('vlm_perception_threshold').value)
        self.percep_required = int(p('vlm_perception_required_yes').value)
        self.vlm_timeout     = float(p('vlm_call_timeout_s').value)
        self.vlm_fail_max    = int(p('vlm_max_consecutive_failures').value)

        self.fr_min_area       = int(p('frontier_min_area_cells').value)
        self.fr_max_cands      = int(p('frontier_max_candidates').value)
        self.fr_inflate        = int(p('frontier_obstacle_inflate_cells').value)
        self.fr_arrive_d       = float(p('frontier_arrive_d_m').value)
        self.fwd_nudge_d       = float(p('forward_nudge_distance_m').value)
        self.robot_radius_m    = float(p('robot_radius_m').value)
        self.scan_rot_after_fr = int(p('scan_rotations_after_frontier').value)
        self.fmm_step_size     = int(p('fmm_step_size').value)
        self.fmm_unknown_obs   = bool(p('fmm_unknown_is_obstacle').value)

        self.pre_flight_to   = float(p('pre_flight_timeout_s').value)
        self.mapper_ready_to = float(p('mapper_ready_timeout_s').value)
        self.tf_fail_max     = int(p('tf_failure_threshold').value)
        self.act_fail_max    = int(p('action_failure_threshold').value)
        self.stand_down_abt  = bool(p('stand_down_on_abort').value)
        self.tf_max_age      = float(p('tf_max_age_s').value)
        self.shutdown_delay  = float(p('shutdown_after_done_s').value)

        self.target_ns       = f'target_{self.goal_class}'

        # --- I/O ---------------------------------------------------------
        self.bridge = CvBridge()
        self.tf_buffer   = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.cmd_pub  = self.create_publisher(DiscreteCmd, str(p('cmd_topic').value), 1)
        self.done_pub = self.create_publisher(String, str(p('done_topic').value), 1)
        self.create_subscription(MarkerArray, str(p('targets_topic').value),
                                 self._on_targets, 1)
        self.create_subscription(OccupancyGrid, str(p('occupancy_topic').value),
                                 self._on_occupancy, 1)
        self.create_subscription(ActionStatus, str(p('status_topic').value),
                                 self._on_status, 10)
        self.create_subscription(Image, str(p('rgb_topic').value),
                                 self._on_rgb, SENSOR_QOS)

        self.vlm_client = self.create_client(VLMQuery, str(p('vlm_service').value))

        # --- runtime state ----------------------------------------------
        self.target_xy: tuple[float, float] | None = None
        self.target_radius: float = 0.0
        self.latest_rgb: Image | None = None
        self.expecting_status_for: int | None = None

        # Frontier exploration
        self.frontier_xy: tuple[float, float] | None = None
        self.latest_occ: np.ndarray | None = None       # (H, W) int8
        self.latest_occ_res: float = 0.0
        self.latest_occ_origin: tuple[float, float] = (0.0, 0.0)

        self.tf_fail_count = 0
        self.act_fail_count = 0
        self.vlm_fail_count = 0
        # nav_steps: counts only frontier/pursue/nudge moves (budget-limited).
        # scan_steps: counts in-place scan turns (not charged against max_steps).
        self.nav_steps = 0
        self.scan_steps = 0

        self.mapper_wait_started_at: float | None = None
        self.scan_done = 0
        self._scan_rotations_this_cycle = self.scan_rotations
        self._scan_finished_at: float | None = None
        self.consecutive_yes = 0
        self.vlm_future = None
        self.vlm_call_started_at: float | None = None

        self.start_t = self._now()
        self.state = State.PRECHECK

        self.create_timer(float(p('decision_period_s').value), self._tick_safe)
        vlm_mode = f"vlm_thresh={self.percep_thresh}" if self.vlm_enabled else "vlm=DISABLED"
        self.get_logger().info(
            f"nav_orchestrator ready | goal='{self.goal_class}' | "
            f"stop_d={self.stop_d}m scan_rotations={self.scan_rotations} "
            f"after_frontier={self.scan_rot_after_fr} | "
            f"{vlm_mode} required_yes={self.percep_required} | "
            f"frontier_arrive_d={self.fr_arrive_d}m inflate={self.fr_inflate}cells "
            f"robot_radius={self.robot_radius_m}m | "
            f"world={self.world_frame} body={self.robot_frame}")
        self.get_logger().info(
            f"PRECHECK: waiting for TF ({self.world_frame} -> {self.robot_frame}) "
            f"up to {self.pre_flight_to}s before any motion.")

    # ----------------------------- subscribers ----------------------------
    def _on_targets(self, msg: MarkerArray):
        if self.state in (State.DONE, State.FAILED):
            return
        try:
            rx, ry, _ = self._lookup_pose()
        except Exception:
            rx = ry = 0.0
        best, best_d, best_r = None, float('inf'), 0.0
        for m in msg.markers:
            if m.action != Marker.ADD or m.type != Marker.CYLINDER:
                continue
            if m.ns != self.target_ns:
                continue
            ox, oy = m.pose.position.x, m.pose.position.y
            d = math.hypot(ox - rx, oy - ry)
            if d < best_d:
                best, best_d = (ox, oy), d
                best_r = m.scale.x / 2.0  # mapper sets scale.x = 2*radius
        if best is not None:
            self.target_xy = best
            self.target_radius = best_r

    def _on_rgb(self, msg: Image):
        self.latest_rgb = msg

    def _on_occupancy(self, msg: OccupancyGrid):
        # Cache the latest grid; frontier detection runs on demand from
        # _select_frontier(), not on every grid update.
        H, W = msg.info.height, msg.info.width
        self.latest_occ = np.frombuffer(msg.data, dtype=np.int8).reshape(H, W).copy()
        self.latest_occ_res = float(msg.info.resolution)
        self.latest_occ_origin = (float(msg.info.origin.position.x),
                                  float(msg.info.origin.position.y))

    def _on_status(self, msg: ActionStatus):
        if self.expecting_status_for is None:
            return
        if msg.last_action != self.expecting_status_for:
            return
        if msg.status == ActionStatus.FAILED:
            self.act_fail_count += 1
            self.get_logger().warn(
                f"action {msg.last_action} FAILED ({self.act_fail_count}"
                f"/{self.act_fail_max}): {msg.message}")
            if self.act_fail_count >= self.act_fail_max:
                self.expecting_status_for = None
                self._abort(f'action_failure_threshold ({self.act_fail_max})')
                return
        elif msg.status == ActionStatus.SUCCESS:
            self.act_fail_count = 0
        if msg.status in (ActionStatus.SUCCESS, ActionStatus.FAILED):
            self.expecting_status_for = None
            self._on_action_completed(msg.last_action,
                                      msg.status == ActionStatus.SUCCESS)

    # ----------------------------- main loop ------------------------------
    def _tick_safe(self):
        try:
            self._tick()
        except Exception as e:
            self.get_logger().error(f"unhandled exception in tick: {e}")
            self._abort(f'exception: {e}')

    def _tick(self):
        if self.state in (State.DONE, State.FAILED):
            return
        if self._now() - self.start_t > self.max_time:
            self._abort('max_time exceeded'); return
        if self.nav_steps >= self.max_steps:
            self._abort(
                f'max_steps exceeded (nav_steps={self.nav_steps}, '
                f'scan_steps={self.scan_steps})'); return

        # Pending VLM call?
        if self.vlm_future is not None:
            self._poll_vlm_future()
            return

        # Pending action?
        if self.expecting_status_for is not None:
            # Guard against the discrete_action_node never responding
            # (e.g. STAND_UP when the robot is already standing and the
            # driver doesn't echo a status).  After 5 s we force-clear.
            if self.state == State.STANDING:
                elapsed = self._now() - self.start_t
                if elapsed > self.pre_flight_to + 5.0:
                    self.get_logger().warn(
                        "STANDING: STAND_UP status never received "
                        f"({elapsed:.1f}s) — forcing transition")
                    self.expecting_status_for = None
                    self._begin_wait_mapper()
            return

        # State dispatch
        if self.state == State.PRECHECK:
            self._precheck_step()
        elif self.state == State.STANDING:
            # STAND_UP completion already drove us out of this state via
            # _on_action_completed; if we land here it means we never sent
            # STAND_UP (issue_stand=False edge case).
            self._begin_wait_mapper()
        elif self.state == State.WAITING_MAPPER:
            self._wait_mapper_step()
        elif self.state == State.SCANNING:
            self._scan_step()
        elif self.state == State.MOVING:
            # Action completion drove us back to SCANNING already.
            pass
        elif self.state == State.MOVING_TO_FRONTIER:
            self._frontier_step()
        elif self.state == State.PURSUING:
            self._pursue_step()
        # AWAITING_PERCEPTION is handled by _poll_vlm_future above.

    # ----------------------------- state steps ----------------------------
    def _precheck_step(self):
        try:
            self._lookup_pose()
        except Exception as e:
            elapsed = self._now() - self.start_t
            if elapsed > self.pre_flight_to:
                self.get_logger().error(
                    f"PRECHECK timeout: TF never resolved in "
                    f"{self.pre_flight_to}s — refusing to move. ({e})")
                self._fail_terminal('precheck_tf_unavailable',
                                    send_stand_down=False)
            else:
                self.get_logger().info(
                    f"PRECHECK: still waiting for TF "
                    f"({elapsed:.1f}/{self.pre_flight_to}s)",
                    throttle_duration_sec=1.0)
            return
        self.get_logger().info("PRECHECK passed — TF resolved.")
        if self.issue_stand:
            self._send(DiscreteCmd.STAND_UP)
            self.state = State.STANDING
        else:
            self._begin_wait_mapper()

    def _begin_wait_mapper(self):
        # If the mapper already published an occupancy grid (e.g. orchestrator
        # restarted while the rest of the stack stayed up), skip the wait.
        if self.latest_occ is not None:
            self._begin_scan()
            return
        self.state = State.WAITING_MAPPER
        self.mapper_wait_started_at = self._now()
        self.get_logger().info(
            "WAITING_MAPPER: holding still until /map/occupancy arrives "
            f"(timeout={self.mapper_ready_to}s)")

    def _wait_mapper_step(self):
        if self.latest_occ is not None:
            elapsed = self._now() - (self.mapper_wait_started_at or self._now())
            self.get_logger().info(
                f"WAITING_MAPPER: occupancy received after {elapsed:.1f}s "
                "— starting scan")
            self._begin_scan()
            return
        elapsed = self._now() - (self.mapper_wait_started_at or self._now())
        if elapsed > self.mapper_ready_to:
            self._abort(
                f'mapper_ready_timeout ({self.mapper_ready_to}s): '
                'no /map/occupancy received')
            return
        self.get_logger().info(
            f"WAITING_MAPPER: still waiting "
            f"({elapsed:.1f}/{self.mapper_ready_to}s)",
            throttle_duration_sec=2.0)

    def _begin_scan(self, rotations: int | None = None):
        self.scan_done = 0
        self._scan_finished_at = None
        self._scan_rotations_this_cycle = (
            rotations if rotations is not None else self.scan_rotations)
        self.state = State.SCANNING
        self.get_logger().info(
            f"SCAN: rotating {self._scan_rotations_this_cycle}× "
            "to populate /map/targets")

    def _scan_step(self):
        # Short-circuit as soon as the mapper has localised the target —
        # no need to finish the rotation. With VLM disabled this goes
        # straight to PURSUING; with VLM enabled it calls the perception
        # gate immediately with the current frame.
        if self.target_xy is not None:
            action = "pursuing immediately" if not self.vlm_enabled \
                     else "querying VLM"
            self.get_logger().info(
                f"SCAN: target localised mid-scan — {action} "
                f"(target=({self.target_xy[0]:+.2f},{self.target_xy[1]:+.2f}))")
            self._kickoff_perception()
            return
        if self.scan_done >= self._scan_rotations_this_cycle:
            # Settle delay: let the mapper process the last frame before
            # querying the VLM (avoids blurry / stale images).
            if self._scan_finished_at is None:
                self._scan_finished_at = self._now()
                self.get_logger().info(
                    f"SCAN: rotations complete — settling "
                    f"{self.post_scan_settle}s for mapper")
                return
            if self._now() - self._scan_finished_at < self.post_scan_settle:
                return  # still settling
            self._kickoff_perception()
            return
        self._send(self.scan_action)
        # Scan turns are tracked separately and do NOT count against max_steps
        # (which is reserved for navigation actions only).
        self.scan_steps += 1

    def _kickoff_perception(self):
        if not self.vlm_enabled:
            # Bypass: mapper targets are the oracle; no VLM call.
            if self.target_xy is not None:
                self.get_logger().info(
                    "VLM disabled — mapper has target, pursuing")
                self.state = State.PURSUING
            elif self._select_frontier_goal():
                self.state = State.MOVING_TO_FRONTIER
            elif self.latest_occ is not None:
                self._finish(
                    f'exploration_complete: no frontiers, {self.goal_class} '
                    'not in /map/targets')
            else:
                self._begin_scan()
            return

        if not self._vlm_ready():
            return
        if self.latest_rgb is None:
            self.get_logger().info(
                "VLM perception: waiting for first RGB frame",
                throttle_duration_sec=1.0)
            return
        prompt = build_perception_prompt(self.goal_class)
        self._send_vlm(VLMQuery.Request.MODE_SIMPLE, prompt,
                       self.percep_tokens, self.latest_rgb)
        self.state = State.AWAITING_PERCEPTION
        self.get_logger().info(
            f"VLM: perception query for '{self.goal_class}'")

    # ---- frontier exploration -------------------------------------------
    def _select_frontier_goal(self) -> bool:
        """Run frontier detection on the cached occupancy grid; set
        self.frontier_xy to the closest reachable centroid. Returns
        True if a goal was set, False otherwise (caller decides what
        to do next)."""
        if self.latest_occ is None:
            self.get_logger().info(
                "FRONTIER: no /map/occupancy received yet — re-scanning",
                throttle_duration_sec=1.0)
            return False
        try:
            rx, ry, _ = self._lookup_pose()
        except Exception as e:
            self.get_logger().warn(f"FRONTIER: TF lookup failed: {e}")
            return False

        cands: list[Frontier] = detect_frontiers(
            self.latest_occ,
            resolution=self.latest_occ_res,
            origin_xy=self.latest_occ_origin,
            robot_world_xy=(rx, ry),
            min_area_cells=self.fr_min_area,
            max_frontiers=self.fr_max_cands,
            obstacle_inflate_cells=self.fr_inflate,
            robot_radius_m=self.robot_radius_m,
        )
        if not cands:
            self.get_logger().info(
                "FRONTIER: no reachable frontiers — exploration complete")
            return False

        best = cands[0]
        self.frontier_xy = (best.world_x, best.world_y)
        self.get_logger().info(
            f"FRONTIER: picked {len(cands)} candidate(s); "
            f"closest at ({best.world_x:+.2f},{best.world_y:+.2f}) "
            f"d={best.distance_m:.2f}m area={best.area_cells} cells "
            f"(nav_steps={self.nav_steps}/{self.max_steps})")
        return True

    # ---- action selection helpers ------------------------------------------
    def _reactive_action(self, rx: float, ry: float, ryaw: float,
                         goal_xy: tuple[float, float]) -> int:
        """Reactive heading control with obstacle look-ahead.

        Used during frontier exploration.  Steers toward *goal_xy* but
        refuses to issue MOVE_FORWARD if the next few cells in the
        direction of travel are occupied.
        """
        dx, dy = goal_xy[0] - rx, goal_xy[1] - ry
        bearing = math.atan2(dy, dx)
        heading_err = wrap_pi(bearing - ryaw)

        if abs(heading_err) > self.turn_th:
            return (DiscreteCmd.TURN_LEFT_SMALL if heading_err > 0
                    else DiscreteCmd.TURN_RIGHT_SMALL)

        # Obstacle look-ahead: check a strip of cells in the travel direction.
        if self._path_blocked(rx, ry, ryaw):
            # Can't go forward — turn toward the goal instead.
            return (DiscreteCmd.TURN_LEFT_SMALL if heading_err > 0
                    else DiscreteCmd.TURN_RIGHT_SMALL)

        return DiscreteCmd.MOVE_FORWARD

    def _path_blocked(self, rx: float, ry: float, ryaw: float,
                      look_cells: int = 10) -> bool:
        """Return True if any cell in a robot-width strip ahead is occupied.

        Checks *look_cells* steps forward (at grid resolution) across
        multiple lateral offsets spanning the robot's half-width.
        """
        if self.latest_occ is None:
            return False  # no map yet — optimistic
        res = self.latest_occ_res
        if res <= 0:
            return False
        H, W = self.latest_occ.shape
        ox, oy = self.latest_occ_origin
        cos_y, sin_y = math.cos(ryaw), math.sin(ryaw)
        # Perpendicular direction (left of travel).
        perp_x, perp_y = -sin_y, cos_y
        # Number of lateral offsets to check (covers robot_radius).
        n_lat = max(1, int(math.ceil(self.robot_radius_m / res)))
        for step in range(1, look_cells + 1):
            fwd_wx = rx + step * res * cos_y
            fwd_wy = ry + step * res * sin_y
            for lat in range(-n_lat, n_lat + 1):
                wx = fwd_wx + lat * res * perp_x
                wy = fwd_wy + lat * res * perp_y
                gx = int((wx - ox) / res)
                gy = int((wy - oy) / res)
                if 0 <= gy < H and 0 <= gx < W:
                    if self.latest_occ[gy, gx] >= 90:  # occupied
                        return True
                else:
                    return True  # off-map — treat as blocked
        return False

    def _fmm_action(self, robot_pose: tuple[float, float, float],
                    goal_xy: tuple[float, float]) -> int:
        """Obstacle-aware action using FMM planner (for PURSUE only).

        Unknown cells are treated as FREE so the robot can plan through
        unexplored space toward a known target.  Falls back to reactive
        heading control if FMM fails or produces a nonsensical STG.
        """
        rx, ry, ryaw = robot_pose

        if self.latest_occ is not None:
            try:
                stg_wx, stg_wy, replan, stop = fmm_plan_step(
                    self.latest_occ,
                    self.latest_occ_res,
                    self.latest_occ_origin,
                    (rx, ry), goal_xy,
                    robot_radius_m=self.robot_radius_m,
                    step_size=self.fmm_step_size,
                    # Unknown cells are FREE for pursuit — we want to
                    # navigate through unexplored space to a known target.
                    unknown_is_obstacle=False,
                    obstacle_inflate_cells=self.fr_inflate,
                )
                stg_bearing = math.atan2(stg_wy - ry, stg_wx - rx)
                direct_bearing = math.atan2(
                    goal_xy[1] - ry, goal_xy[0] - rx)
                # Sanity check: if the STG diverges more than 90° from
                # the direct bearing to the goal, the FMM path is likely
                # nonsensical (e.g. routing backwards).  Fall back.
                divergence = abs(wrap_pi(stg_bearing - direct_bearing))
                if divergence > math.pi / 2:
                    self.get_logger().warn(
                        f"FMM STG diverges {math.degrees(divergence):.0f}° "
                        "from direct bearing — falling back to reactive",
                        throttle_duration_sec=2.0)
                else:
                    heading_err = wrap_pi(stg_bearing - ryaw)
                    if abs(heading_err) > self.turn_th:
                        return (DiscreteCmd.TURN_LEFT_SMALL
                                if heading_err > 0
                                else DiscreteCmd.TURN_RIGHT_SMALL)
                    return DiscreteCmd.MOVE_FORWARD
            except Exception as e:
                self.get_logger().warn(
                    f"FMM planner failed, falling back to reactive: {e}",
                    throttle_duration_sec=2.0)

        # Fallback: reactive (with obstacle look-ahead)
        return self._reactive_action(rx, ry, ryaw, goal_xy)

    def _frontier_step(self):
        """Drive turn-then-go toward self.frontier_xy until within
        frontier_arrive_d_m. On arrival, transition back to SCANNING."""
        if self.frontier_xy is None:
            self.get_logger().warn(
                "MOVING_TO_FRONTIER: frontier_xy went null — re-scanning")
            self._begin_scan()
            return
        # If the mapper spotted the target while we were in transit,
        # stop chasing this frontier and handle it immediately.
        if self.target_xy is not None:
            self.get_logger().info(
                f"FRONTIER: target spotted mid-transit at "
                f"({self.target_xy[0]:+.2f},{self.target_xy[1]:+.2f}) "
                "— switching to perception")
            self.frontier_xy = None
            self._kickoff_perception()
            return
        try:
            rx, ry, ryaw = self._lookup_pose()
            self.tf_fail_count = 0
        except Exception as e:
            self.tf_fail_count += 1
            self.get_logger().warn(
                f"TF lookup failed ({self.tf_fail_count}/"
                f"{self.tf_fail_max}): {e}", throttle_duration_sec=1.0)
            if self.tf_fail_count >= self.tf_fail_max:
                self._abort(f'tf_failure_threshold ({self.tf_fail_max})')
            return

        fx, fy = self.frontier_xy
        dx, dy = fx - rx, fy - ry
        dist = math.hypot(dx, dy)
        bearing = math.atan2(dy, dx)
        heading_err = wrap_pi(bearing - ryaw)

        self.get_logger().info(
            f"FRONTIER target=({fx:+.2f},{fy:+.2f}) "
            f"robot=({rx:+.2f},{ry:+.2f},{math.degrees(ryaw):+.0f}°) "
            f"dist={dist:.2f}m hdg_err={math.degrees(heading_err):+.0f}°")

        if dist <= self.fr_arrive_d:
            self.get_logger().info(
                f"FRONTIER arrived (dist={dist:.2f}m) — "
                "short-scanning before next decision")
            self.frontier_xy = None
            # Always scan after arriving at a frontier so the VLM
            # perception gate runs.  Previously this could chain directly
            # to the next frontier, bypassing VLM entirely.
            self._begin_scan(rotations=self.scan_rot_after_fr)
            return
        action = self._reactive_action(rx, ry, ryaw, self.frontier_xy)
        self._send(action)
        self.nav_steps += 1

    def _pursue_step(self):
        if self.target_xy is None:
            # Lost the marker between perception-yes and pursue tick — fall
            # back to another scan rather than driving blind.
            self.get_logger().warn(
                "PURSUE: target_xy went null — re-scanning")
            self._begin_scan()
            return
        try:
            rx, ry, ryaw = self._lookup_pose()
            self.tf_fail_count = 0
        except Exception as e:
            self.tf_fail_count += 1
            self.get_logger().warn(
                f"TF lookup failed ({self.tf_fail_count}/"
                f"{self.tf_fail_max}): {e}", throttle_duration_sec=1.0)
            if self.tf_fail_count >= self.tf_fail_max:
                self._abort(f'tf_failure_threshold ({self.tf_fail_max})')
            return

        ox, oy = self.target_xy
        dx, dy = ox - rx, oy - ry
        dist = math.hypot(dx, dy)
        border_dist = max(dist - self.target_radius, 0.0)
        bearing = math.atan2(dy, dx)
        heading_err = wrap_pi(bearing - ryaw)

        self.get_logger().info(
            f"PURSUE target=({ox:+.2f},{oy:+.2f}) r={self.target_radius:.2f}m "
            f"robot=({rx:+.2f},{ry:+.2f},{math.degrees(ryaw):+.0f}°) "
            f"dist={dist:.2f}m border_dist={border_dist:.2f}m "
            f"hdg_err={math.degrees(heading_err):+.0f}°")

        if border_dist <= self.stop_d and abs(heading_err) <= self.facing_tol:
            self._finish(f'reached (border_dist={border_dist:.2f}m, '
                         f'hdg_err={math.degrees(heading_err):.0f}°)')
            return
        # Use FMM when far from the target so the robot plans around
        # obstacles.  Switch to direct reactive heading when close so we
        # don't orbit the target due to STG ring artefacts.
        fmm_cutoff = max(self.stop_d * 2.0, 1.5)   # ~1.5-2 m
        if border_dist > fmm_cutoff:
            action = self._fmm_action((rx, ry, ryaw), self.target_xy)
        else:
            action = self._reactive_action(rx, ry, ryaw, self.target_xy)
        self._send(action)
        self.nav_steps += 1

    # ----------------------------- VLM plumbing ---------------------------
    def _vlm_ready(self) -> bool:
        if not self.vlm_client.service_is_ready():
            self.get_logger().info(
                f"VLM service not yet available", throttle_duration_sec=2.0)
            return False
        return True

    def _send_vlm(self, mode: int, user_prompt: str, tokens: str, image: Image):
        req = VLMQuery.Request()
        req.mode = mode
        req.image = image
        req.user_prompt = user_prompt
        req.user_prompt2 = ''
        req.cot_pred1 = ''
        req.return_string_probabilities = tokens
        self.vlm_future = self.vlm_client.call_async(req)
        self.vlm_call_started_at = self._now()

    def _poll_vlm_future(self):
        if not self.vlm_future.done():
            elapsed = self._now() - (self.vlm_call_started_at or self._now())
            if elapsed > self.vlm_timeout:
                self.get_logger().warn(
                    f"VLM call timed out after {elapsed:.1f}s — cancelling")
                try:
                    self.vlm_future.cancel()
                except Exception:
                    pass
                self.vlm_future = None
                self._on_vlm_failure('timeout')
            return
        result = None
        try:
            result = self.vlm_future.result()
        except Exception as e:
            self.get_logger().error(f"VLM future raised: {e}")
        self.vlm_future = None
        if result is None or not getattr(result, 'ok', False):
            err = (getattr(result, 'error', '') or 'no result') if result \
                  else 'no result'
            self._on_vlm_failure(err)
            return

        self.vlm_fail_count = 0
        if self.state == State.AWAITING_PERCEPTION:
            self._on_perception_result(result)
        else:
            self.get_logger().warn(
                f"VLM result arrived in unexpected state {self.state.name}")

    def _on_vlm_failure(self, reason: str):
        self.vlm_fail_count += 1
        self.get_logger().warn(
            f"VLM call failed ({self.vlm_fail_count}/{self.vlm_fail_max}): "
            f"{reason}")
        if self.vlm_fail_count >= self.vlm_fail_max:
            self._abort(f'vlm_failure_threshold ({self.vlm_fail_max}): {reason}')
            return
        self._begin_scan()

    def _on_perception_result(self, result):
        # Scores correspond to vlm_perception_tokens (e.g., 'Yes,No'); index 0 = Yes.
        p_yes = result.scores[0] if len(result.scores) >= 1 else 0.0
        text = (result.response or '').strip().lower()
        self.get_logger().info(
            f"VLM perception: P(Yes)={p_yes:.2f} text={text[:40]!r}")

        is_hit = (p_yes >= self.percep_thresh) or text.startswith('yes')
        if is_hit:
            self.consecutive_yes += 1
            if self.consecutive_yes >= self.percep_required:
                if self.target_xy is not None:
                    self.get_logger().info(
                        f"PERCEPTION HIT — pursuing /map/targets centroid")
                    self.state = State.PURSUING
                else:
                    # VLM sees it but the mapper hasn't fused it yet.
                    # Nudge forward (override the default step) and rescan.
                    self.get_logger().info(
                        "PERCEPTION HIT but no /map/targets yet — "
                        "nudging forward and re-scanning")
                    self.consecutive_yes = 0
                    self._send(DiscreteCmd.MOVE_FORWARD,
                               override=self.fwd_nudge_d)
                    self.nav_steps += 1
                    self.state = State.MOVING
            else:
                self.get_logger().info(
                    f"YES streak {self.consecutive_yes}/{self.percep_required} "
                    f"— another scan to confirm")
                self._begin_scan()
        else:
            # NO verdict → frontier-driven exploration step.
            self.consecutive_yes = 0
            if self._select_frontier_goal():
                self.state = State.MOVING_TO_FRONTIER
            else:
                # No reachable frontiers and no occupancy yet → rescan or
                # if mapper has had time, declare exploration complete.
                if self.latest_occ is None:
                    self._begin_scan()
                else:
                    self._finish('exploration_complete: no reachable frontiers '
                                 f'and {self.goal_class} not detected')

    # ----------------------------- action plumbing ------------------------
    def _send(self, action_id: int, override: float = 0.0):
        msg = DiscreteCmd()
        msg.action = int(action_id)
        msg.override_param = float(override)
        self.cmd_pub.publish(msg)
        self.expecting_status_for = int(action_id)

    def _on_action_completed(self, action_id: int, success: bool):
        # Bridge from one state's action result into the next state.
        if self.state == State.STANDING and action_id == DiscreteCmd.STAND_UP:
            if success:
                self._begin_wait_mapper()
            else:
                self._abort('stand_up_failed')
            return
        if self.state == State.SCANNING:
            self.scan_done += 1
            return
        if self.state == State.MOVING:
            # After a one-shot forward nudge, settle and rescan.
            self._begin_scan()
            return
        if self.state == State.MOVING_TO_FRONTIER:
            # The frontier tick will issue the next turn/forward command;
            # nothing to bridge here.
            return
        if self.state == State.PURSUING:
            return

    # ----------------------------- terminal -------------------------------
    def _finish(self, reason: str):
        self._publish_action(DiscreteCmd.STOP)
        self._publish_action(DiscreteCmd.STAND_DOWN)
        self.done_pub.publish(String(data=f'success: {reason}'))
        self.get_logger().info(
            f"nav_orchestrator DONE: {reason} (STOP + STAND_DOWN sent)")
        self.state = State.DONE
        self._schedule_shutdown()

    def _abort(self, reason: str):
        self._fail_terminal(reason, send_stand_down=self.stand_down_abt)

    def _fail_terminal(self, reason: str, send_stand_down: bool):
        self.state = State.FAILED
        self._publish_action(DiscreteCmd.STOP)
        if send_stand_down:
            self._publish_action(DiscreteCmd.STAND_DOWN)
            note = ' (STOP + STAND_DOWN sent)'
        else:
            note = ' (STOP sent)'
        self.done_pub.publish(String(data=f'failed: {reason}'))
        self.get_logger().error(f"nav_orchestrator FAILED: {reason}{note}")
        self._schedule_shutdown()

    def _publish_action(self, action_id: int):
        m = DiscreteCmd()
        m.action = int(action_id)
        m.override_param = 0.0
        self.cmd_pub.publish(m)

    def _schedule_shutdown(self):
        if self.shutdown_delay <= 0:
            return
        def _do_shutdown():
            try:
                rclpy.try_shutdown()
            except Exception:
                pass
        self.create_timer(self.shutdown_delay, _do_shutdown)

    # ----------------------------- helpers --------------------------------
    def _lookup_pose(self):
        t = self.tf_buffer.lookup_transform(
            self.world_frame, self.robot_frame, Time(),
            timeout=Duration(seconds=0.1))
        # Reject stale transforms — if Vicon loses tracking the buffer
        # keeps returning the last-known pose, which causes the robot to
        # spin in place endlessly.
        stamp_sec = t.header.stamp.sec + t.header.stamp.nanosec * 1e-9
        age = self._now() - stamp_sec
        if age > self.tf_max_age:
            raise RuntimeError(
                f'TF stale: age={age:.2f}s > max={self.tf_max_age}s')
        tr, rot = t.transform.translation, t.transform.rotation
        return tr.x, tr.y, quat_to_yaw(rot.x, rot.y, rot.z, rot.w)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # ----------------------------- shutdown -------------------------------
    def destroy_node(self):
        try:
            if self.state in (State.SCANNING, State.MOVING,
                              State.MOVING_TO_FRONTIER, State.PURSUING,
                              State.STANDING, State.WAITING_MAPPER,
                              State.AWAITING_PERCEPTION):
                self._publish_action(DiscreteCmd.STOP)
                if self.stand_down_abt:
                    self._publish_action(DiscreteCmd.STAND_DOWN)
        except Exception:
            pass
        return super().destroy_node()


def main():
    rclpy.init()
    node = NavOrchestratorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
