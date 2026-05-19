#!/usr/bin/env python3
"""Naive go-to-object demo node with safety watchdogs.

State machine:
    PRECHECK  -> verify TF (world->robot) resolves; abort if it never does.
    STANDING  -> issue STAND_UP, wait for SUCCESS.
    NAVIGATING-> drive toward closest detected `goal_class` instance until
                 distance(target) <= stop_distance_m AND
                 |heading error|  <= facing_tolerance_rad.
    DONE      -> success terminal; publishes success on /goto_object/done.
    FAILED    -> failure terminal; publishes failure + sends STOP, STAND_DOWN.

Safety:
    - Pre-flight TF check blocks motion until Vicon is producing pose.
    - In-mission TF watchdog: tf_failure_threshold consecutive failures abort.
    - Action watchdog: action_failure_threshold consecutive controller-FAILEDs abort.
    - Any unhandled exception in the tick aborts.
    - destroy_node + SIGINT path send STOP + STAND_DOWN before shutdown.

Target selection: the mapper does not currently emit per-track confidence,
so we pick the closest /map/targets cylinder marker in namespace
'target_<goal_class>'. Plumb confidence through if better arbitration is
needed.
"""
from __future__ import annotations

import math
from enum import IntEnum

import rclpy
import tf2_ros
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from hetspace_discrete_ctrl.msg import ActionStatus, DiscreteCmd


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    return math.atan2(2 * (qw * qz + qx * qy),
                      1 - 2 * (qy * qy + qz * qz))


class State(IntEnum):
    PRECHECK = 0
    STANDING = 1
    NAVIGATING = 2
    DONE = 3
    FAILED = 4


class GotoObjectNode(Node):
    def __init__(self):
        super().__init__('goto_object_node')

        self.declare_parameters(namespace='', parameters=[
            ('goal_class',              'chair'),
            ('stop_distance_m',         1.0),
            ('facing_tolerance_rad',    0.35),  # ~20°
            ('turn_threshold_rad',      0.26),  # ~15° (= turn_small_rad)
            ('world_frame',             'map'),
            ('robot_frame',             'vicon/unitree'),
            ('decision_period_s',       0.2),
            ('max_steps',               100),
            ('max_time_s',              120.0),
            ('issue_stand_up',          True),

            # Safety
            ('pre_flight_timeout_s',    5.0),   # max wait for first TF
            ('tf_failure_threshold',    5),     # consecutive failures -> abort
            ('action_failure_threshold', 2),    # consecutive ActionStatus.FAILED -> abort
            ('stand_down_on_abort',     True),  # send STAND_DOWN on FAILED
            ('shutdown_after_done_s',   2.0),   # process exit delay after terminal state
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
        self.pre_flight_to   = float(p('pre_flight_timeout_s').value)
        self.tf_fail_max     = int(p('tf_failure_threshold').value)
        self.act_fail_max    = int(p('action_failure_threshold').value)
        self.stand_down_abt  = bool(p('stand_down_on_abort').value)
        self.shutdown_delay  = float(p('shutdown_after_done_s').value)
        self.target_ns       = f'target_{self.goal_class}'

        self.tf_buffer   = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.cmd_pub  = self.create_publisher(DiscreteCmd, '/cmd/discrete_action', 1)
        self.done_pub = self.create_publisher(String, '/goto_object/done', 1)
        self.create_subscription(MarkerArray,  '/map/targets', self._on_targets, 1)
        self.create_subscription(ActionStatus, '/ctrl/status', self._on_status, 10)

        self.target_xy: tuple[float, float] | None = None
        self.target_radius: float = 0.0
        self.expecting_status_for: int | None = None
        self.tf_fail_count = 0
        self.act_fail_count = 0
        self.steps = 0
        self.start_t = self._now()
        self.state = State.PRECHECK

        self.create_timer(float(p('decision_period_s').value), self._tick_safe)
        self.get_logger().info(
            f"goto_object ready | goal='{self.goal_class}' | "
            f"stop_d={self.stop_d}m | facing_tol={math.degrees(self.facing_tol):.0f}° | "
            f"world={self.world_frame} body={self.robot_frame} | "
            f"safety: tf_fail<={self.tf_fail_max} act_fail<={self.act_fail_max} "
            f"stand_down_on_abort={self.stand_down_abt}"
        )
        self.get_logger().info(
            f"PRECHECK: waiting for TF ({self.world_frame} -> {self.robot_frame}) "
            f"up to {self.pre_flight_to}s before any motion."
        )

    # ----------------------------- subscribers ----------------------------
    def _on_targets(self, msg: MarkerArray):
        if self.state in (State.DONE, State.FAILED):
            return
        try:
            rx, ry, _ = self._lookup_pose()
        except Exception:
            rx = ry = 0.0  # pre-pose: pick the geometrically nearest anyway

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
        if self.expecting_status_for is not None:
            return  # waiting for current action to complete
        if self._now() - self.start_t > self.max_time:
            self._abort('max_time exceeded'); return
        if self.steps >= self.max_steps:
            self._abort('max_steps exceeded'); return

        if self.state == State.PRECHECK:
            self._precheck_step(); return
        if self.state == State.STANDING:
            self.state = State.NAVIGATING
            # fall through and decide a navigation step this tick
        if self.state == State.NAVIGATING:
            self._navigate_step()

    def _precheck_step(self):
        try:
            self._lookup_pose()
        except Exception as e:
            elapsed = self._now() - self.start_t
            if elapsed > self.pre_flight_to:
                self.get_logger().error(
                    f"PRECHECK timeout: TF never resolved in "
                    f"{self.pre_flight_to}s — refusing to move. ({e})")
                # Pre-flight failure: do NOT issue STAND_DOWN (robot never moved).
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
            self.state = State.NAVIGATING

    def _navigate_step(self):
        if self.target_xy is None:
            self.get_logger().info(
                f"waiting for first '{self.goal_class}' detection",
                throttle_duration_sec=2.0)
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
            f"target=({ox:+.2f},{oy:+.2f}) r={self.target_radius:.2f}m "
            f"robot=({rx:+.2f},{ry:+.2f},{math.degrees(ryaw):+.0f}°) "
            f"dist={dist:.2f}m border_dist={border_dist:.2f}m "
            f"hdg_err={math.degrees(heading_err):+.0f}°"
        )

        if border_dist <= self.stop_d and abs(heading_err) <= self.facing_tol:
            self._finish(f'reached (border_dist={border_dist:.2f}m, '
                         f'hdg_err={math.degrees(heading_err):.0f}°)')
            return

        if abs(heading_err) > self.turn_th:
            action = (DiscreteCmd.TURN_LEFT_SMALL if heading_err > 0
                      else DiscreteCmd.TURN_RIGHT_SMALL)
        else:
            action = DiscreteCmd.MOVE_FORWARD
        self._send(action)
        self.steps += 1

    # ----------------------------- helpers --------------------------------
    def _send(self, action_id: int, override: float = 0.0):
        msg = DiscreteCmd()
        msg.action = int(action_id)
        msg.override_param = float(override)
        self.cmd_pub.publish(msg)
        self.expecting_status_for = int(action_id)

    def _finish(self, reason: str):
        self._send(DiscreteCmd.STOP)
        self.done_pub.publish(String(data=f'success: {reason}'))
        self.get_logger().info(f"goto_object DONE: {reason}")
        self.state = State.DONE
        self._schedule_shutdown()

    def _abort(self, reason: str):
        """In-mission failure: stop motion and (optionally) lie down."""
        self._fail_terminal(reason, send_stand_down=self.stand_down_abt)

    def _fail_terminal(self, reason: str, send_stand_down: bool):
        self.state = State.FAILED  # set first so subscribers stop reacting
        # Always send STOP. The controller honors it in any state.
        self._publish_action(DiscreteCmd.STOP)
        if send_stand_down:
            # Controller change: STAND_DOWN preempts EXECUTING.
            self._publish_action(DiscreteCmd.STAND_DOWN)
            note = ' (STOP + STAND_DOWN sent)'
        else:
            note = ' (STOP sent)'
        self.done_pub.publish(String(data=f'failed: {reason}'))
        self.get_logger().error(f"goto_object FAILED: {reason}{note}")
        self._schedule_shutdown()

    def _publish_action(self, action_id: int):
        """Direct publish without arming `expecting_status_for` —
        used in shutdown/abort paths where we don't want to gate on status."""
        m = DiscreteCmd()
        m.action = int(action_id)
        m.override_param = 0.0
        self.cmd_pub.publish(m)

    def _schedule_shutdown(self):
        if self.shutdown_delay <= 0:
            return
        # One-shot timer: shut down rclpy so spin() returns and main exits.
        def _do_shutdown():
            try:
                rclpy.try_shutdown()
            except Exception:
                pass
        self.create_timer(self.shutdown_delay, _do_shutdown)

    def _lookup_pose(self):
        t = self.tf_buffer.lookup_transform(
            self.world_frame, self.robot_frame, Time(),
            timeout=Duration(seconds=0.2))
        tr, rot = t.transform.translation, t.transform.rotation
        return tr.x, tr.y, quat_to_yaw(rot.x, rot.y, rot.z, rot.w)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # ----------------------------- shutdown -------------------------------
    def destroy_node(self):
        # Best-effort safety stop on any process exit (Ctrl+C, kill, crash).
        try:
            if self.state == State.NAVIGATING or self.state == State.STANDING:
                self._publish_action(DiscreteCmd.STOP)
                if self.stand_down_abt:
                    self._publish_action(DiscreteCmd.STAND_DOWN)
        except Exception:
            pass
        return super().destroy_node()


def main():
    rclpy.init()
    node = GotoObjectNode()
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
