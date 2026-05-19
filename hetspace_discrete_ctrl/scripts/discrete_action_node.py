#!/usr/bin/env python3
"""HetSpace discrete-action controller for the Unitree quadruped.

Translates atomic high-level commands into Twist streams on /cmd_vel.

Key design points:
  - The Unitree driver auto-zeros velocity if no Twist arrives within 400 ms
    (cmd_vel_reset_timer in unitree_ros.cpp), so we MUST publish continuously
    during execution. Default rate: 20 Hz.
  - State machine: IDLE -> EXECUTING -> (SUCCESS | FAILED) -> IDLE.
  - Open-loop timing by default; an optional /odom subscriber is wired but
    closed-loop logic is gated behind a `closed_loop` parameter so we can
    flip it on later without refactoring.
  - Watchdog timer aborts and zeros velocity if an action overruns its
    expected duration by `watchdog_grace_s`.
  - Velocity ramp on start/stop avoids jerk at the gait controller's input.
"""
from __future__ import annotations

import math
from enum import IntEnum

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Empty

from hetspace_discrete_ctrl.msg import ActionStatus, DiscreteCmd


# QoS matched to the Unitree driver's subscription
# (KeepLast(1), BestEffort) — see unitree_ros.cpp:79.
DRIVER_QOS = QoSProfile(depth=1)
DRIVER_QOS.reliability = ReliabilityPolicy.BEST_EFFORT


class FsmState(IntEnum):
    IDLE = 0
    EXECUTING = 1


class DiscreteActionNode(Node):
    def __init__(self):
        super().__init__('discrete_action_node')

        # --- params -----------------------------------------------------
        self.declare_parameters(namespace='', parameters=[
            # Topics
            ('cmd_topic',         '/cmd/discrete_action'),
            ('cmd_vel_topic',     '/cmd_vel'),
            ('status_topic',      '/ctrl/status'),
            ('odom_topic',        '/odom'),
            ('stand_up_topic',    'stand_up'),
            ('stand_down_topic',  'stand_down'),

            # Velocity envelope (m/s, rad/s). Conservative defaults — tune
            # per robot. The Unitree's gait planner clamps internally too.
            ('linear_velocity',   0.30),
            ('angular_velocity',  0.50),

            # Action magnitudes
            ('move_distance_m',   0.25),
            ('turn_small_rad',    math.radians(15.0)),
            ('turn_large_rad',    math.radians(45.0)),

            # Loop / safety
            ('publish_hz',        20.0),
            ('ramp_time_s',       0.15),  # linear ease-in/ease-out
            ('watchdog_grace_s',  1.5),   # extra time before aborting
            ('post_stop_pulses',  5),     # zero-Twist publishes after stop

            # Future closed-loop hook (open-loop until True)
            ('closed_loop',       False),
        ])
        p = self.get_parameter
        self.lin_v = float(p('linear_velocity').value)
        self.ang_v = float(p('angular_velocity').value)
        self.move_d = float(p('move_distance_m').value)
        self.turn_s = float(p('turn_small_rad').value)
        self.turn_l = float(p('turn_large_rad').value)
        self.publish_hz = float(p('publish_hz').value)
        self.ramp_s = float(p('ramp_time_s').value)
        self.watchdog_grace = float(p('watchdog_grace_s').value)
        self.post_stop_n = int(p('post_stop_pulses').value)
        self.closed_loop = bool(p('closed_loop').value)

        # --- I/O --------------------------------------------------------
        self.cmd_pub = self.create_publisher(
            Twist, p('cmd_vel_topic').value, DRIVER_QOS)
        self.status_pub = self.create_publisher(
            ActionStatus, p('status_topic').value, 1)
        self.stand_up_pub = self.create_publisher(
            Empty, p('stand_up_topic').value, DRIVER_QOS)
        self.stand_down_pub = self.create_publisher(
            Empty, p('stand_down_topic').value, DRIVER_QOS)

        self.cmd_sub = self.create_subscription(
            DiscreteCmd, p('cmd_topic').value, self._on_command, 1)
        self.odom_sub = self.create_subscription(
            Odometry, p('odom_topic').value, self._on_odom, DRIVER_QOS)

        self.create_timer(1.0 / self.publish_hz, self._publish_tick)

        # --- runtime state ---------------------------------------------
        self.state = FsmState.IDLE
        self.current_action: int = DiscreteCmd.STOP
        self.target_lin: float = 0.0
        self.target_ang: float = 0.0
        self.action_start_t: float = 0.0
        self.action_end_t: float = 0.0
        self.deadline_t: float = 0.0
        self.last_odom: Odometry | None = None

        self._publish_status(ActionStatus.IDLE, DiscreteCmd.STOP, '')
        self.get_logger().info(
            f"discrete_action_node ready | lin={self.lin_v} m/s "
            f"ang={self.ang_v} rad/s | publish={self.publish_hz} Hz | "
            f"closed_loop={self.closed_loop}"
        )

    # ----------------------------- callbacks ------------------------------
    def _on_command(self, msg: DiscreteCmd):
        # STOP and STAND_DOWN preempt EXECUTING — they're emergency-safe.
        # Other commands are rejected mid-action to avoid mixing motions.
        PREEMPTIVE = (DiscreteCmd.STOP, DiscreteCmd.STAND_DOWN)
        if self.state == FsmState.EXECUTING and msg.action not in PREEMPTIVE:
            self.get_logger().warn(
                f"Ignoring action {msg.action} while EXECUTING "
                f"(current={self.current_action}). Send STOP first.")
            return

        if msg.action == DiscreteCmd.STOP:
            self._abort('stop_requested', success=True)
            return
        if msg.action == DiscreteCmd.STAND_UP:
            self.stand_up_pub.publish(Empty())
            self._publish_status(ActionStatus.SUCCESS, msg.action, 'stand_up')
            return
        if msg.action == DiscreteCmd.STAND_DOWN:
            if self.state == FsmState.EXECUTING:
                # Zero out velocity first, then issue stand_down.
                self._abort('preempted_by_stand_down', success=True)
            self.stand_down_pub.publish(Empty())
            self._publish_status(ActionStatus.SUCCESS, msg.action, 'stand_down')
            return

        # Compute target Twist + duration for motion actions.
        try:
            lin, ang, dur = self._plan(msg)
        except ValueError as e:
            self.get_logger().error(f"Bad command {msg.action}: {e}")
            self._publish_status(
                ActionStatus.FAILED, msg.action, f'bad command: {e}')
            return

        now = self._now_s()
        self.current_action = int(msg.action)
        self.target_lin = lin
        self.target_ang = ang
        self.action_start_t = now
        self.action_end_t = now + dur
        self.deadline_t = self.action_end_t + self.watchdog_grace
        self.state = FsmState.EXECUTING
        self._publish_status(
            ActionStatus.EXECUTING, msg.action,
            f'lin={lin:.2f} ang={ang:.2f} dur={dur:.2f}s')

    def _on_odom(self, msg: Odometry):
        self.last_odom = msg
        if not self.closed_loop or self.state != FsmState.EXECUTING:
            return
        # Hook for future closed-loop termination. For now we leave the
        # open-loop timer in charge so behavior is identical to closed_loop=False.
        # When you wire this up, the recipe is:
        #   1. Cache start pose on transition IDLE -> EXECUTING.
        #   2. Compare current pose delta against target distance/angle.
        #   3. Call self._finish('reached_target') when threshold met.

    def _publish_tick(self):
        if self.state != FsmState.EXECUTING:
            return

        now = self._now_s()
        if now >= self.deadline_t:
            self.get_logger().error(
                f"Watchdog tripped on action {self.current_action} "
                f"({now - self.action_start_t:.2f}s elapsed)")
            self._abort('watchdog_timeout', success=False)
            return
        if now >= self.action_end_t:
            self._finish('open_loop_complete')
            return

        twist = Twist()
        twist.linear.x = self.target_lin * self._ramp_factor(now)
        twist.angular.z = self.target_ang * self._ramp_factor(now)
        self.cmd_pub.publish(twist)

    # ----------------------------- planning -------------------------------
    def _plan(self, msg: DiscreteCmd):
        """Return (linear_vel, angular_vel, duration_s) for a motion action."""
        ov = float(msg.override_param)

        if msg.action == DiscreteCmd.MOVE_FORWARD:
            d = ov if ov > 0 else self.move_d
            return self.lin_v, 0.0, d / self.lin_v
        if msg.action == DiscreteCmd.MOVE_BACKWARD:
            d = ov if ov > 0 else self.move_d
            return -self.lin_v, 0.0, d / self.lin_v
        if msg.action == DiscreteCmd.TURN_LEFT_SMALL:
            a = ov if ov > 0 else self.turn_s
            return 0.0, +self.ang_v, a / self.ang_v
        if msg.action == DiscreteCmd.TURN_RIGHT_SMALL:
            a = ov if ov > 0 else self.turn_s
            return 0.0, -self.ang_v, a / self.ang_v
        if msg.action == DiscreteCmd.TURN_LEFT_LARGE:
            a = ov if ov > 0 else self.turn_l
            return 0.0, +self.ang_v, a / self.ang_v
        if msg.action == DiscreteCmd.TURN_RIGHT_LARGE:
            a = ov if ov > 0 else self.turn_l
            return 0.0, -self.ang_v, a / self.ang_v
        raise ValueError(f"unknown motion action id {msg.action}")

    # ----------------------------- helpers --------------------------------
    def _ramp_factor(self, now: float) -> float:
        """Trapezoidal ease: 0 -> 1 over ramp_s, hold, 1 -> 0 over ramp_s."""
        if self.ramp_s <= 0.0:
            return 1.0
        elapsed = now - self.action_start_t
        remaining = self.action_end_t - now
        return max(0.0, min(1.0,
            min(elapsed / self.ramp_s, remaining / self.ramp_s, 1.0)))

    def _finish(self, reason: str):
        self._stop_publishing(reason)
        self._publish_status(ActionStatus.SUCCESS, self.current_action, reason)
        self.state = FsmState.IDLE

    def _abort(self, reason: str, success: bool):
        self._stop_publishing(reason)
        status = ActionStatus.SUCCESS if success else ActionStatus.FAILED
        self._publish_status(status, self.current_action, reason)
        self.state = FsmState.IDLE

    def _stop_publishing(self, reason: str):
        # Send several explicit zero-Twist messages. The driver's 400 ms
        # watchdog would catch us anyway, but this is deterministic and
        # also overrides any in-flight ramp-down value.
        zero = Twist()
        for _ in range(max(self.post_stop_n, 1)):
            self.cmd_pub.publish(zero)
        self.get_logger().info(
            f"action {self.current_action} -> stopped ({reason})")

    def _publish_status(self, status: int, action: int, message: str):
        s = ActionStatus()
        s.status = int(status)
        s.last_action = int(action)
        s.message = message
        self.status_pub.publish(s)

    def _now_s(self) -> float:
        t = self.get_clock().now()
        return t.nanoseconds * 1e-9

    # Called by the executor when shutting down — best-effort safety stop.
    def destroy_node(self):
        try:
            self._stop_publishing('shutdown')
        except Exception:
            pass
        return super().destroy_node()


def main():
    rclpy.init()
    node = DiscreteActionNode()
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