#!/usr/bin/env python3
"""CLI tester for the HetSpace discrete-action controller.

Examples:
    ros2 run hetspace_discrete_ctrl test_actions.py --action stand_up
    ros2 run hetspace_discrete_ctrl test_actions.py --action move_forward
    ros2 run hetspace_discrete_ctrl test_actions.py --action turn_left_small
    ros2 run hetspace_discrete_ctrl test_actions.py --action move_forward --override 0.5
    ros2 run hetspace_discrete_ctrl test_actions.py --action stop

Publishes a single DiscreteCmd to /cmd/discrete_action and blocks until
/ctrl/status reports SUCCESS or FAILED (or --timeout elapses).
"""
from __future__ import annotations

import argparse
import sys

import rclpy
from rclpy.node import Node

from hetspace_discrete_ctrl.msg import ActionStatus, DiscreteCmd


_NAME_TO_ID = {
    'stop':              DiscreteCmd.STOP,
    'move_forward':      DiscreteCmd.MOVE_FORWARD,
    'move_backward':     DiscreteCmd.MOVE_BACKWARD,
    'turn_left_small':   DiscreteCmd.TURN_LEFT_SMALL,
    'turn_right_small':  DiscreteCmd.TURN_RIGHT_SMALL,
    'turn_left_large':   DiscreteCmd.TURN_LEFT_LARGE,
    'turn_right_large':  DiscreteCmd.TURN_RIGHT_LARGE,
    'stand_up':          DiscreteCmd.STAND_UP,
    'stand_down':        DiscreteCmd.STAND_DOWN,
}

_STATUS_NAME = {
    ActionStatus.IDLE:      'IDLE',
    ActionStatus.EXECUTING: 'EXECUTING',
    ActionStatus.SUCCESS:   'SUCCESS',
    ActionStatus.FAILED:    'FAILED',
}


class _Tester(Node):
    def __init__(self, action_id: int, override: float):
        super().__init__('discrete_action_tester')
        self.cmd_pub = self.create_publisher(
            DiscreteCmd, '/cmd/discrete_action', 1)
        self.status_sub = self.create_subscription(
            ActionStatus, '/ctrl/status', self._on_status, 10)
        self.terminal_status: int | None = None
        self.action_id = int(action_id)
        self.override = float(override)
        # Poll until both endpoints are matched before sending.
        self._pub_timer = self.create_timer(0.05, self._send_once)

    def _send_once(self):
        # Wait until the node is subscribed to our command topic AND we are
        # connected to the node's status publisher — avoids dropping messages
        # during DDS discovery on consecutive fast invocations.
        if self.count_subscribers('/cmd/discrete_action') == 0 \
                or self.count_publishers('/ctrl/status') == 0:
            return
        self._pub_timer.cancel()
        msg = DiscreteCmd()
        msg.action = self.action_id
        msg.override_param = self.override
        self.cmd_pub.publish(msg)
        self.get_logger().info(
            f"sent action={self.action_id} override={self.override}")

    def _on_status(self, msg: ActionStatus):
        name = _STATUS_NAME.get(msg.status, str(msg.status))
        self.get_logger().info(
            f"status={name} last_action={msg.last_action} "
            f"msg='{msg.message}'")
        # Only treat SUCCESS / FAILED that match our action as terminal —
        # ignores the initial IDLE heartbeat from a fresh node.
        if msg.status in (ActionStatus.SUCCESS, ActionStatus.FAILED) \
                and msg.last_action == self.action_id:
            self.terminal_status = int(msg.status)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--action', required=True, choices=sorted(_NAME_TO_ID))
    ap.add_argument('--override', type=float, default=0.0,
                    help='distance (m) for MOVE / angle (rad) for TURN; '
                         '<=0 uses the controller default.')
    ap.add_argument('--timeout', type=float, default=20.0,
                    help='seconds to wait for SUCCESS/FAILED.')
    args = ap.parse_args()

    rclpy.init()
    node = _Tester(_NAME_TO_ID[args.action], args.override)

    deadline_ns = node.get_clock().now().nanoseconds + int(args.timeout * 1e9)
    try:
        while rclpy.ok() and node.terminal_status is None:
            if node.get_clock().now().nanoseconds > deadline_ns:
                node.get_logger().error(
                    f"timeout after {args.timeout}s with no terminal status")
                node.terminal_status = ActionStatus.FAILED
                break
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass

    rc = 0 if node.terminal_status == ActionStatus.SUCCESS else 1
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(rc)


if __name__ == '__main__':
    main()