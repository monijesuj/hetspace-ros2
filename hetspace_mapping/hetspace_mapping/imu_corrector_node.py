#!/usr/bin/env python3
"""Rotate a Unitree IMU (FRD body) message into ROS FLU body convention.

Unitree Go1/Go2/B1 publish IMU data in the robot body frame with
Forward-Right-Down axes (FRD), matching their SDK internals. ROS / RTAB-Map
expect Forward-Left-Up (FLU) per REP-103, so the raw message has gravity
on -Z instead of +Z — which a downstream VIO will happily interpret as the
dog walking on the ceiling. This node:

  - subscribes to the raw IMU topic,
  - rotates linear_acceleration, angular_velocity, and orientation by the
    FRD->FLU 180°-about-X rotation,
  - rotates the 3x3 covariance blocks too (R C R^T),
  - republishes with a FLU frame_id (default: imu_link).

A static_transform_publisher does NOT achieve this: TF rotates *frames*,
not the floats inside sensor_msgs/Imu.
"""
from __future__ import annotations

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu


# name -> (3x3 body-vector rotation, (x,y,z,w) right-multiplied to orientation)
_ROTATIONS = {
    'identity':   (np.eye(3),                    np.array([0.0, 0.0, 0.0, 1.0])),
    # 180° about X: flips Y and Z. Same matrix for FRD<->FLU body and
    # NED<->ENU world (common Unitree case).
    'frd_to_flu': (np.diag([1.0, -1.0, -1.0]),   np.array([1.0, 0.0, 0.0, 0.0])),
    'ned_to_enu': (np.diag([1.0, -1.0, -1.0]),   np.array([1.0, 0.0, 0.0, 0.0])),
    # 90° about Z (yaw), in case a driver is NWU instead of FRD.
    'nwu_to_enu': (np.array([[0.0, -1.0, 0.0],
                             [1.0,  0.0, 0.0],
                             [0.0,  0.0, 1.0]]),
                   np.array([0.0, 0.0, np.sin(np.pi/4), np.cos(np.pi/4)])),
}


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of (x, y, z, w) quaternions."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


class ImuCorrector(Node):
    def __init__(self):
        super().__init__('imu_corrector')
        self.declare_parameters(namespace='', parameters=[
            ('input_topic',     '/imu'),
            ('output_topic',    '/imu/corrected'),
            ('output_frame_id', 'imu_link'),
            # Axis remap applied to vectors and (via right-multiply) to the
            # orientation quaternion. 'frd_to_flu' matches Unitree defaults.
            ('rotation_mode',   'frd_to_flu'),
            # If the driver publishes zeros for orientation (no attitude
            # estimator available on the hardware), emit identity instead.
            ('synthesize_identity_if_zero', True),
            # Mark orientation as "unknown" per REP-145 (cov[0] = -1) so
            # RTAB-Map ignores the orientation channel and uses only gyro +
            # accel for gravity alignment. Set True if the Unitree driver's
            # orientation estimate is unreliable (common on walking robots).
            ('ignore_orientation', False),
        ])
        p = self.get_parameter
        in_topic = p('input_topic').value
        out_topic = p('output_topic').value
        self.out_frame = p('output_frame_id').value
        mode = p('rotation_mode').value
        self.fill_identity = bool(p('synthesize_identity_if_zero').value)
        self.ignore_orient = bool(p('ignore_orientation').value)

        if mode not in _ROTATIONS:
            raise ValueError(f"Unknown rotation_mode '{mode}'; "
                             f"choose from {list(_ROTATIONS)}")
        self._R, self._q_delta = _ROTATIONS[mode]

        # BEST_EFFORT matches typical sensor driver QoS; keeps latency low.
        qos = QoSProfile(depth=50)
        qos.reliability = ReliabilityPolicy.BEST_EFFORT

        self.pub = self.create_publisher(Imu, out_topic, qos)
        self.sub = self.create_subscription(Imu, in_topic, self._cb, qos)

        self.get_logger().info(
            f"imu_corrector: {in_topic} -> {out_topic} "
            f"(mode={mode}, frame_id={self.out_frame}, "
            f"ignore_orientation={self.ignore_orient})"
        )

    def _cb(self, msg: Imu):
        out = Imu()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.out_frame

        # --- rotate body-frame vectors ---
        av = self._R @ np.array([
            msg.angular_velocity.x,
            msg.angular_velocity.y,
            msg.angular_velocity.z,
        ])
        la = self._R @ np.array([
            msg.linear_acceleration.x,
            msg.linear_acceleration.y,
            msg.linear_acceleration.z,
        ])
        (out.angular_velocity.x,
         out.angular_velocity.y,
         out.angular_velocity.z) = av.tolist()
        (out.linear_acceleration.x,
         out.linear_acceleration.y,
         out.linear_acceleration.z) = la.tolist()

        # --- rotate orientation quaternion: q_new = q_old (x) q_delta ---
        q = np.array([
            msg.orientation.x, msg.orientation.y,
            msg.orientation.z, msg.orientation.w,
        ])
        if np.linalg.norm(q) > 1e-6:
            q_new = _quat_mul(q, self._q_delta)
            q_new /= np.linalg.norm(q_new) + 1e-12
            (out.orientation.x, out.orientation.y,
             out.orientation.z, out.orientation.w) = q_new.tolist()
        elif self.fill_identity:
            out.orientation.w = 1.0
        # else: leave zeros; downstream should check norm.

        # --- covariance: C' = R C R^T; preserve REP-145 "unknown" (-1) ---
        out.angular_velocity_covariance = self._rot_cov(msg.angular_velocity_covariance)
        out.linear_acceleration_covariance = self._rot_cov(msg.linear_acceleration_covariance)
        if self.ignore_orient:
            # REP-145: cov[0] = -1 flags the whole block as unknown.
            oc = [0.0] * 9
            oc[0] = -1.0
            out.orientation_covariance = tuple(oc)
        else:
            out.orientation_covariance = self._rot_cov(msg.orientation_covariance)

        self.pub.publish(out)

    def _rot_cov(self, cov):
        # REP-145: cov[0] == -1 means "unknown" — pass through unchanged.
        if cov[0] < 0.0:
            return cov
        C = np.array(cov, dtype=np.float64).reshape(3, 3)
        return tuple((self._R @ C @ self._R.T).flatten().tolist())


def main():
    rclpy.init()
    node = ImuCorrector()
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
