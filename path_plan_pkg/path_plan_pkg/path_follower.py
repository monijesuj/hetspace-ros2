

import numpy as np
from geometry_msgs.msg import PoseStamped, Twist, Transform
from std_msgs.msg import String
from nav_msgs.msg import Path
from tf_transformations import euler_from_quaternion, quaternion_from_euler
import toppra as ta
import toppra.constraint as constraint
import toppra.algorithm as algo
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from builtin_interfaces.msg import Duration


class Go1TrajectoryController(Node):

    def __init__(self):
        super().__init__('go1_trajectory_controller')

        self.load_parameters()

        self.path_ready = False
        self.current_path = None
        self.current_pose = np.zeros(3)
        self.current_yaw = 0.0
        self.prev_curvature = 0.0

        self.is_moving = False
        self.trajectory_start_time = None
        self.current_trajectory = None
        self.trajectory_duration = 0.0

        self.qos_reliable = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            depth=10
        )
        self.qos_best_effort = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            depth=10
        )

        self.path_subscriber = self.create_subscription(
            Path,
            self.path_goal_topic,
            self.path_callback,
            self.qos_reliable
        )

        self.cmd_vel_publisher = self.create_publisher(
            Twist,
            self.cmd_vel_topic,
            self.qos_reliable
        )

        self.trajectory_status_pub = self.create_publisher(
            String,
            self.trajectory_status_topic,
            self.qos_reliable
        )

        self.control_timer = None

        self.get_logger().info("Go1 Trajectory Controller initialized")
        self.get_logger().info("Open-loop trajectory execution mode")
        self.get_logger().info(
            f"Waiting for path goals on {self.path_goal_topic} topic...")

    def load_parameters(self):
        """
        Load all parameters from ROS2 parameter server
        """

        self.declare_parameter('path_goal_topic', '/path_goal')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('trajectory_status_topic', '/trajectory_status')

        self.declare_parameter('max_linear_vel', 1.0)
        self.declare_parameter('max_angular_vel', 1.0)
        self.declare_parameter('max_linear_acc', 2.0)
        self.declare_parameter('max_angular_acc', 3.0)

        self.declare_parameter('max_vertical_vel', 0.5)
        self.declare_parameter('max_vertical_acc', 1.0)

        self.declare_parameter('control_frequency', 50)

        self.declare_parameter('toppra_parametrizer', 'ParametrizeConstAccel')
        self.declare_parameter('path_interpolation_points', 200)

        self.declare_parameter('yaw_control_enabled', True)
        self.declare_parameter('min_velocity_for_yaw', 0.1)
        self.declare_parameter('yaw_smoothing_factor', 0.1)

        self.declare_parameter('curvature_smoothing_factor', 0.1)

        self.path_goal_topic = self.get_parameter('path_goal_topic').value
        self.cmd_vel_topic = self.get_parameter('cmd_vel_topic').value
        self.odom_topic = self.get_parameter('odom_topic').value
        self.trajectory_status_topic = self.get_parameter(
            'trajectory_status_topic').value

        self.max_linear_vel = self.get_parameter('max_linear_vel').value
        self.max_angular_vel = self.get_parameter('max_angular_vel').value
        self.max_linear_acc = self.get_parameter('max_linear_acc').value
        self.max_angular_acc = self.get_parameter('max_angular_acc').value
        self.max_vertical_vel = self.get_parameter('max_vertical_vel').value
        self.max_vertical_acc = self.get_parameter('max_vertical_acc').value
        self.control_frequency = self.get_parameter('control_frequency').value
        self.toppra_parametrizer = self.get_parameter(
            'toppra_parametrizer').value
        self.path_interpolation_points = self.get_parameter(
            'path_interpolation_points').value
        self.yaw_control_enabled = self.get_parameter(
            'yaw_control_enabled').value
        self.min_velocity_for_yaw = self.get_parameter(
            'min_velocity_for_yaw').value
        self.yaw_smoothing_factor = self.get_parameter(
            'yaw_smoothing_factor').value
        self.curvature_smoothing_factor = self.get_parameter(
            'curvature_smoothing_factor').value

        self.get_logger().info("Loaded parameters:")
        self.get_logger().info(
            f"  Topics: {self.path_goal_topic}, {self.cmd_vel_topic}, {self.odom_topic}")
        self.get_logger().info(
            f"  Max linear vel: {self.max_linear_vel:.2f} m/s, acc: {self.max_linear_acc:.2f} m/s²")
        self.get_logger().info(
            f"  Max angular vel: {self.max_angular_vel:.2f} rad/s, acc: {self.max_angular_acc:.2f} rad/s²")
        self.get_logger().info(
            f"  Control frequency: {self.control_frequency} Hz")
        self.get_logger().info(
            f"  Yaw control enabled: {self.yaw_control_enabled}")
        self.get_logger().info(
            f"  Curvature smoothing: {self.curvature_smoothing_factor}")

    def path_callback(self, msg):
        """
        Callback for receiving new path goals
        """
        if self.is_moving:
            self.get_logger().warn("Already executing a trajectory. Ignoring new path.")
            return

        self.get_logger().info(
            f"Received new path with {len(msg.poses)} points")

        path_points = []
        for pose_stamped in msg.poses:
            point = np.array([
                pose_stamped.pose.position.x,
                pose_stamped.pose.position.y,
                pose_stamped.pose.position.z
            ])
            path_points.append(point)

        self.current_path = np.array(path_points)

        self.prev_curvature = 0.0

        self.desired_yaws = self.compute_path_yaws(self.current_path)

        self.execute_trajectory()

    def compute_path_yaws(self, path):
        """
        Compute desired yaw angles along the path based on direction of motion
        """
        yaws = np.zeros(len(path))

        for i in range(len(path)):
            if i == 0:

                if len(path) > 1:
                    dx = path[1, 0] - path[0, 0]
                    dy = path[1, 1] - path[0, 1]
                else:
                    dx, dy = 1.0, 0.0
            elif i == len(path) - 1:

                dx = path[i, 0] - path[i-1, 0]
                dy = path[i, 1] - path[i-1, 1]
            else:

                dx_back = path[i, 0] - path[i-1, 0]
                dy_back = path[i, 1] - path[i-1, 1]
                dx_forward = path[i+1, 0] - path[i, 0]
                dy_forward = path[i+1, 1] - path[i, 1]

                dx = 0.3 * dx_back + 0.7 * dx_forward
                dy = 0.3 * dy_back + 0.7 * dy_forward

            if np.sqrt(dx**2 + dy**2) > 1e-6:
                yaws[i] = np.arctan2(dy, dx)
            else:

                yaws[i] = yaws[i-1] if i > 0 else 0.0

        return yaws

    def get_desired_yaw(self, current_time, desired_vel):
        """
        Get desired yaw based on current position in trajectory
        """
        if not self.yaw_control_enabled:
            return 0.0

        vel_norm = np.linalg.norm(desired_vel[:2])
        if vel_norm > self.min_velocity_for_yaw:

            desired_yaw = np.arctan2(desired_vel[1], desired_vel[0])
        else:

            if hasattr(self, 'desired_yaws'):

                path_index = int(
                    (current_time / self.trajectory_duration) * len(self.desired_yaws))
                path_index = np.clip(path_index, 0, len(self.desired_yaws) - 1)
                desired_yaw = self.desired_yaws[path_index]
            else:
                desired_yaw = self.current_yaw

        return desired_yaw

    def execute_trajectory(self):
        """
        Generate and execute trajectory using TOPPRA (open-loop)
        """
        if self.current_path is None or len(self.current_path) < 2:
            self.get_logger().error("Invalid path received")
            return

        try:

            ss = np.linspace(0, 1, self.current_path.shape[0])
            path = ta.SplineInterpolator(ss, self.current_path)

            path_length = 0
            for i in range(1, len(self.current_path)):
                path_length += np.linalg.norm(
                    self.current_path[i] - self.current_path[i-1])

            self.get_logger().info(
                f"Path info: {len(self.current_path)} points, approx length: {path_length:.2f}m")

            vlim = np.array([
                [-self.max_linear_vel, self.max_linear_vel],
                [-self.max_linear_vel, self.max_linear_vel],
                [-self.max_vertical_vel, self.max_vertical_vel]
            ])
            alim = np.array([
                [-self.max_linear_acc, self.max_linear_acc],
                [-self.max_linear_acc, self.max_linear_acc],
                [-self.max_vertical_acc, self.max_vertical_acc]
            ])

            pc_vel = constraint.JointVelocityConstraint(vlim)
            pc_acc = constraint.JointAccelerationConstraint(alim)

            instance = algo.TOPPRA(
                [pc_vel, pc_acc], path, parametrizer=self.toppra_parametrizer)
            jnt_traj = instance.compute_trajectory(0, 0)

            if jnt_traj is None:
                self.get_logger().error("TOPPRA failed to compute trajectory")
                return

            self.trajectory_duration = jnt_traj.duration
            self.trajectory_start_time = self.get_clock().now()
            self.is_moving = True

            self.current_trajectory = jnt_traj

            sample_times = np.linspace(0, self.trajectory_duration, 5)
            self.get_logger().info("Trajectory samples:")
            for t in sample_times:
                pos = jnt_traj(t, 0)
                self.get_logger().info(
                    f"  t={t:.2f}s: pos=({pos[0]:.2f}, {pos[1]:.2f})")

            self.get_logger().info(
                f"Trajectory computed successfully. Duration: {self.trajectory_duration:.2f} seconds")

            status_msg = String()
            status_msg.data = "EXECUTING"
            self.trajectory_status_pub.publish(status_msg)

            if self.control_timer:
                self.control_timer.cancel()

            self.control_timer = self.create_timer(
                1.0 / self.control_frequency,
                self.control_callback
            )

        except Exception as e:
            self.get_logger().error(
                f"Error in trajectory generation: {str(e)}")
            self.is_moving = False

    def control_callback(self):
        """
        Control callback for open-loop trajectory execution
        """
        if not self.is_moving or self.current_trajectory is None:
            return

        current_time = (self.get_clock().now() -
                        self.trajectory_start_time).nanoseconds / 1e9

        if int(current_time * 5) > int((current_time - 0.2) * 5):
            progress = (current_time / self.trajectory_duration) * \
                100 if self.trajectory_duration > 0 else 0
            desired_pos = self.current_trajectory(current_time, 0)
            desired_vel = self.current_trajectory(current_time, 1)

            self.get_logger().info(
                f"Time: {current_time:.2f}s/{self.trajectory_duration:.2f}s "
                f"Progress: {progress:.1f}% "
                f"Pos: ({desired_pos[0]:.2f}, {desired_pos[1]:.2f}) "
                f"Vel: ({desired_vel[0]:.2f}, {desired_vel[1]:.2f})"
            )

        if current_time > self.trajectory_duration:

            self.get_logger().info(
                f"Trajectory completed at {current_time:.2f}s (duration: {self.trajectory_duration:.2f}s)")
            self.stop_robot()

            status_msg = String()
            status_msg.data = "COMPLETED"
            self.trajectory_status_pub.publish(status_msg)

            self.get_logger().info("Trajectory execution completed")
            self.cleanup_trajectory()
            return

        desired_vel = self.current_trajectory(current_time, 1)

        cmd_vel = self.compute_velocity_command_open_loop(
            current_time, desired_vel)

        self.cmd_vel_publisher.publish(cmd_vel)

    def compute_velocity_command_open_loop(self, current_time, desired_vel):
        """
        Robust unicycle control for general path following with curvature
        """
        cmd_vel = Twist()

        desired_vel_2d = desired_vel[:2]
        desired_acc_2d = self.current_trajectory(current_time, 2)[:2]

        desired_linear_vel = np.linalg.norm(desired_vel_2d)

        if desired_linear_vel > self.min_velocity_for_yaw and self.yaw_control_enabled:

            velocity_norm = np.linalg.norm(desired_vel_2d)
            acceleration_norm = np.linalg.norm(desired_acc_2d)

            if velocity_norm > 1e-6 and acceleration_norm > 1e-6:

                v_hat = desired_vel_2d / velocity_norm
                a_hat = desired_acc_2d / acceleration_norm

                tangential_component = np.dot(desired_acc_2d, v_hat) * v_hat
                normal_acc_vector = desired_acc_2d - tangential_component
                normal_acc_magnitude = np.linalg.norm(normal_acc_vector)

                cross_product = np.cross(desired_vel_2d, desired_acc_2d)
                turn_direction = 1.0 if cross_product >= 0 else -1.0

                curvature = turn_direction * \
                    normal_acc_magnitude / (velocity_norm**2 + 1e-9)

                curvature = self.curvature_smoothing_factor * curvature + \
                    (1 - self.curvature_smoothing_factor) * self.prev_curvature
                self.prev_curvature = curvature

                desired_angular_vel = desired_linear_vel * curvature

            else:
                desired_angular_vel = 0.0
        else:
            desired_angular_vel = 0.0

        cmd_vel.linear.x = float(
            np.clip(desired_linear_vel, -self.max_linear_vel, self.max_linear_vel))
        cmd_vel.angular.z = float(
            np.clip(desired_angular_vel, -self.max_angular_vel, self.max_angular_vel))
        cmd_vel.linear.z = float(desired_vel[2])

        return cmd_vel

    def normalize_angle(self, angle):
        """
        Normalize angle to [-pi, pi]
        """
        while angle > np.pi:
            angle -= 2.0 * np.pi
        while angle < -np.pi:
            angle += 2.0 * np.pi
        return angle

    def stop_robot(self):
        """
        Stop the robot by publishing zero velocity
        """
        cmd_vel = Twist()
        self.cmd_vel_publisher.publish(cmd_vel)
        self.get_logger().info("Robot stopped")

    def cleanup_trajectory(self):
        """
        Clean up trajectory execution
        """
        self.is_moving = False
        self.current_trajectory = None
        self.prev_curvature = 0.0
        if self.control_timer:
            self.control_timer.cancel()
            self.control_timer = None

    def emergency_stop(self):
        """
        Emergency stop function
        """
        self.get_logger().warn("EMERGENCY STOP")
        self.stop_robot()
        self.cleanup_trajectory()

        status_msg = String()
        status_msg.data = "STOPPED"
        self.trajectory_status_pub.publish(status_msg)

    def destroy_node(self):
        """
        Cleanup on node destruction
        """
        self.stop_robot()
        if self.control_timer:
            self.control_timer.cancel()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)

    try:
        controller = Go1TrajectoryController()
        rclpy.spin(controller)
    except KeyboardInterrupt:
        pass
    finally:
        controller.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
