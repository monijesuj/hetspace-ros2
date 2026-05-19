#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Quaternion, TransformStamped
from tf2_ros import TransformBroadcaster
import tf_transformations as tf_trans
from tf_transformations import quaternion_multiply, quaternion_about_axis

class OdomTransformer(Node):
    def __init__(self):
        super().__init__('odom_transformer')
        
        # Publishers
        self.corrected_odom_pub = self.create_publisher(Odometry, '/odom_corrected', 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        
        # Subscriber
        self.odom_sub = self.create_subscription(
            Odometry, 
            '/odom', 
            self.odom_callback, 
            10
        )
        
        # Transformation parameters
        # Apply 180-degree rotation around Z-axis to fix the orientation
        self.correction_quaternion = quaternion_about_axis(3.14159, (0, 0, 1))  # 180° around Z
        
        self.get_logger().info("Odom Transformer started - fixing orientation frame")
        self.get_logger().info("Publishing corrected odometry to /odom_corrected")
    
    def odom_callback(self, msg: Odometry):
        """Transform odometry to correct the orientation frame"""
        corrected_odom = Odometry()
        
        # Copy header but update frame_id if needed
        corrected_odom.header = msg.header
        corrected_odom.header.frame_id = 'odom'  # Keep same frame
        corrected_odom.child_frame_id = 'base_link_corrected'
        
        # Position remains the same (only orientation needs correction)
        corrected_odom.pose.pose.position = msg.pose.pose.position
        
        # Apply correction to orientation
        original_quat = [
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y, 
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w
        ]
        
        # Apply 180-degree rotation around Z
        corrected_quat = quaternion_multiply(self.correction_quaternion, original_quat)
        
        corrected_odom.pose.pose.orientation.x = corrected_quat[0]
        corrected_odom.pose.pose.orientation.y = corrected_quat[1]
        corrected_odom.pose.pose.orientation.z = corrected_quat[2]
        corrected_odom.pose.pose.orientation.w = corrected_quat[3]
        
        # Transform twist if needed (linear velocities should be fine, angular might need correction)
        corrected_odom.twist.twist.linear = msg.twist.twist.linear
        
        # For angular velocity, we need to consider the frame transformation
        # Since we're rotating 180° around Z, the angular Z velocity should be the same
        # but X and Y angular velocities would be inverted
        corrected_odom.twist.twist.angular.x = -msg.twist.twist.angular.x
        corrected_odom.twist.twist.angular.y = -msg.twist.twist.angular.y
        corrected_odom.twist.twist.angular.z = msg.twist.twist.angular.z
        
        # Copy covariance matrices (might need adjustment for proper covariance transformation)
        corrected_odom.pose.covariance = msg.pose.covariance
        corrected_odom.twist.covariance = msg.twist.covariance
        
        # Publish corrected odometry
        self.corrected_odom_pub.publish(corrected_odom)
        
        # Also publish transform for visualization
        self.publish_transform(corrected_odom)
    
    def publish_transform(self, odom: Odometry):
        """Publish transform from odom to base_link_corrected"""
        transform = TransformStamped()
        
        transform.header.stamp = odom.header.stamp
        transform.header.frame_id = 'odom'
        transform.child_frame_id = 'base_link_corrected'
        
        transform.transform.translation.x = odom.pose.pose.position.x
        transform.transform.translation.y = odom.pose.pose.position.y
        transform.transform.translation.z = odom.pose.pose.position.z
        
        transform.transform.rotation = odom.pose.pose.orientation
        
        self.tf_broadcaster.sendTransform(transform)


def main():
    rclpy.init()
    node = OdomTransformer()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()