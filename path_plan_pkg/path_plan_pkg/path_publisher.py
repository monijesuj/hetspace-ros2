#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point, Quaternion, PoseStamped
from nav_msgs.msg import Path
from std_msgs.msg import Header
from tf_transformations import quaternion_from_euler
import math
from enum import Enum

class PathPattern(Enum):
    STRAIGHT_LINE = 0
    RECTANGLE = 1
    CIRCLE = 2

class SimplePathPublisher(Node):
    def __init__(self):
        super().__init__('path_publisher')
        
        # Parameters for path generation
        self.declare_parameters(namespace='', parameters=[
            ('path_pattern', 0),
            ('path_length', 1.0),
            ('path_width', 1.0),
            ('circle_radius', 0.25),
            ('waypoint_spacing', 0.1),
            ('num_circle_points', 36),
        ])
        
        self.path_pub = self.create_publisher(Path, '/path_goal', 10)
        
        self.get_logger().info("Simple Path Publisher ready")
        self.get_logger().info("Available patterns: 0=Straight, 1=Rectangle, 2=Circle")
        
        # Start user interaction
        self.create_timer(0.5, self.user_interaction)  # Small delay to ensure node is fully initialized
    
    def user_interaction(self):
        """Handle user interaction for path selection"""
        # Cancel the timer so it only runs once
        if hasattr(self, '_timer'):
            self._timer.cancel()
        
        print("\n" + "="*50)
        print("PATH PUBLISHER MENU")
        print("="*50)
        print("Available path patterns:")
        print("0 - Straight Line")
        print("1 - Rectangle")
        print("2 - Circle") 
        print("q - Quit")
        print("-"*50)
        
        choice = input("Select path pattern (0-4) or 'q' to quit: ").strip().lower()
        
        if choice == 'q':
            self.get_logger().info("Shutting down...")
            rclpy.shutdown()
            return
        
        try:
            pattern_num = int(choice)
            if 0 <= pattern_num <= 4:
                self.publish_selected_path(pattern_num)
            else:
                print("Invalid choice! Please select a number between 0 and 4.")
                self.restart_interaction()
        except ValueError:
            print("Invalid input! Please enter a number or 'q' to quit.")
            self.restart_interaction()
    
    def restart_interaction(self):
        """Restart user interaction after a delay"""
        self._timer = self.create_timer(2.0, self.user_interaction)
    
    def publish_selected_path(self, pattern_num):
        """Publish the selected path pattern"""
        try:
            path_pattern = PathPattern(pattern_num)
            path = self.generate_path(path_pattern)
            self.path_pub.publish(path)
            self.get_logger().info(f"Published {path_pattern.name} path with {len(path.poses)} waypoints")
            
            # Ask if user wants to publish another path
            self.ask_for_another()
            
        except ValueError:
            self.get_logger().error(f"Invalid path pattern: {pattern_num}")
            self.restart_interaction()
    
    def ask_for_another(self):
        """Ask user if they want to publish another path"""
        print("\n" + "-"*50)
        choice = input("Publish another path? (y/n): ").strip().lower()
        
        if choice == 'y' or choice == 'yes':
            self.restart_interaction()
        else:
            self.get_logger().info("Shutting down...")
            rclpy.shutdown()
    
    def generate_path(self, pattern: PathPattern) -> Path:
        """Generate path based on selected pattern"""
        path = Path()
        path.header = Header()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = 'odom'
        
        if pattern == PathPattern.STRAIGHT_LINE:
            return self.generate_straight_line(path)
        elif pattern == PathPattern.RECTANGLE:
            return self.generate_rectangle(path)
        elif pattern == PathPattern.CIRCLE:
            return self.generate_circle(path)
        else:
            return self.generate_straight_line(path)  # Default fallback
    
    def generate_straight_line(self, path: Path) -> Path:
        """Generate straight line path"""
        path_length = self.get_parameter('path_length').value
        waypoint_spacing = self.get_parameter('waypoint_spacing').value
        
        num_waypoints = max(2, int(path_length / waypoint_spacing))
        
        for i in range(num_waypoints):
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = i * (path_length / (num_waypoints - 1))
            pose.pose.position.y = 0.0
            pose.pose.position.z = 0.0
            
            q = quaternion_from_euler(0, 0, 0)
            pose.pose.orientation = Quaternion(x=q[0], y=q[1], z=q[2], w=q[3])
            
            path.poses.append(pose)
        
        return path
    
    def generate_rectangle(self, path: Path) -> Path:
        """Generate rectangular path"""
        path_length = self.get_parameter('path_length').value
        path_width = self.get_parameter('path_width').value
        waypoint_spacing = self.get_parameter('waypoint_spacing').value
        
        # Rectangle corners
        corners = [
            (0.0, 0.0),
            (path_length, 0.0),
            (path_length, path_width),
            (0.0, path_width),
            (0.0, 0.0)  # Close the rectangle
        ]
        
        for i in range(len(corners) - 1):
            start_x, start_y = corners[i]
            end_x, end_y = corners[i + 1]
            
            segment_length = math.sqrt((end_x - start_x)**2 + (end_y - start_y)**2)
            num_segments = max(2, int(segment_length / waypoint_spacing))
            
            for j in range(num_segments):
                t = j / (num_segments - 1) if num_segments > 1 else 0
                x = start_x + t * (end_x - start_x)
                y = start_y + t * (end_y - start_y)
                
                pose = PoseStamped()
                pose.header = path.header
                pose.pose.position.x = x
                pose.pose.position.y = y
                pose.pose.position.z = 0.0
                
                # Calculate orientation towards next point
                yaw = math.atan2(end_y - start_y, end_x - start_x)
                q = quaternion_from_euler(0, 0, yaw)
                pose.pose.orientation = Quaternion(x=q[0], y=q[1], z=q[2], w=q[3])
                
                path.poses.append(pose)
        
        return path
    
    def generate_circle(self, path: Path) -> Path:
        """Generate circular path"""
        circle_radius = self.get_parameter('circle_radius').value
        num_points = self.get_parameter('num_circle_points').value
        
        for i in range(num_points + 1):
            angle = 2.0 * math.pi * i / num_points
            x = circle_radius * math.cos(angle)
            y = circle_radius * math.sin(angle)
            
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = 0.0
            
            # Orient tangent to circle
            tangent_angle = angle + math.pi / 2
            q = quaternion_from_euler(0, 0, tangent_angle)
            pose.pose.orientation = Quaternion(x=q[0], y=q[1], z=q[2], w=q[3])
            
            path.poses.append(pose)
        
        return path


def main():
    rclpy.init()
    publisher = SimplePathPublisher()
    
    try:
        rclpy.spin(publisher)
    except KeyboardInterrupt:
        pass
    finally:
        publisher.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()