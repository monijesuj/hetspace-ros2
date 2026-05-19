cmake_minimum_required(VERSION 3.8)
project(hetspace_discrete_ctrl)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(rclpy REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

# --- custom messages -------------------------------------------------------
# This generates a Python package importable as `hetspace_discrete_ctrl.msg`.
# Our scripts import from there directly; we don't need our own Python
# package (avoids ament_python_install_package target-name collision with
# rosidl_generate_interfaces).
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/DiscreteCmd.msg"
  "msg/ActionStatus.msg"
  DEPENDENCIES std_msgs
)

# --- entry-point scripts ---------------------------------------------------
install(PROGRAMS
  scripts/discrete_action_node.py
  scripts/test_actions.py
  scripts/goto_object.py
  DESTINATION lib/${PROJECT_NAME}
)

# --- launch + config -------------------------------------------------------
install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()