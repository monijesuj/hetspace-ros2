cmake_minimum_required(VERSION 3.8)
project(hetspace_nav)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(rclpy REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(hetspace_discrete_ctrl REQUIRED)

# --- service definitions ----------------------------------------------------
rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/VLMQuery.srv"
  DEPENDENCIES sensor_msgs
)

# --- entry-point scripts ----------------------------------------------------
# goal_projector_node is intentionally absent in v1: semantic_mapper_node
# already does the depth->BEV lift and publishes /map/targets, so a parallel
# projector would duplicate work. Add it back if/when we need per-frame goal
# grounding decoupled from the mapper.
install(PROGRAMS
  scripts/vlm_client_node.py
  scripts/nav_orchestrator_node.py
  scripts/nav_prompts.py
  scripts/nav_frontier.py
  scripts/nav_fmm_planner.py
  DESTINATION lib/${PROJECT_NAME}
)

# --- launch + config --------------------------------------------------------
install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
