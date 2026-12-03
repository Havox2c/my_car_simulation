cmake_minimum_required(VERSION 3.8)
project(my_car_simulation) 

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()
ament_python_install_package(${PROJECT_NAME})

install(DIRECTORY launch urdf config models worlds weights
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS
    scripts/sensor_monitor_node.py
    scripts/nmpc_node.py
    scripts/yolopv2_node.py
    scripts/race_commander_node.py
    scripts/stop_car.py
    scripts/plot_evaluation_metrics.py
    scripts/traffic_car_node.py
    scripts/download_yolopv2_weights.sh
  DESTINATION lib/${PROJECT_NAME}
)
ament_package()
