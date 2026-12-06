cmake_minimum_required(VERSION 3.8)
project(uav_camera)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio)

add_executable(uav_camera src/camera_node.cpp)
ament_target_dependencies(uav_camera rclcpp sensor_msgs)
target_include_directories(uav_camera PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(uav_camera ${OpenCV_LIBS})

install(TARGETS uav_camera DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config/ DESTINATION share/${PROJECT_NAME}/config)

ament_package()
