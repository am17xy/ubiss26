cmake_minimum_required(VERSION 3.8)
project(people_msgs)

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/PersonTrack.msg"
  "msg/PeopleTracks.msg"
  DEPENDENCIES geometry_msgs std_msgs
)

install(PROGRAMS
  scripts/dummy_people_tracks_publisher.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_export_dependencies(rosidl_default_runtime std_msgs)
ament_package()
