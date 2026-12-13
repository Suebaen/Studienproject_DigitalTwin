cmake_minimum_required(VERSION 3.8)
project(jetbot_digitaltwin)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY urdf launch rviz meshes gazebo models
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS
    src/motor_driver_node.py
    src/camera_driver_node.py
    src/sumo_dataset_collector.py
    src/sumo_driver_node.py
    src/sumo_train.py
    src/sumo_referee.py
    src/sumo_tournament.py
    src/sumo_oracle_driver.py
    src/sumo_real_capture.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()