"""Gazebo sumo world with two JetBots, bridged to ROS 2.

Per robot N (1, 2):
  /jetbot_N/camera/image_raw  (sensor_msgs/Image)   Gazebo -> ROS
  /jetbot_N/cmd_vel           (geometry_msgs/Twist) ROS -> Gazebo
  /sumo/poses                 (tf2_msgs/TFMessage)  Gazebo -> ROS, model poses for the referee
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('jetbot_digitaltwin')
    models = os.path.join(share, 'gazebo', 'models')
    world = os.path.join(share, 'gazebo', 'worlds', 'jetbot_labor.sdf')

    gz_launch = os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
    gz_gui, gz_server = [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gz_launch),
        launch_arguments={'gz_args': flags + world}.items(),
        condition=cond(LaunchConfiguration('gui')))
        for flags, cond in (('-r ', IfCondition), ('-r -s ', UnlessCondition))]   # -s = no GUI (faster for data collection)

    poses = '/world/jetbot_labor/dynamic_pose/info'      # true poses, only for sumo_referee.py
    args = ['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock', poses + '@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V']
    remaps = [(poses, '/sumo/poses')]
    for n in (1, 2):
        cam = '/world/jetbot_labor/model/jetbot_%d/link/base_link/sensor/camera/image' % n
        cmd = '/model/jetbot_%d/cmd_vel' % n
        args += [cam + '@sensor_msgs/msg/Image[gz.msgs.Image',
                 cmd + '@geometry_msgs/msg/Twist]gz.msgs.Twist']
        remaps += [(cam, '/jetbot_%d/camera/image_raw' % n),
                   (cmd, '/jetbot_%d/cmd_vel' % n)]

    bridge = Node(package='ros_gz_bridge', executable='parameter_bridge',
                  arguments=args, remappings=remaps, output='screen')

    # drivers:=true -> both robots fight with the trained net (camera only)
    drivers = [Node(package='jetbot_digitaltwin', executable='sumo_driver_node.py',
                    namespace='jetbot_%d' % n, parameters=[{'sim': True}], output='screen',
                    condition=IfCondition(LaunchConfiguration('drivers')))
               for n in (1, 2)]

    return LaunchDescription([
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', models),      # Harmonic (Jazzy)
        SetEnvironmentVariable('IGN_GAZEBO_RESOURCE_PATH', models),  # Fortress (Humble)
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('drivers', default_value='false'),
        gz_gui,
        gz_server,
        bridge,
        *drivers,
    ])
