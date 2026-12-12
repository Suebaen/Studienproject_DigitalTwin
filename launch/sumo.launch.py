"""Gazebo sumo world with two JetBots, bridged to ROS 2.

Per robot N (1, 2):
  /jetbot_N/camera/image_raw  (sensor_msgs/Image)   Gazebo -> ROS
  /jetbot_N/cmd_vel           (geometry_msgs/Twist) ROS -> Gazebo
  /sumo/poses                 (tf2_msgs/TFMessage)  Gazebo -> ROS, model poses for the referee

Arguments: gui:=true|false  drivers:=true|false  bot1:=/bot2:=<model>, e.g.
  bot1:=jetbot_mod_keil_ballast  (any gazebo/models/jetbot* with a camera)
  static_opponents:=true  jetbot_2 and all garage opponents without physics (only for the
  dataset collector: they are only photographed, and 27 parked robots cost a CPU core per sim)
"""
import os
import re
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction,
                            SetEnvironmentVariable)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('jetbot_digitaltwin')
    models = os.path.join(share, 'gazebo', 'models')
    world = os.path.join(share, 'gazebo', 'worlds', 'jetbot_labor.sdf')

    gz_launch = os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')

    def gazebo(context):
        text = open(world).read()
        path = world
        for n in (1, 2):                          # swap in a modded robot model
            model = LaunchConfiguration('bot%d' % n).perform(context)
            old = '<uri>model://jetbot</uri>\n      <name>jetbot_%d</name>' % n
            assert old in text, 'world file changed, update sumo.launch.py'
            text = text.replace(old, old.replace('model://jetbot<', 'model://%s<' % model))
        if LaunchConfiguration('static_opponents').perform(context) == 'true':
            text = re.sub(r'(<name>(?:opp_\w+|jetbot_2)</name>)', r'\1\n      <static>true</static>', text)
        if text != open(world).read():
            f = tempfile.NamedTemporaryFile('w', suffix='.sdf', prefix='sumo_', delete=False)
            f.write(text)
            path = f.name
        flags = '-r ' if LaunchConfiguration('gui').perform(context) == 'true' else '-r -s '   # -s: no GUI
        return [IncludeLaunchDescription(PythonLaunchDescriptionSource(gz_launch),
                                         launch_arguments={'gz_args': flags + path}.items())]

    poses = '/world/jetbot_labor/dynamic_pose/info'      # true poses, only for sumo_referee.py
    args = ['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock', poses + '@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
            # teleport as a ROS service (collector/referee): ~1 ms instead of ~0.4 s CPU per 'ign service' call
            '/world/jetbot_labor/set_pose@ros_gz_interfaces/srv/SetEntityPose']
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
                    namespace='jetbot_%d' % n, parameters=[{'sim': True, 'use_sim_time': True}], output='screen',
                    condition=IfCondition(LaunchConfiguration('drivers')))
               for n in (1, 2)]

    return LaunchDescription([
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', models),      # Harmonic (Jazzy)
        SetEnvironmentVariable('IGN_GAZEBO_RESOURCE_PATH', models),  # Fortress (Humble)
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('drivers', default_value='false'),
        DeclareLaunchArgument('bot1', default_value='jetbot'),
        DeclareLaunchArgument('bot2', default_value='jetbot'),
        DeclareLaunchArgument('static_opponents', default_value='false'),
        OpaqueFunction(function=gazebo),
        bridge,
        *drivers,
    ])
