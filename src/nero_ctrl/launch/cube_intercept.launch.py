"""
nero_ctrl -- cube_intercept.launch.py
=====================================
Grasp the cube moving on the conveyor, lift it and hold it (real arm or MuJoCo).

Same pipeline, node and arguments as cube_intercept_pyramid.launch.py, run with
task:=pick and config/cube_intercept.yaml, so this routine gets every fix of the
pyramid one (tracker, timing, grasp checks). See that file for all the arguments.

  /distance -> cube_tracker_node -> /cube_state -> intercept_node (intercept_node_pyramid)
  intercept_node -> input_obj_position -> main_node -> ik_node -> can_module -> control/move_j
  intercept_node -> joint_goal / gripper_command -> can_module

Examples:
  ros2 launch nero_ctrl cube_intercept.launch.py mode:=sim
  ros2 launch nero_ctrl cube_intercept.launch.py mode:=sim simple:=true
  ros2 launch nero_ctrl cube_intercept.launch.py mode:=sim sensor:=real usb_port:=/dev/ttyACM0 baud_rate:=115200
  ros2 launch nero_ctrl cube_intercept.launch.py mode:=real usb_port:=/dev/ttyACM0 baud_rate:=115200 simple:=true
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    # Every other argument (mode, sensor, simple, viz, usb_port, ...) given on the command
    # line reaches the included launch file as well.
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('nero_ctrl'), 'launch',
                'cube_intercept_pyramid.launch.py')),
            launch_arguments={'task': 'pick'}.items(),
        ),
    ])
