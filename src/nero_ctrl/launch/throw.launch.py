"""
nero_ctrl — throw.launch.py
===========================
Pick a cube resting at a fixed point of the conveyor and throw it into a target bin.
SIMULATION ONLY for now (MuJoCo bridge, scene_throw.xml):

  throw_node -> joint_goal / gripper_command -> can_module -> control/move_j / joint_states
  throw_node -> control/joint_states (the fast throw itself, streamed at 200 Hz)
  feedback/joint_states, sim/cube_state -> throw_node

The bridge runs with --free-gravity: the arm stays gravity-compensated, the cube falls.
Parameters: config/throw.yaml (target_position must match the bin of scene_throw.xml).

Example:
  ros2 launch nero_ctrl throw.launch.py
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def find_model_dir():
    rel = Path('src/models_for_simulation/agilex_nero')
    for parent in Path(__file__).resolve().parents:
        if (parent / rel / 'scene_throw.xml').is_file():
            return str(parent / rel)
    raise FileNotFoundError('models_for_simulation/agilex_nero/scene_throw.xml not found.')


def generate_launch_description():
    config = os.path.join(get_package_share_directory('nero_ctrl'), 'config', 'throw.yaml')
    model_dir = find_model_dir()
    backend = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('agx_arm_description'), 'launch',
            'bringup_nero.launch.py')),
        launch_arguments={
            'scene': 'scene_throw.xml',
            'model_dir': model_dir,
            'viewer_args': '--free-gravity --cube-velocity 0 0 0',
            'rviz': LaunchConfiguration('rviz'),
        }.items(),
    )
    nodes = [
        Node(package='nero_ctrl', executable='can_module', name='can_module', output='screen',
             parameters=[{'send_initial_pose': False, 'forward_ik_gripper': False}]),
        Node(package='nero_ctrl', executable='throw_node', name='throw_node', output='screen',
             parameters=[config],
             additional_env={'NERO_THROW_SCENE_XML': os.path.join(model_dir, 'scene_throw.xml')}),
    ]
    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('start_delay', default_value='2.0'),
        backend,
        TimerAction(period=LaunchConfiguration('start_delay'), actions=nodes),
    ])
