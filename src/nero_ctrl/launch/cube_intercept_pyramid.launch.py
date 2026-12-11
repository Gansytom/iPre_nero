"""
nero_ctrl — cube_intercept.launch.py
====================================
Cube moving on the conveyor: estimated with the ultrasonic sensor, intercepted and
picked up. Same nodes for the real arm and for the MuJoCo simulation:

  /distance -> cube_tracker_node -> /cube_state -> intercept_node
  intercept_node -> input_obj_position -> main_node -> ik_node -> can_module -> control/move_j
  intercept_node -> joint_goal / gripper_command -> can_module -> control/move_j / control/joint_states

  mode:=real  agx_arm_ctrl over CAN + ultrasonic_sensor_node (Arduino)
  mode:=sim   MuJoCo bridge (mujoco_viewer.py) with the cube and a SIMULATED ultrasonic
              sensor: no hardware needed.
  mode:=sim sensor:=real
              MuJoCo arm, but the REAL ultrasonic sensor (Arduino): the simulated cube
              follows the real readings, so you can move a real cube along the real
              conveyor and watch the simulated arm intercept it. cube_vy / cube_delay /
              sensor_noise are ignored.

Parameters: config/cube_intercept.yaml

Examples:
  ros2 launch nero_ctrl cube_intercept.launch.py mode:=sim
  ros2 launch nero_ctrl cube_intercept.launch.py mode:=sim cube_vy:=0.03 rviz:=true
  ros2 launch nero_ctrl cube_intercept.launch.py mode:=sim sensor:=real usb_port:=/dev/ttyACM0
  ros2 launch nero_ctrl cube_intercept.launch.py mode:=real usb_port:=/dev/ttyACM0
"""

import os
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def find_model_dir():
    """src/models_for_simulation/agilex_nero (scene with conveyor + cube), searched
    upwards from this file like main_node.find_scene_xml(); NERO_SCENE_XML overrides."""
    env = os.environ.get('NERO_SCENE_XML')
    if env and Path(env).is_file():
        return str(Path(env).parent)
    rel = Path('src/models_for_simulation/agilex_nero')
    for parent in Path(__file__).resolve().parents:
        if (parent / rel / 'scene.xml').is_file():
            return str(parent / rel)
    raise FileNotFoundError('models_for_simulation/agilex_nero/scene.xml not found. '
                            'Set NERO_SCENE_XML to its full path.')


def real_sensor_node(context, tracker):
    """Arduino ultrasonic sensor -> sensor_msgs/Range on the tracker's distance topic."""
    return Node(
        package='nero_ctrl', executable='ultrasonic_sensor_node',
        name='ultrasonic', output='screen',
        parameters=[{
            'usb_port': LaunchConfiguration('usb_port').perform(context),
            'baud_rate': int(LaunchConfiguration('baud_rate').perform(context)),
            'topic': tracker['distance_topic'],
        }],
    )


def launch_setup(context, *args, **kwargs):
    mode = LaunchConfiguration('mode').perform(context)
    # task:=pyramid (stack the cubes) or task:=pick (grasp + lift, cube_intercept.launch.py
    # includes this file with it). Same node, its own YAML and node name.
    task = LaunchConfiguration('task').perform(context)
    yaml_name, node_name = (('cube_intercept_pyramid.yaml', 'intercept_node_pyramid')
                            if task == 'pyramid' else ('cube_intercept.yaml', 'intercept_node'))
    config = os.path.join(get_package_share_directory('nero_ctrl'), 'config', yaml_name)
    with open(config) as f:
        params = yaml.safe_load(f)
    tracker = params['cube_tracker_node']['ros__parameters']
    intercept = params[node_name]['ros__parameters']

    # fixed_speed:=X overrides the YAML: X > 0 = known belt speed (no estimation),
    # 0 = estimate it from the sensor. Empty = use the YAML value.
    tracker_overrides = {}
    fixed = LaunchConfiguration('fixed_speed').perform(context)
    if fixed:
        tracker_overrides['fixed_speed'] = float(fixed)
    speed = tracker_overrides.get('fixed_speed', tracker.get('fixed_speed', 0.0))
    print(f'[{node_name}] cube speed: '
          + (f'FIXED {speed} m/s (no estimation)' if speed > 0 else 'estimated from the sensor'))

    # close_early_distance:=X (m) closes the gripper X metres earlier on top of
    # close_lead_time; only when the argument is given (the YAML keeps it at 0).
    # cartesian_speed:=V (m/s): pace of the straight-line TCP moves (ik_node). The arm
    # cannot move faster than this stream, so raise it TOGETHER with speed_percent.
    ik_overrides = {}
    cs = LaunchConfiguration('cartesian_speed').perform(context)
    if cs:
        ik_overrides['cartesian_speed'] = float(cs)
        print(f'[{node_name}] cartesian_speed: {float(cs)} m/s')

    intercept_overrides = {'task': task}
    if LaunchConfiguration('simple').perform(context) == 'true':
        intercept_overrides['simple_mode'] = True
        print(f'[{node_name}] SIMPLE mode: fixed grasp pose '
              f'{intercept.get("simple_grasp_point")}, closes when the cube arrives')
    early = LaunchConfiguration('close_early_distance').perform(context)
    if early:
        intercept_overrides['close_early_distance'] = float(early)
        print(f'[{node_name}] close_early_distance: {float(early)} m')

    nodes = [
        Node(package='nero_ctrl', executable='main_node', name='main_node', output='screen'),
        Node(package='nero_ctrl', executable='can_module', name='can_module', output='screen',
             parameters=[{'send_initial_pose': False, 'forward_ik_gripper': False}]),
        Node(package='nero_ctrl', executable='ik_path_node', name='inverse_kinematics_node',
             output='screen', parameters=[config, ik_overrides]),
        Node(package='nero_ctrl', executable='cube_tracker_node', name='cube_tracker_node',
             output='screen', parameters=[config, tracker_overrides]),
        Node(package='nero_ctrl', executable='intercept_node_pyramid', name=node_name,
             output='screen', parameters=[config, intercept_overrides]),
    ]

    if mode == 'real':
        backend = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('agx_arm_ctrl'), 'launch',
                'start_single_agx_arm.launch.py')),
            launch_arguments={
                'can_port': LaunchConfiguration('can_port').perform(context),
                'arm_type': 'nero',
                'effector_type': 'agx_gripper',
                'tcp_offset': '[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]',
                'control_enabled': 'true',
                'speed_percent': LaunchConfiguration('speed_percent').perform(context),
            }.items(),
        )
        extra = []
        if LaunchConfiguration('sensor').perform(context) == 'sim':
            # REAL arm + VIRTUAL cube and sensor: MuJoCo mirrors the real arm, moves a
            # virtual cube along the belt and simulates the ultrasonic sensor (/distance,
            # like the Arduino). The real gripper closes on nothing, so the grasp check is
            # skipped and the whole pyramid motion runs. No Arduino needed.
            pose = list(tracker['sensor_position']) + list(tracker['sensor_direction'])
            vy = LaunchConfiguration('cube_vy').perform(context)
            extra.append(IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(
                    get_package_share_directory('agx_arm_description'), 'launch',
                    'display_mujoco.launch.py')),
                launch_arguments={
                    'scene': 'scene.xml',
                    'model_dir': find_model_dir(),
                    'viewer_args': (
                        f'--mirror-topic /feedback/joint_states '
                        f'--cube-velocity 0 {vy} 0 '
                        f'--cube-delay {LaunchConfiguration("cube_delay").perform(context)} '
                        f'--sensor-pose {" ".join(str(v) for v in pose)} '
                        f'--sensor-noise {LaunchConfiguration("sensor_noise").perform(context)} '
                        f'--sensor-max {tracker["max_valid_range"] + 0.2}'),
                }.items(),
            ))
            nodes[-1] = Node(package='nero_ctrl', executable='intercept_node_pyramid',
                             name=node_name, output='screen',
                             parameters=[config, dict(intercept_overrides,
                                                      skip_grasp_check=True,
                                                      # the gripper closes on air: its
                                                      # timing says nothing about where a
                                                      # cube would sit, keep slots exact
                                                      compensate_grasp_offset=False)])
            print(f'[{node_name}] REAL arm + VIRTUAL cube/sensor (sensor:=sim): grasp check '
                  'skipped, the gripper closes on the virtual cube')
            return [backend, *nodes, *extra]
        if LaunchConfiguration('viz').perform(context) == 'true':
            # MuJoCo viewer in MIRROR mode: the simulated arm copies the real joints and
            # the cube follows the tracker estimate (/cube_state), i.e. what the robot
            # "believes". It sends nothing to the robot and publishes no feedback.
            pose = list(tracker['sensor_position']) + list(tracker['sensor_direction'])
            extra.append(IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(
                    get_package_share_directory('agx_arm_description'), 'launch',
                    'display_mujoco.launch.py')),
                launch_arguments={
                    'scene': 'scene.xml',
                    'model_dir': find_model_dir(),
                    'viewer_args': (f'--mirror-topic /feedback/joint_states '
                                    f'--cube-source sensor --sensor-topic /distance '
                                    f'--sensor-pose {" ".join(str(v) for v in pose)} '
                                    f'--sensor-max {tracker["max_valid_range"]} '
                                    f'--cube-coast-time {intercept["cube_timeout"]}'),
                }.items(),
            ))
        return [backend, real_sensor_node(context, tracker), *nodes, *extra]

    # mode == 'sim': the bridge simulates the cube and, with sensor:=sim, the ultrasonic
    # sensor too, placed where cube_tracker_node expects it (same YAML).
    real_sensor = LaunchConfiguration('sensor').perform(context) == 'real'
    pose = list(tracker['sensor_position']) + list(tracker['sensor_direction'])
    viewer_args = f'--sensor-pose {" ".join(str(v) for v in pose)} '
    if real_sensor:
        # The cube follows the Arduino readings; beyond max_valid_range = no cube.
        viewer_args += (f'--cube-source sensor '
                        f'--sensor-topic {tracker["distance_topic"]} '
                        f'--sensor-max {tracker["max_valid_range"]} '
                        f'--cube-coast-time {intercept["cube_timeout"]}')
    else:
        vy = LaunchConfiguration('cube_vy').perform(context)
        viewer_args += (f'--cube-velocity 0 {vy} 0 '
                        f'--cube-delay {LaunchConfiguration("cube_delay").perform(context)} '
                        f'--sensor-noise {LaunchConfiguration("sensor_noise").perform(context)}')
    backend = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('agx_arm_description'), 'launch',
            'bringup_nero.launch.py')),
        launch_arguments={
            'scene': 'scene.xml',
            'model_dir': find_model_dir(),
            'viewer_args': viewer_args,
            'rviz': LaunchConfiguration('rviz').perform(context),
        }.items(),
    )
    # MuJoCo takes a while to load: start the control nodes once the bridge listens.
    delay = float(LaunchConfiguration('start_delay').perform(context))
    extra = [real_sensor_node(context, tracker)] if real_sensor else []
    return [backend, *extra, TimerAction(period=delay, actions=nodes)]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='sim', choices=['real', 'sim']),
        # real
        DeclareLaunchArgument('can_port', default_value='can0'),
        DeclareLaunchArgument('speed_percent', default_value='10',
                              description='Real arm speed (%). Start slow.'),
        DeclareLaunchArgument('usb_port', default_value='/dev/ttyACM0',
                              description='Arduino serial port (mode:=real or sensor:=real)'),
        DeclareLaunchArgument('baud_rate', default_value='9600',
                              description='Must match Serial.begin() in the sketch'),
        # sim
        DeclareLaunchArgument('sensor', default_value='', choices=['', 'sim', 'real'],
                              description='Empty: the natural one (mode:=sim -> simulated, '
                                          'mode:=real -> Arduino). mode:=sim sensor:=real: real '
                                          'sensor drives the simulated cube. mode:=real '
                                          'sensor:=sim: real arm, VIRTUAL cube and sensor'),
        DeclareLaunchArgument('cube_vy', default_value='0.05',
                              description='Cube speed along the conveyor, m/s (mode:=sim)'),
        DeclareLaunchArgument('cube_delay', default_value='10.0',
                              description='Seconds the cube waits before moving (mode:=sim)'),
        DeclareLaunchArgument('sensor_noise', default_value='0.003',
                              description='Simulated sensor noise, m (mode:=sim)'),
        DeclareLaunchArgument('rviz', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('task', default_value='pyramid', choices=['pyramid', 'pick'],
                              description='pyramid: stack the cubes; pick: grasp + lift only'),
        DeclareLaunchArgument('cartesian_speed', default_value='',
                              description='TCP speed (m/s) of the straight-line moves; raise '
                                          'it together with speed_percent. Empty: YAML (0.10)'),
        DeclareLaunchArgument('simple', default_value='false', choices=['true', 'false'],
                              description='Simple mode: fixed grasp pose, the arm only closes '
                                          'the gripper when the cube arrives (no planning)'),
        DeclareLaunchArgument('viz', default_value='false', choices=['true', 'false'],
                              description='mode:=real only: MuJoCo viewer mirroring the real '
                                          'arm and the ESTIMATED cube (no commands)'),
        DeclareLaunchArgument('start_delay', default_value='2.0'),
        DeclareLaunchArgument('close_early_distance', default_value='',
                              description='Close the gripper this many m earlier (on top of '
                                          'close_lead_time). Empty: YAML value (0 = off)'),
        DeclareLaunchArgument('fixed_speed', default_value='',
                              description='Belt speed m/s (> 0 = no estimation, 0 = estimate). '
                                          'Empty: value in cube_intercept_pyramid.yaml'),
        OpaqueFunction(function=launch_setup),
    ])
