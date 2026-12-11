"""
nero_ctrl — cube_avoid.launch.py
================================
The arm sweeps back and forth between `point_a` and `point_b` for `sweep_time`
seconds (one A->B pass takes `leg_time`), then holds its current point.
avoid_node only emits the nominal TCP waypoints and advertises the cube's
keep-out ball on /cbf_obstacle.  ik_node solves the IK and its CBF filters the
streamed joint commands so the TCP never enters that ball.

  /distance -> cube_tracker_node -> /cube_state -> avoid_node
  avoid_node -> input_obj_position -> main_node -> ik_node -> can_module -> control/move_j
  avoid_node -> /cbf_obstacle -> ik_node (CBF filters streamed joint commands)
  avoid_node -> gripper_command -> can_module -> control/joint_states

  mode:=real  agx_arm_ctrl over CAN + ultrasonic_sensor_node (Arduino)
  mode:=sim   MuJoCo bridge (mujoco_viewer.py); cube + SIMULATED ultrasonic sensor.
  mode:=sim sensor:=real
              MuJoCo arm + REAL Arduino sensor: simulated cube follows real readings.

Parameters: config/cube_avoid.yaml
  Key knobs: point_a, point_b, leg_time, sweep_time, control_period,
             d_safe, cbf_gain (keep-out ball advertised to ik_node's CBF)

Examples:
  ros2 launch nero_ctrl cube_avoid.launch.py mode:=sim
  ros2 launch nero_ctrl cube_avoid.launch.py mode:=sim cbf_gain:=0.0  # arm crashes
  ros2 launch nero_ctrl cube_avoid.launch.py mode:=sim cube_vy:=0.03 joint_speed:=1.5
  ros2 launch nero_ctrl cube_avoid.launch.py mode:=sim sensor:=real usb_port:=/dev/ttyACM0
  ros2 launch nero_ctrl cube_avoid.launch.py mode:=real usb_port:=/dev/ttyACM0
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
    config = os.path.join(get_package_share_directory('nero_ctrl'), 'config', 'cube_avoid.yaml')
    with open(config) as f:
        params = yaml.safe_load(f)
    tracker = params['cube_tracker_node']['ros__parameters']
    avoid   = params['avoid_node']['ros__parameters']

    # hold_y:=Y -> HOLD routine: point_a = point_b = (belt axis x, Y, sweep height), the
    # arm stands still at that point and only the CBF moves it when a cube comes.
    hold = {}
    hold_y = LaunchConfiguration('hold_y').perform(context)
    if hold_y:
        p = [float(avoid['point_b'][0]), float(hold_y), float(avoid['point_b'][2])]
        hold = {'point_a': p, 'point_b': p}
        avoid = dict(avoid, point_a=p, point_b=p)   # for the zone check below
        print(f'[cube_avoid] HOLD: the arm waits at {p} (point_a = point_b)')

    # The sweep must stay beyond the sensor's measurement zone, or the gripper sits in
    # the beam, the cube is only seen in glimpses and its speed estimate is wrong.
    zone_end_y = (tracker['sensor_position'][1] + tracker['max_valid_range']
                  + tracker.get('cube_half_size', 0.025))
    sweep_min_y = min(avoid['point_a'][1], avoid['point_b'][1])
    if sweep_min_y < zone_end_y + 0.05:
        print(f'[cube_avoid] WARNING: the sweep reaches y = {sweep_min_y:.3f}, inside or '
              f'next to the sensor measurement zone (ends at y = {zone_end_y:.3f}). Keep '
              f'point_a / point_b at y >= {zone_end_y + 0.05:.3f}.')

    # In sim the bridge publishes the true cube state on '/sim/cube_state'. Feed that
    # to avoid_node so the CBF keep-out ball tracks the real cube instead of the noisy
    # ultrasonic estimate.  Real mode keeps the '/cube_state' estimator default.
    avoid_params = [config]
    if hold:
        avoid_params.append(hold)
    # d_safe:=R (m) sets the keep-out radius; d_safe_max:=R2 its cap while the cube is
    # only predicted. Empty = YAML values. The cap never stays below d_safe.
    radius = {}
    r = LaunchConfiguration('d_safe').perform(context)
    r_max = LaunchConfiguration('d_safe_max').perform(context)
    if r:
        radius['d_safe'] = float(r)
    if r_max:
        radius['d_safe_max'] = float(r_max)
    if radius:
        r0 = radius.get('d_safe', avoid['d_safe'])
        radius['d_safe_max'] = max(radius.get('d_safe_max', avoid.get('d_safe_max', r0)), r0)
        print(f'[cube_avoid] keep-out radius: d_safe {r0:.3f} m, '
              f'grows up to d_safe_max {radius["d_safe_max"]:.3f} m')
        avoid_params.append(radius)
    if mode == 'sim':
        sim_avoid = {'cube_state_topic': '/sim/cube_state'}
        # Multi-cube ground truth only for the fully simulated run; with the real
        # Arduino (sensor:=real) keep the single-cube sensor path instead.
        if LaunchConfiguration('sensor').perform(context) != 'real':
            sim_avoid['cubes_state_topic'] = '/sim/cubes_state'
        avoid_params.append(sim_avoid)

    # ik_node's CBF predicts where the cube will be when the arm arrives using the arm
    # speed. In sim that is the bridge's move_j follower (joint_speed); the real arm
    # moves at whatever speed_percent gives: set real_joint_speed to that.
    ik_params = [config]
    if mode == 'real':
        ik_params.append({'joint_speed': float(
            LaunchConfiguration('real_joint_speed').perform(context))})

    nodes = [
        Node(package='nero_ctrl', executable='main_node', name='main_node', output='screen'),
        Node(package='nero_ctrl', executable='can_module', name='can_module', output='screen',
             parameters=[{'send_initial_pose': False, 'forward_ik_gripper': False}]),
        Node(package='nero_ctrl', executable='ik_node', name='inverse_kinematics_node',
             output='screen', parameters=ik_params),
        Node(package='nero_ctrl', executable='cube_tracker_node', name='cube_tracker_node',
             output='screen', parameters=[config]),
        Node(package='nero_ctrl', executable='avoid_node', name='avoid_node',
             output='screen', parameters=avoid_params),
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
        return [backend, real_sensor_node(context, tracker), *nodes]

    # mode == 'sim': the bridge simulates the cube and, with sensor:=sim, the ultrasonic
    # sensor too, placed where cube_tracker_node expects it (same YAML).
    real_sensor = LaunchConfiguration('sensor').perform(context) == 'real'
    pose = list(tracker['sensor_position']) + list(tracker['sensor_direction'])
    # joint_speed: top speed (rad/s) of the move_j follower that drives the arm in sim.
    viewer_args = (f'--sensor-pose {" ".join(str(v) for v in pose)} '
                   f'--joint-speed {LaunchConfiguration("joint_speed").perform(context)} ')
    if real_sensor:
        # The cube follows the Arduino readings up to max_valid_range; past it (blind zone
        # in front of the arm) it keeps its last speed for a few seconds so it keeps
        # moving through the safety region while the CBF reacts.
        viewer_args += (f'--cube-source sensor '
                        f'--sensor-topic {tracker["distance_topic"]} '
                        f'--sensor-max {tracker["max_valid_range"]} '
                        f'--cube-coast-time {avoid["cube_timeout"]}')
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
            'scene': 'scene_avoid.xml',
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
        DeclareLaunchArgument('real_joint_speed', default_value='0.5',
                              description='Real arm joint speed (rad/s) at speed_percent, '
                                          'for the CBF arrival-time prediction (mode:=real)'),
        DeclareLaunchArgument('usb_port', default_value='/dev/ttyACM0',
                              description='Arduino serial port (mode:=real or sensor:=real)'),
        DeclareLaunchArgument('baud_rate', default_value='115200',
                              description='Must match Serial.begin() in the sketch'),
        # sim
        DeclareLaunchArgument('sensor', default_value='sim', choices=['sim', 'real'],
                              description='mode:=sim only: simulated ultrasonic sensor, or '
                                          'the real Arduino driving the simulated cube'),
        DeclareLaunchArgument('cube_vy', default_value='0.05',
                              description='Cube speed along the conveyor, m/s (mode:=sim)'),
        DeclareLaunchArgument('cube_delay', default_value='10.0',
                              description='Seconds the cube waits before moving (mode:=sim)'),
        DeclareLaunchArgument('sensor_noise', default_value='0.003',
                              description='Simulated sensor noise, m (mode:=sim)'),
        DeclareLaunchArgument('joint_speed', default_value='2.5',
                              description='move_j follower speed, rad/s (mode:=sim)'),
        DeclareLaunchArgument('hold_y', default_value='',
                              description='Hold routine: point_a = point_b at this y (m) on '
                                          'the belt axis; the arm waits for the cubes. '
                                          'Empty: sweep point_a <-> point_b (YAML)'),
        DeclareLaunchArgument('d_safe', default_value='',
                              description='Keep-out sphere radius (m) of the CBF. '
                                          'Empty: cube_avoid.yaml'),
        DeclareLaunchArgument('d_safe_max', default_value='',
                              description='Max radius (m) while the cube is only predicted. '
                                          'Empty: cube_avoid.yaml'),
        DeclareLaunchArgument('rviz', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('start_delay', default_value='2.0'),
        OpaqueFunction(function=launch_setup),
    ])

