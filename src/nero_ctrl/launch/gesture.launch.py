"""
nero_ctrl — gesture.launch.py
====================================
Webcam gestures answered by the arm: hello -> wave, six-seven -> up and down,
circle / square / triangle -> draws that figure in the air, grip -> turns the gripper
and closes it 3 times.

  gesture_node -> gesture -> gesture_motion_node -> input_obj_position -> main_node
    -> ik_node -> can_module -> control/move_j
  gesture_motion_node -> gripper_command -> can_module -> control/joint_states

  mode:=sim  (default)  MuJoCo + RViz
  mode:=real            physical arm over CAN (activate can0 first)

gesture_node runs with the interpreter given by python:=, by the NERO_GESTURE_PYTHON
variable, or ~/.venvs/nero_gestures/bin/python.

Examples:
  ros2 launch nero_ctrl gesture.launch.py
  ros2 launch nero_ctrl gesture.launch.py camera:=1 show_window:=false
  ros2 launch nero_ctrl gesture.launch.py mode:=real speed_percent:=10
"""
import os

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


def launch_setup(context, *args, **kwargs):
    arg = lambda name: LaunchConfiguration(name).perform(context)
    share = get_package_share_directory('nero_ctrl')
    config = os.path.join(share, 'config', 'gestures.yaml')
    mode = arg('mode')

    python = os.path.expanduser(arg('python'))
    if not os.path.isfile(python):
        raise RuntimeError(f'No Python at {python}. Create the environment described in '
                           'requirements-gestures.txt or pass python:=/path/to/python')

    # slow by default on the real arm: a streamed path faster than the arm gets cut short
    speed = arg('max_joint_speed') or ('0.3' if mode == 'real' else '0.8')

    model = arg('model') or os.path.join(share, 'models', 'gesture_model.onnx')
    if not os.path.isfile(model):
        raise RuntimeError(f'No gesture model at {model}. Train one with the gesture project, '
                           'copy exported/gesture_model.onnx to src/nero_ctrl/models/ and '
                           'run colcon build --packages-select nero_ctrl.')

    gesture = Node(
        package='nero_ctrl', executable='gesture_node', name='gesture_node',
        output='screen', prefix=python,
        parameters=[config, {
            'model_path': model,
            'hand_model_path': os.path.join(share, 'models', 'hand_landmarker.task'),
            'camera': int(arg('camera')),
            'show_window': arg('show_window') == 'true',
        }],
    )
    control = [
        Node(package='nero_ctrl', executable='main_node', name='main_node', output='screen'),
        # can_module still moves the arm home at start-up (send_initial_pose); from then
        # on the arm follows ik_node. The gripper only goes by gripper_command.
        Node(package='nero_ctrl', executable='can_module', name='can_module', output='screen',
             parameters=[{'forward_ik_gripper': False}]),
        Node(package='nero_ctrl', executable='ik_node', name='inverse_kinematics_node',
             output='screen', parameters=[config]),
        Node(package='nero_ctrl', executable='gesture_motion_node', name='gesture_motion_node',
             output='screen', parameters=[config, {'max_joint_speed': float(speed)}]),
    ]

    if mode == 'real':
        backend = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('agx_arm_ctrl'), 'launch',
                'start_single_agx_arm.launch.py')),
            launch_arguments={
                'can_port': arg('can_port'),
                'arm_type': 'nero',
                'effector_type': 'agx_gripper',
                'tcp_offset': '[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]',
                'control_enabled': 'true',
                'speed_percent': arg('speed_percent'),
            }.items(),
        )
        return [backend, gesture, *control]

    backend = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('agx_arm_description'), 'launch',
            'bringup_nero.launch.py')),
        launch_arguments={'scene': 'scene_nero_arm.xml', 'rviz': arg('rviz')}.items(),
    )
    # MuJoCo takes a while to load: start the control nodes once the bridge listens
    delay = float(arg('start_delay'))
    return [backend, gesture, TimerAction(period=delay, actions=control)]


def generate_launch_description():
    default_python = os.environ.get('NERO_GESTURE_PYTHON',
                                    '~/.venvs/nero_gestures/bin/python')
    arguments = [
        ('mode', 'sim', 'sim: MuJoCo | real: physical arm'),
        ('python', default_python, 'Interpreter with mediapipe and onnxruntime'),
        ('model', '', 'ONNX gesture model (default: the one in the package)'),
        ('camera', '0', 'Webcam index'),
        ('show_window', 'true', 'Show the camera with the detection'),
        ('max_joint_speed', '', 'rad/s (default: 0.8 sim, 0.3 real)'),
        ('can_port', 'can0', 'mode:=real only'),
        ('speed_percent', '10', 'Real arm speed (%), mode:=real only'),
        ('rviz', 'true', 'mode:=sim only'),
        ('start_delay', '2.0', 'mode:=sim only'),
    ]
    return LaunchDescription(
        [DeclareLaunchArgument(n, default_value=d, description=h) for n, d, h in arguments]
        + [OpaqueFunction(function=launch_setup)])
