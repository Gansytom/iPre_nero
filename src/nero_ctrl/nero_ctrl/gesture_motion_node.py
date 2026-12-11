#!/usr/bin/env python3
"""Answers recognised gestures with arm motions.

  gesture (String)  hello -> wave with the gripper tilted up, six-seven -> end effector up and down,
                    circle / square / triangle -> draws that figure in the air,
                    grip -> turns the gripper so it closes vertically, then closes and
                    opens it grip_cycles times
  -> joint_goal (streamed) -> can_module -> control/move_j
  -> gripper_command (width, m) -> can_module -> control/joint_states

gesture_busy (Bool, latched) is true while the arm is moving; gestures received
meanwhile are ignored.
"""
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, String

from nero_ctrl.gesture_motions import (
    ARM_JOINTS, FIGURES, MotionPlanner, timed, transfer)
from nero_ctrl.main_node import find_scene_xml

RATE = 50.0


class GestureMotionNode(Node):
    def __init__(self):
        super().__init__('gesture_motion_node')
        self.declare_parameter('home_joints', [0.0, -0.40, 0.0, 2.0, 0.0, 0.0, 0.0])
        self.declare_parameter('max_joint_speed', 0.5)      # rad/s
        self.declare_parameter('centre_offset', [0.0, 0.0, 0.10])   # m from home
        self.declare_parameter('wave_height', 0.20)         # m above home
        self.declare_parameter('wave_up', 75.0)             # deg the gripper tilts up
        self.declare_parameter('wave_width', 0.10)          # m to each side
        self.declare_parameter('wave_tilt', 30.0)           # deg to each side
        self.declare_parameter('wave_seconds', 5.0)
        self.declare_parameter('up_down_amplitude', 0.08)   # m
        self.declare_parameter('up_down_seconds', 6.0)
        self.declare_parameter('figure_radius', 0.08)       # m
        self.declare_parameter('figure_seconds', 6.0)
        self.declare_parameter('gripper_closed', 0.0)       # total width, m (0 to 0.1)
        self.declare_parameter('gripper_open', 0.035)       # short stroke = faster
        self.declare_parameter('grip_roll', 90.0)           # deg: fingers close vertically
        self.declare_parameter('gripper_tolerance', 0.005)  # m: position reached
        self.declare_parameter('grip_timeout', 5.0)         # s per close/open (e.g. blocked)
        self.declare_parameter('grip_pause_seconds', 0.1)   # pause once it got there
        self.declare_parameter('grip_cycles', 3)
        p = lambda name: self.get_parameter(name).value
        self.speed = float(p('max_joint_speed'))
        self.gripper_closed = float(p('gripper_closed'))
        self.gripper_open = float(p('gripper_open'))
        self.gripper_tolerance = float(p('gripper_tolerance'))
        self.grip_timeout = float(p('grip_timeout'))
        self.grip_pause = float(p('grip_pause_seconds'))
        self.grip_cycles = int(p('grip_cycles'))

        # planned once at start-up, so a bad parameter fails here and not mid-motion
        planner = MotionPlanner(find_scene_xml(), p('home_joints'), p('centre_offset'))
        self.planner = planner
        self.motions = {
            'hello': (planner.wave(p('wave_height'), p('wave_width'), np.radians(p('wave_tilt')),
                                   p('wave_up')),
                      p('wave_seconds')),
            'six-seven': (planner.up_down(p('up_down_amplitude')), p('up_down_seconds')),
        }
        for figure in FIGURES:
            self.motions[figure] = (planner.figure(figure, p('figure_radius')),
                                    p('figure_seconds'))
        self.grip_q = planner.grip_pose(float(p('grip_roll')))

        self.q = None
        self.feedback_time = 0.0
        self.ready = False
        self.trajectory = None
        self.gripper_events = {}   # trajectory step -> gripper width to send there
        self.gripper_width = None
        self.gripper_wait = None   # (target width, time sent) while the gripper moves
        self.step_index = 0

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.goal_pub = self.create_publisher(JointState, 'joint_goal', 10)
        self.gripper_pub = self.create_publisher(Float64, 'gripper_command', 10)
        self.busy_pub = self.create_publisher(Bool, 'gesture_busy', latched)
        self.create_subscription(JointState, 'feedback/joint_states', self.on_feedback, 10)
        self.create_subscription(String, 'gesture', self.on_gesture, 10)
        self.create_timer(1.0 / RATE, self.step)
        self.busy_pub.publish(Bool(data=True))   # until the arm has reached home
        self.get_logger().info('Motions planned. Waiting for the arm to reach home.')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_feedback(self, msg):
        position = dict(zip(msg.name, msg.position))
        if not all(n in position for n in ARM_JOINTS):
            return
        self.q = np.array([position[n] for n in ARM_JOINTS])
        self.gripper_width = position.get('gripper')
        self.feedback_time = self.now()
        if not self.ready and np.abs(self.q - self.planner.home).max() < 0.1:
            self.ready = True
            self.busy_pub.publish(Bool(data=False))
            self.get_logger().info('Arm at home. Ready for gestures.')

    def on_gesture(self, msg):
        name = msg.data
        if name not in self.motions and name != 'grip':
            self.get_logger().warn(f'No motion for gesture "{name}".')
            return
        if not self.ready or self.trajectory is not None:
            self.get_logger().info(f'Ignoring "{name}": the arm is not ready.')
            return
        if self.now() - self.feedback_time > 0.5:
            self.get_logger().error('No recent joint feedback, not moving.')
            return
        if name == 'grip':
            trajectory, events = self.grip_routine()
        else:
            trajectory, events = self.arm_motion(name), {}
        if trajectory is None:
            return
        self.trajectory, self.gripper_events = trajectory, events
        self.step_index = 0
        self.busy_pub.publish(Bool(data=True))
        if name == 'grip':
            self.get_logger().info(f'Gesture "grip": closing the gripper {self.grip_cycles} times.')
        else:
            self.get_logger().info(f'Gesture "{name}": moving for '
                                   f'{len(self.trajectory) / RATE:.1f} s.')

    def arm_motion(self, name):
        path, seconds = self.motions[name]
        motion = timed(path, seconds, self.speed, RATE)
        there = transfer(self.q, motion[0], self.speed, RATE)
        back = transfer(motion[-1], self.planner.home, self.speed, RATE)
        try:
            self.planner.check(there)
            self.planner.check(back)
        except ValueError as error:
            self.get_logger().error(f'Not moving: {error}')
            return None
        return np.concatenate([there, motion, back])

    def grip_routine(self):
        """Turn the gripper so it closes vertically, close and open it grip_cycles
        times, and go back home. At each close/open step() waits until the gripper
        got there, then pauses grip_pause."""
        there = transfer(self.q, self.grip_q, self.speed, RATE)
        back = transfer(self.grip_q, self.planner.home, self.speed, RATE)
        try:
            self.planner.check(there)
            self.planner.check(back)
        except ValueError as error:
            self.get_logger().error(f'Not moving: {error}')
            return None, {}
        hold = max(1, int(self.grip_pause * RATE))
        widths = [self.gripper_closed, self.gripper_open] * self.grip_cycles
        events = {len(there) + k * hold: width for k, width in enumerate(widths)}
        still = np.repeat(self.grip_q[None], hold * len(widths), axis=0)
        return np.concatenate([there, still, back]), events

    def step(self):
        if self.trajectory is None:
            return
        if self.now() - self.feedback_time > 0.5:
            self.get_logger().error('Joint feedback lost, motion aborted.')
            self.finish()
            return
        msg = JointState()
        msg.name = list(ARM_JOINTS)
        msg.position = self.trajectory[self.step_index].tolist()
        self.goal_pub.publish(msg)
        if self.step_index in self.gripper_events:
            target = self.gripper_events[self.step_index]
            if self.gripper_wait is None:
                self.gripper_pub.publish(Float64(data=target))
                self.gripper_wait = (target, self.now())
            if not self.gripper_arrived():
                return   # stay on this step until the gripper got there
            self.gripper_wait = None
        self.step_index += 1
        if self.step_index == len(self.trajectory):
            self.finish()

    def gripper_arrived(self):
        target, sent = self.gripper_wait
        if (self.gripper_width is not None
                and abs(self.gripper_width - target) < self.gripper_tolerance):
            return True
        if self.now() - sent > self.grip_timeout:
            self.get_logger().warn(
                f'Gripper did not reach {target:.3f} m in {self.grip_timeout:.0f} s '
                f'(at {self.gripper_width}): going on.')
            return True
        return False

    def finish(self):
        self.trajectory = None
        self.gripper_wait = None
        self.busy_pub.publish(Bool(data=False))
        self.get_logger().info('Motion finished.')


def main(args=None):
    rclpy.init(args=args)
    node = GestureMotionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
