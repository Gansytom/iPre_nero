#!/usr/bin/env python3
"""Cube-avoidance hold node.

The arm moves once to `wait_point` (a fixed Cartesian location on the cube's
conveyor path) and holds it indefinitely.  The ONLY thing that ever deviates
the commanded pose is the CBF (Control Barrier Function): when the cube enters
a repulsive ball of radius d_safe centred on itself, the IK target is pushed
outward (preferentially upward via cbf_up_bias).  When the cube leaves, the
arm returns to wait_point automatically.

No intercept planning, no descend timing, no attempts/retreat loop.

                        ┌─────────────────────────────┐
                        │  wait_point (fixed nominal)  │
                        │       + CBF correction       │
  /cube_state ─────────►│    send_pose(wait_point)     │──► input_obj_position
  feedback/joint_states ►│    every ~100 ms            │       → main_node
  ik/ik_result ─────────►│    (or on CBF change)        │       → ik_node
                        └─────────────────────────────┘       → can_module

States
------
  WAIT_ROBOT  wait for feedback/joint_states + downstream subscribers
  HOLD        send wait_point continuously, applying CBF when cube is near
              (singularity recovery lifts z if IK fails)
"""

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray

ARM_JOINTS = [f'joint{i}' for i in range(1, 8)]


class AvoidNode(Node):
    def __init__(self):
        super().__init__('avoid_node')

        # ------------------------------------------------------------------ params
        self.declare_parameter('wait_point', [-0.335, 0.20, 0.090])
        self.declare_parameter('grasp_rpy', [0.0, np.pi / 2, np.pi])
        self.declare_parameter('gripper_closed', 0.045)
        self.declare_parameter('ready_joints',
                               [0.018, 0.577, -0.878, 1.443, 0.64, 0.661, 1.264])
        # motion
        self.declare_parameter('joint_tolerance', 0.02)
        self.declare_parameter('settle_time', 0.3)
        self.declare_parameter('move_timeout', 20.0)
        self.declare_parameter('cube_timeout', 7.0)
        # CBF
        self.declare_parameter('d_safe', 0.12)
        self.declare_parameter('cbf_gain', 1.0)
        self.declare_parameter('cbf_reactivate', 2.0)
        self.declare_parameter('cbf_up_bias', 1.0)
        # singularity recovery
        self.declare_parameter('ik_timeout', 1.5)
        self.declare_parameter('ik_lift_step', 0.02)
        self.declare_parameter('ik_lift_max', 0.12)

        p = lambda name: self.get_parameter(name).value
        self.wait_point     = np.asarray(p('wait_point'), dtype=float)
        self.grasp_rpy      = [float(v) for v in p('grasp_rpy')]
        self.gripper_closed = float(p('gripper_closed'))
        self.ready_joints   = np.asarray(p('ready_joints'), dtype=float)
        self.joint_tol      = float(p('joint_tolerance'))
        self.settle_time    = float(p('settle_time'))
        self.move_timeout   = float(p('move_timeout'))
        self.cube_timeout   = float(p('cube_timeout'))
        self.d_safe         = float(p('d_safe'))
        self.cbf_gain       = float(np.clip(p('cbf_gain'), 0.0, 1.0))
        self.cbf_reactivate = float(p('cbf_reactivate'))
        self.cbf_up_bias    = float(max(p('cbf_up_bias'), 0.0))
        self.ik_timeout     = float(p('ik_timeout'))
        self.ik_lift_step   = float(p('ik_lift_step'))
        self.ik_lift_max    = float(p('ik_lift_max'))

        # ------------------------------------------------------------------ state
        self.state            = None
        self.state_start      = 0.0
        self.q                = None          # latest measured joints (7,)
        self.cube             = None          # (pos, vel, receive_time)
        self.goal_q           = None          # joint target the arm is heading to
        self.goal_time        = 0.0
        self.waiting_ik       = False         # True while waiting for ik/ik_result
        self.goal_source      = None          # 'ik' or 'joint'
        self.last_sent_xyz    = None          # last Cartesian target published
        self.last_cbf_time    = 0.0           # wall time of last CBF re-send
        self.last_pose_send_time = 0.0        # wall time of last send_pose()
        self.nominal_xyz      = None          # z-lift base for recovery
        self.current_z_lift   = 0.0           # z already lifted above nominal
        self.gripper_target   = self.gripper_closed

        # ------------------------------------------------------------------ ROS
        latch = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.joint_goal_pub = self.create_publisher(JointState, 'joint_goal', 10)
        self.target_pub     = self.create_publisher(Float64MultiArray,
                                                    'input_obj_position', 10)
        self.gripper_pub    = self.create_publisher(Float64, 'gripper_command', 10)

        self.create_subscription(JointState, 'feedback/joint_states',
                                 self._fb_cb, 10)
        self.create_subscription(JointState, 'ik/ik_result',
                                 self._ik_cb, latch)
        self.create_subscription(Float64MultiArray, '/cube_state',
                                 self._cube_cb, 10)

        self.set_state('WAIT_ROBOT')
        self.create_timer(0.02, self.step)
        self.get_logger().info(
            f'Avoid node started. '
            f'wait_point={np.round(self.wait_point, 3).tolist()}  '
            f'd_safe={self.d_safe}  cbf_gain={self.cbf_gain}  '
            f'cbf_up_bias={self.cbf_up_bias}')

    # ================================================================ callbacks
    def _fb_cb(self, msg):
        pos = dict(zip(msg.name, msg.position))
        if all(n in pos for n in ARM_JOINTS):
            self.q = np.array([pos[n] for n in ARM_JOINTS])

    def _ik_cb(self, msg):
        pos = dict(zip(msg.name, msg.position))
        if not all(n in pos for n in ARM_JOINTS):
            return
        if self.goal_source != 'ik':
            return
        self.goal_q   = np.array([pos[n] for n in ARM_JOINTS])
        self.goal_time = self.now()
        self.waiting_ik = False
        # Reset recovery counters — IK succeeded.
        self.last_pose_send_time = 0.0
        self.current_z_lift      = 0.0

    def _cube_cb(self, msg):
        data = np.asarray(msg.data, dtype=float)
        if data.shape == (6,):
            self.cube = (data[:3], data[3:], self.now())

    # ================================================================ helpers
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def elapsed(self):
        return self.now() - self.state_start

    def set_state(self, state):
        self.state       = state
        self.state_start = self.now()
        self.get_logger().info(f'State -> {state}')

    # ------------------------------------------------------------------ cube
    def cube_prediction(self, max_age=None):
        if self.cube is None:
            return None
        pos, vel, t = self.cube
        age = self.now() - t
        if age > (self.cube_timeout if max_age is None else max_age):
            return None
        return pos + vel * age, vel

    # ------------------------------------------------------------------ CBF
    def cbf_correct(self, xyz):
        """Push xyz away from the cube if inside the safety ball.

        Escape direction blends radial (cube→target) with world +z so the arm
        lifts up rather than extending sideways into a singularity.
        cbf_gain=0 → no correction; cbf_gain=1 → push to ball surface.
        """
        if self.cbf_gain <= 0.0:
            return xyz
        pred = self.cube_prediction()
        if pred is None:
            return xyz
        p_cube, _ = pred
        xyz   = np.asarray(xyz, dtype=float)
        diff  = xyz - p_cube
        dist  = float(np.linalg.norm(diff))
        if dist >= self.d_safe:
            return xyz
        radial  = diff / dist if dist > 1e-6 else np.array([0., 0., 1.])
        blended = radial + self.cbf_up_bias * np.array([0., 0., 1.])
        nb      = float(np.linalg.norm(blended))
        direction = blended / nb if nb > 1e-6 else np.array([0., 0., 1.])
        p_safe    = p_cube + self.d_safe * direction
        corrected = xyz + self.cbf_gain * (p_safe - xyz)
        self.get_logger().info(
            f'CBF: cube {dist:.3f} m from wait_point; '
            f'escape_z={direction[2]:.2f} (up_bias={self.cbf_up_bias}); '
            f'shift={np.linalg.norm(corrected - xyz):.3f} m',
            throttle_duration_sec=0.5)
        return corrected

    def cbf_active(self, nominal):
        """True when the cube is close enough to trigger continuous CBF re-sends."""
        if self.cbf_gain <= 0.0:
            return False
        pred = self.cube_prediction()
        if pred is None:
            return False
        p_cube, _ = pred
        return float(np.linalg.norm(np.asarray(nominal) - p_cube)) \
               < self.d_safe * self.cbf_reactivate

    # ------------------------------------------------------------------ sends
    def send_pose(self, xyz, _lift=0.0):
        """Publish a Cartesian target through the IK pipeline.

        xyz    : nominal target (before recovery lift).
        _lift  : extra z added for singularity recovery (internal use only).
        """
        xyz_lifted = np.asarray(xyz, dtype=float).copy()
        xyz_lifted[2] += _lift
        xyz_cmd = self.cbf_correct(xyz_lifted)
        msg = Float64MultiArray()
        msg.data = ([float(v) for v in xyz_cmd]
                    + [float(np.degrees(a)) for a in self.grasp_rpy]
                    + [float(self.gripper_target)])
        self.goal_source         = 'ik'
        self.waiting_ik          = True
        self.goal_q              = None
        self.target_pub.publish(msg)
        self.last_sent_xyz       = np.asarray(xyz_cmd, dtype=float)
        self.last_pose_send_time = self.now()
        self.nominal_xyz         = np.asarray(xyz, dtype=float)
        self.current_z_lift      = _lift
        prefix = f'(z+{_lift:.3f} recovery) ' if _lift > 0.0 else ''
        self.get_logger().info(f'Target pose {prefix}{np.round(msg.data, 3).tolist()}')

    def send_gripper(self, width):
        self.gripper_target = float(width)
        self.gripper_pub.publish(Float64(data=float(width)))

    # ------------------------------------------------------------------ hold helpers
    def maybe_resend_cbf(self, nominal, interval=0.1):
        """Re-send the pose at `nominal` with up-to-date CBF correction.

        When the cube is within cbf_reactivate × d_safe, resend every `interval`
        seconds so the arm tracks the deflection continuously.  When the cube
        moves away and the last command was deflected, resend the undeflected
        nominal so the arm returns to wait_point.
        """
        if self.cbf_active(nominal):
            if self.now() - self.last_cbf_time < interval:
                return
            self.last_cbf_time = self.now()
            self.send_pose(nominal)
        else:
            # Cube is far.  If the last sent xyz differs from the pure nominal,
            # the arm was deflected and must return.
            corrected = self.cbf_correct(nominal)
            if (self.last_sent_xyz is not None
                    and np.linalg.norm(corrected - self.last_sent_xyz) > 0.005):
                self.send_pose(nominal)

    def maybe_recover_ik(self):
        """Reactive singularity recovery: lift z and retry if IK times out.

        Returns True when the max lift is exhausted (caller should re-send nominal
        instead of retreating — the arm just stays in HOLD).
        """
        if self.ik_timeout <= 0.0:
            return False
        if not self.waiting_ik or self.goal_source != 'ik':
            return False
        if self.nominal_xyz is None:
            return False
        elapsed = self.now() - self.last_pose_send_time
        if elapsed < self.ik_timeout:
            return False
        new_lift = self.current_z_lift + self.ik_lift_step
        if new_lift > self.ik_lift_max:
            self.get_logger().warn(
                f'IK recovery: lift reached max ({self.ik_lift_max:.3f} m); '
                f're-sending nominal wait_point.')
            return True
        self.get_logger().warn(
            f'IK recovery: no result in {elapsed:.1f}s, '
            f'lifting z by {self.ik_lift_step:.3f} m '
            f'(total {new_lift:.3f}/{self.ik_lift_max:.3f} m).')
        self.send_pose(self.nominal_xyz, _lift=new_lift)
        return False

    def arrived(self):
        if self.q is None or self.goal_q is None or self.waiting_ik:
            return False
        if self.now() - self.goal_time < self.settle_time:
            return False
        return np.max(np.abs(self.q - self.goal_q)) < self.joint_tol

    # ================================================================ state machine
    def step(self):
        s = self.state

        # ---- WAIT_ROBOT: hold until feedback + downstream nodes are up ----------
        if s == 'WAIT_ROBOT':
            connected = (self.joint_goal_pub.get_subscription_count() > 0
                         and self.gripper_pub.get_subscription_count() > 0
                         and self.target_pub.get_subscription_count() > 0)
            if self.q is None or not connected:
                if self.elapsed() > 5.0:
                    self.get_logger().warn(
                        'Waiting for feedback/joint_states and '
                        'for can_module / main_node…',
                        throttle_duration_sec=5.0)
                return
            # Gripper stays closed from the very start.
            self.send_gripper(self.gripper_closed)
            # Go straight to the fixed wait point (no high ready pose).
            self.send_pose(self.wait_point)
            self.set_state('HOLD')

        # ---- HOLD: sit at wait_point; CBF deviates, arm returns automatically --
        elif s == 'HOLD':
            # 1. Singularity recovery: if IK timed out, lift z and retry.
            if self.maybe_recover_ik():
                # Max lift reached — reset and re-send the plain nominal so the
                # arm tries from scratch rather than getting stuck.
                self.current_z_lift = 0.0
                self.send_pose(self.wait_point)
                return
            # 2. Continuous CBF tracking: deflect when cube near, return when far.
            self.maybe_resend_cbf(self.wait_point)


def main(args=None):
    rclpy.init(args=args)
    node = AvoidNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
