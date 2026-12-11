#!/usr/bin/env python3
"""Waypoint generator for the cube-avoidance routine.

This node ONLY produces the nominal motion: it commands the Cartesian waypoints of
the straight line between `point_a` and `point_b` (sweeping for `sweep_time`, one
A->B pass takes `leg_time`) and converts nothing to joint space.  The joint angles
are computed downstream by ik_node.  This node never bends the path around the
cube; its only cube-related output is a keep-out sphere per cube on
`/cbf_obstacle` (8 floats per cube: [x, y, z, vx, vy, vz, radius, gamma]) that
the multi-obstacle CBF inside ik_node enforces simultaneously.

The safety filter therefore lives in the IK layer: ik_node filters the joint
commands it streams so the TCP cannot enter that ball.  When the cube leaves, the
next periodic waypoint sends the arm back onto the line.

After `sweep_time` the arm freezes at its current path point (the keep-out ball
is still advertised, so ik_node keeps filtering).

                        ┌───────────────────────────────────┐
  /cube_state ─────────►│  nominal(t) = A + u(t)*(B - A)     │──► input_obj_position
  feedback/joint_states ►│  published every control_period   │       → main_node
  ik/ik_result ─────────►│  (or on singularity recovery)     │       → ik_node
                        └───────────────────────────────────┘       → can_module
  /cube_state ─────────►  keep-out ball [x,y,z,r,gain] ──► /cbf_obstacle
                                                                    → ik_node (CBF)

States
------
  WAIT_ROBOT  wait for feedback/joint_states + downstream subscribers
  HOLD        follow the A<->B path; advertise the keep-out ball; IK-recovery lifts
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
        # sweep path
        self.declare_parameter('point_a', [-0.335, 0.13, 0.090])
        self.declare_parameter('point_b', [-0.335, 0.27, 0.090])
        self.declare_parameter('leg_time', 6.0)
        self.declare_parameter('sweep_time', 30.0)
        self.declare_parameter('control_period', 0.05)
        # arm / gripper
        self.declare_parameter('grasp_rpy', [0.0, np.pi / 2, np.pi])
        self.declare_parameter('gripper_closed', 0.0)
        self.declare_parameter('ready_joints',
                               [0.018, 0.577, -0.878, 1.443, 0.64, 0.661, 1.264])
        # kept for compatibility (unused by the sweep)
        self.declare_parameter('joint_tolerance', 0.02)
        self.declare_parameter('settle_time', 0.3)
        self.declare_parameter('move_timeout', 20.0)
        self.declare_parameter('cube_timeout', 7.0)
        # Source of the cube state [x, y, z, vx, vy, vz] used to build the keep-out
        # ball.  '/cube_state' is the sensor estimator (cube_tracker_node); in sim the
        # bridge also publishes the true cube state on '/sim/cube_state'.  The launch
        # file selects '/sim/cube_state' in sim mode so the CBF sees the real cube
        # instead of the noisy estimate.
        self.declare_parameter('cube_state_topic', '/cube_state')
        # Optional multi-cube topic (sim bridge): concatenated [x, y, z, vx, vy, vz]
        # per cube.  When set, this node advertises the keep-out ball of the cube
        # nearest the current nominal target, so the single-obstacle CBF in ik_node
        # deals with the cubes in temporal order as the arm sweeps.
        self.declare_parameter('cubes_state_topic', '')
        # keep-out sphere advertised to the CBF in ik_node (this node never uses it)
        self.declare_parameter('d_safe', 0.12)
        # The keep-out radius grows while the cube is only PREDICTED (blind zone, arm
        # occluding the sensor): r = d_safe + speed_uncertainty * |v| * age, capped at
        # d_safe_max. speed_uncertainty = relative error of the frozen speed (0 = off).
        self.declare_parameter('speed_uncertainty', 0.0)
        self.declare_parameter('d_safe_max', 0.20)
        self.declare_parameter('cbf_gain', 0.15)
        # singularity recovery
        self.declare_parameter('ik_timeout', 1.5)
        self.declare_parameter('ik_lift_step', 0.02)
        self.declare_parameter('ik_lift_max', 0.12)

        p = lambda name: self.get_parameter(name).value
        self.point_a      = np.asarray(p('point_a'), dtype=float)
        self.point_b      = np.asarray(p('point_b'), dtype=float)
        self.leg_time     = max(float(p('leg_time')), 0.1)
        self.sweep_time   = max(float(p('sweep_time')), 0.0)
        self.control_period = max(float(p('control_period')), 0.01)
        self.grasp_rpy    = [float(v) for v in p('grasp_rpy')]
        self.gripper_closed = float(p('gripper_closed'))
        self.ready_joints = np.asarray(p('ready_joints'), dtype=float)
        self.joint_tol    = float(p('joint_tolerance'))
        self.settle_time  = float(p('settle_time'))
        self.move_timeout = float(p('move_timeout'))
        self.cube_timeout = float(p('cube_timeout'))
        self.cube_state_topic = str(p('cube_state_topic'))
        self.cubes_state_topic = str(p('cubes_state_topic'))
        self.d_safe       = float(p('d_safe'))
        self.speed_unc    = float(p('speed_uncertainty'))
        self.d_safe_max   = max(float(p('d_safe_max')), self.d_safe)
        self.cbf_gain     = float(np.clip(p('cbf_gain'), 0.0, 1.0))
        self.ik_timeout   = float(p('ik_timeout'))
        self.ik_lift_step = float(p('ik_lift_step'))
        self.ik_lift_max  = float(p('ik_lift_max'))

        # ------------------------------------------------------------------ state
        self.state            = None
        self.state_start      = 0.0
        self.q                = None          # latest measured joints (7,)
        self.cube             = None          # (pos, vel, receive_time)
        self.cubes            = []            # list of (pos, vel, receive_time)
        self.goal_q           = None
        self.goal_time        = 0.0
        self.waiting_ik       = False         # waiting for ik/ik_result
        self.goal_source      = None          # 'ik' or 'joint'
        self.last_pose_send_time = 0.0

        # singularity recovery
        self.nominal_xyz      = None          # path point being tracked
        self.current_z_lift   = 0.0
        self.in_recovery      = False

        # sweep timing
        self.sweep_start      = 0.0
        self.last_nominal_send = 0.0
        self.frozen_nominal   = None          # set once sweep_time elapses
        self.sweep_finished   = False
        self.gripper_target   = self.gripper_closed

        # ------------------------------------------------------------------ ROS
        latch = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.joint_goal_pub = self.create_publisher(JointState, 'joint_goal', 10)
        self.target_pub     = self.create_publisher(Float64MultiArray,
                                                    'input_obj_position', 10)
        self.gripper_pub    = self.create_publisher(Float64, 'gripper_command', 10)
        # keep-out spheres for the CBF inside ik_node: one [x, y, z, vx, vy, vz,
        # radius, gain] group per cube (multi-obstacle CBF enforced at once)
        self.obstacle_pub   = self.create_publisher(Float64MultiArray,
                                                    '/cbf_obstacle', 10)

        self.create_subscription(JointState, 'feedback/joint_states',
                                 self._fb_cb, 10)
        self.create_subscription(JointState, 'ik/ik_result',
                                 self._ik_cb, latch)
        self.create_subscription(Float64MultiArray, self.cube_state_topic,
                                 self._cube_cb, 10)
        if self.cubes_state_topic:
            self.create_subscription(Float64MultiArray, self.cubes_state_topic,
                                     self._cubes_cb, 10)

        self.set_state('WAIT_ROBOT')
        self.create_timer(0.02, self.step)
        self.get_logger().info(
            f'Avoid node started. '
            f'A={np.round(self.point_a, 3).tolist()} '
            f'B={np.round(self.point_b, 3).tolist()} '
            f'leg_time={self.leg_time}  sweep_time={self.sweep_time}  '
            f'keep-out ball r={self.d_safe}  gain={self.cbf_gain} '
            f'(enforced by ik_node, cube src={self.cube_state_topic})')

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
        self.goal_q     = np.array([pos[n] for n in ARM_JOINTS])
        self.goal_time  = self.now()
        self.waiting_ik = False
        # IK succeeded — recovery is over.
        self.last_pose_send_time = 0.0
        self.current_z_lift      = 0.0
        self.in_recovery         = False

    def _cube_cb(self, msg):
        data = np.asarray(msg.data, dtype=float)
        if data.shape == (6,):
            self.cube = (data[:3], data[3:], self.now())

    def _cubes_cb(self, msg):
        data = np.asarray(msg.data, dtype=float)
        if data.size < 6 or data.size % 6 != 0:
            return
        t = self.now()
        self.cubes = [(data[i:i + 3].copy(), data[i + 3:i + 6].copy(), t)
                      for i in range(0, data.size, 6)]

    # ================================================================ helpers
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def elapsed(self):
        return self.now() - self.state_start

    def set_state(self, state):
        self.state       = state
        self.state_start = self.now()
        self.get_logger().info(f'State -> {state}')

    # ------------------------------------------------------------------ path
    def path_point(self, t):
        """Point on the A<->B line at absolute time t (no sweep-time clamp)."""
        elapsed = max(t - self.sweep_start, 0.0)
        phase   = (elapsed % (2.0 * self.leg_time)) / self.leg_time  # 0..2
        u       = phase if phase <= 1.0 else 2.0 - phase             # 0..1..0
        return self.point_a + u * (self.point_b - self.point_a)

    def nominal_at(self, t):
        """Nominal target at time t: triangular sweep until sweep_time, then hold."""
        if self.frozen_nominal is not None:
            return self.frozen_nominal.copy()
        # sweep_time <= 0: sweep forever
        if self.sweep_time > 0.0 and t - self.sweep_start >= self.sweep_time:
            self.frozen_nominal = self.path_point(self.sweep_start + self.sweep_time)
            self.sweep_finished = True
            self.get_logger().info(
                f'Sweep finished after {self.sweep_time:.1f} s; '
                f'holding {np.round(self.frozen_nominal, 3).tolist()}')
            return self.frozen_nominal.copy()
        return self.path_point(t)

    # ------------------------------------------------------------------ cube / CBF
    def cube_prediction(self, max_age=None, with_age=False):
        if self.cube is None:
            return None
        pos, vel, t = self.cube
        age = self.now() - t
        if age > (self.cube_timeout if max_age is None else max_age):
            return None
        return (pos + vel * age, vel, age) if with_age else (pos + vel * age, vel)

    def keep_out_radius(self, vel, age):
        """d_safe, grown with the prediction uncertainty (speed error x time unseen)."""
        r = self.d_safe + self.speed_unc * float(np.linalg.norm(vel)) * max(age, 0.0)
        return min(r, self.d_safe_max)

    def _predicted_cubes(self):
        """Predicted (pos, vel) of every fresh cube.

        In sim several cubes travel the belt at once; each gets its own keep-out
        sphere so ik_node's CBF can enforce all of them simultaneously.  Falls back
        to the single-cube topic when no multi-cube data is available.
        """
        if not self.cubes:
            pred = self.cube_prediction(with_age=True)
            return [pred] if pred is not None else []
        out = []
        now = self.now()
        for pos, vel, t in self.cubes:
            age = now - t
            if age > self.cube_timeout:
                continue
            out.append((pos + vel * age, vel, age))
        return out

    def publish_obstacle(self):
        """Advertise one keep-out sphere per cube.

        Message is N groups of 8 floats:
            [x, y, z, vx, vy, vz, radius, gamma] per cube.
        ik_node enforces all of them at once (multi-obstacle CBF) and the MuJoCo
        bridge draws one keep-out sphere per cube from the same message.
        """
        cubes = self._predicted_cubes()
        if not cubes:
            return
        msg = Float64MultiArray()
        for p_cube, v_cube, age in cubes:
            msg.data.extend([
                float(p_cube[0]), float(p_cube[1]), float(p_cube[2]),
                float(v_cube[0]), float(v_cube[1]), float(v_cube[2]),
                float(self.keep_out_radius(v_cube, age)), float(self.cbf_gain),
            ])
        self.obstacle_pub.publish(msg)

    # ------------------------------------------------------------------ sends
    def send_pose(self, xyz, _lift=0.0):
        """Publish a Cartesian target through the IK pipeline (no CBF here)."""
        xyz_lifted = np.asarray(xyz, dtype=float).copy()
        xyz_lifted[2] += _lift
        msg = Float64MultiArray()
        msg.data = ([float(v) for v in xyz_lifted]
                    + [float(np.degrees(a)) for a in self.grasp_rpy]
                    + [float(self.gripper_target)])
        self.goal_source         = 'ik'
        self.waiting_ik          = True
        self.goal_q              = None
        self.target_pub.publish(msg)
        self.last_pose_send_time = self.now()
        self.nominal_xyz         = np.asarray(xyz, dtype=float)
        self.current_z_lift      = _lift
        prefix = f'(z+{_lift:.3f} recovery) ' if _lift > 0.0 else ''
        self.get_logger().info(
            f'Target pose {prefix}{np.round(msg.data, 3).tolist()}')

    def send_gripper(self, width):
        self.gripper_target = float(width)
        self.gripper_pub.publish(Float64(data=float(width)))

    def maybe_recover_ik(self):
        """Lift z and retry when IK times out.  Returns True at max lift."""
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
                f're-sending current path point.')
            return True
        self.get_logger().warn(
            f'IK recovery: no result in {elapsed:.1f}s, '
            f'lifting z by {self.ik_lift_step:.3f} m '
            f'(total {new_lift:.3f}/{self.ik_lift_max:.3f} m).')
        self.send_pose(self.nominal_xyz, _lift=new_lift)
        self.in_recovery = True
        return False

    # ================================================================ state machine
    def step(self):
        s = self.state

        # ---- WAIT_ROBOT ---------------------------------------------------------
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
            self.send_gripper(self.gripper_closed)
            self.sweep_start       = self.now()
            self.last_nominal_send = self.sweep_start
            self.send_pose(self.point_a)
            self.set_state('HOLD')

# ---- HOLD: follow A<->B, advertise the cube keep-out ball -----
        elif s == 'HOLD':
            # The nominal path is sent untouched; ik_node's CBF keeps the TCP out
            # of the keep-out ball while tracking it.
            self.publish_obstacle()
            if self.now() - self.last_nominal_send >= self.control_period:
                self.last_nominal_send = self.now()
                self.send_pose(self.nominal_at(self.now()))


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
