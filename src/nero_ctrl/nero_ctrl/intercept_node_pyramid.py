#!/usr/bin/env python3
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, Float64, Float64MultiArray

"""Intercepts cubes moving on the conveyor and stacks them into a pyramid
(real arm or MuJoCo bridge).

Inputs
  /cube_state            [x, y, z, vx, vy, vz] (cube_tracker_node), robot base frame
  feedback/joint_states  joint1..7 + 'gripper' (total width, m)  -- real arm and bridge
  ik/ik_result           last joint goal computed by ik_node (to know when the arm arrived)

Outputs (can_module is the only node that talks to the arm)
  joint_goal             JointState, joint-space goal (ready pose)
  input_obj_position     [x, y, z, roll, pitch, yaw (deg), gripper] -> main_node (deg->rad)
                         -> ik_node -> can_module (gripper value ignored: forward_ik_gripper=false)
  gripper_command        Float64, gripper width in m

Every step waits until the arm actually reached its goal (feedback). If the arm gets
to the conveyor too late it re-plans a later intercept point, and if the grasp fails
it retreats and tries again with the next estimate.

Pyramid: pyramid_layers = [3, 2, 1] means 3 cubes on the base row (along the robot
y axis), 2 on the second row (each one centred over a gap) and 1 on top = 6 cubes.

States
  WAIT_ROBOT -> MOVE_READY -> WAIT_CUBE -> PREGRASP -> DESCEND -> WAIT_ARRIVAL
  -> CLOSE -> LIFT -> TRANSPORT -> PLACE_DESCEND -> RELEASE -> PLACE_RETREAT
  -> MOVE_READY (next cube)  ...  -> DONE after the last cube
  (RETREAT -> MOVE_READY on a missed grasp; a dropped cube also goes back to MOVE_READY)
"""

ARM_JOINTS = [f'joint{i}' for i in range(1, 8)]


class InterceptNode(Node):
    def __init__(self):
        super().__init__('intercept_node')

        # ---------------- parameters (see config/cube_intercept.yaml) ----------------
        self.declare_parameter('ready_joints', [0.724, 0.69, -1.208, 1.49, 0.743, 0.527, 1.382])
        self.declare_parameter('grasp_rpy', [0.0, np.pi / 2, np.radians(-150.0)])
        self.declare_parameter('intercept_x_range', [-0.45, -0.30])
        self.declare_parameter('intercept_y_range', [-0.10, 0.15])
        self.declare_parameter('pregrasp_z', 0.16)
        self.declare_parameter('grasp_z_offset', -0.004)
        self.declare_parameter('lift_z', 0.16)
        self.declare_parameter('gripper_open', 0.10)       # total width, m
        self.declare_parameter('gripper_closed', 0.0)
        self.declare_parameter('grasp_min_width', 0.015)   # narrower than this = missed
        # Time from "start moving to the conveyor" until the gripper waits at grasp
        # height (IK + pregrasp + descend). Too short is recovered by re-planning.
        self.declare_parameter('approach_time', 5.0)
        self.declare_parameter('descend_time', 2.0)
        self.declare_parameter('time_margin', 0.5)
        self.declare_parameter('close_lead_time', 0.15)    # s the fingers need to close
        self.declare_parameter('close_wait', 1.5)          # s before checking the grasp
        self.declare_parameter('min_speed', 0.01)          # m/s, slower = static cube
        # arrival detection
        self.declare_parameter('joint_tolerance', 0.02)    # rad
        self.declare_parameter('settle_time', 0.3)         # s without new IK goals
        self.declare_parameter('move_timeout', 20.0)       # s
        self.declare_parameter('cube_timeout', 3.0)        # s to keep predicting without data
        self.declare_parameter('max_attempts', 3)          # grasp attempts PER cube

        # ---- pyramid ----
        self.declare_parameter('pyramid_layers', [3, 2, 1])      # cubes per row, bottom first
        self.declare_parameter('pyramid_center', [-0.15, 0.0])   # x, y of the pyramid centre (base frame)
        self.declare_parameter('cube_size', 0.04)                # cube edge, m (check scene.xml!)
        self.declare_parameter('block_gap', 0.01)                # gap between neighbours, m
        self.declare_parameter('use_pick_height_as_base', True)  # floor of pyramid = conveyor height
        self.declare_parameter('pyramid_base_z', 0.0)            # cube-centre z of row 0 if not above
        self.declare_parameter('place_hover', 0.07)              # m above the place point when moving
        self.declare_parameter('drop_clearance', 0.005)          # m above the target when releasing
        self.declare_parameter('release_wait', 1.0)              # s waiting after opening the gripper

        p = lambda name: self.get_parameter(name).value
        self.ready_joints = np.asarray(p('ready_joints'), dtype=float)
        self.grasp_rpy = [float(v) for v in p('grasp_rpy')]
        self.x_range = [float(v) for v in p('intercept_x_range')]
        self.y_range = [float(v) for v in p('intercept_y_range')]
        self.pregrasp_z = float(p('pregrasp_z'))
        self.grasp_z_offset = float(p('grasp_z_offset'))
        self.lift_z = float(p('lift_z'))
        self.gripper_open = float(p('gripper_open'))
        self.gripper_closed = float(p('gripper_closed'))
        self.grasp_min_width = float(p('grasp_min_width'))
        self.approach_time = float(p('approach_time'))
        self.descend_time = float(p('descend_time'))
        self.time_margin = float(p('time_margin'))
        self.close_lead_time = float(p('close_lead_time'))
        self.close_wait = float(p('close_wait'))
        self.min_speed = float(p('min_speed'))
        self.joint_tol = float(p('joint_tolerance'))
        self.settle_time = float(p('settle_time'))
        self.move_timeout = float(p('move_timeout'))
        self.cube_timeout = float(p('cube_timeout'))
        self.max_attempts = int(p('max_attempts'))

        self.pyramid_layers = [int(v) for v in p('pyramid_layers')]
        self.pyramid_center = [float(v) for v in p('pyramid_center')]
        self.cube_size = float(p('cube_size'))
        self.block_gap = float(p('block_gap'))
        self.use_pick_height = bool(p('use_pick_height_as_base'))
        self.base_z = None if self.use_pick_height else float(p('pyramid_base_z'))
        self.place_hover = float(p('place_hover'))
        self.drop_clearance = float(p('drop_clearance'))
        self.release_wait = float(p('release_wait'))

        # ---------------- state ----------------
        self.state = None
        self.state_start = 0.0
        self.q = None                 # current arm joints
        self.gripper_width = None
        self.cube = None              # (pos, vel, receive time)
        self.goal_q = None            # joint goal the arm is moving to
        self.goal_time = None         # when that goal was last updated
        self.waiting_ik = False       # a Cartesian target was sent, its IK result is pending
        self.goal_source = None       # 'joint' (joint_goal) or 'ik' (Cartesian target)
        self.intercept = None
        self.motion_dir = None
        self.attempts = 0             # grasp attempts for the current cube
        self.gripper_target = self.gripper_open   # last commanded width

        # pyramid bookkeeping
        self.slots = self.build_pyramid_slots()   # [(layer, x, y), ...] in build order
        self.blocks_placed = 0
        self.place_xy = None
        self.place_z = None
        self.hover_z = None

        # ---------------- ROS interfaces ----------------
        latch_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.joint_goal_pub = self.create_publisher(JointState, 'joint_goal', 10)
        self.target_pub = self.create_publisher(Float64MultiArray, 'input_obj_position', 10)
        self.gripper_pub = self.create_publisher(Float64, 'gripper_command', 10)
        # Solo simulacion: avisa al bridge de MuJoCo para que ponga el siguiente cubo
        self.next_cube_pub = self.create_publisher(Empty, '/sim/next_cube', 10)

        self.create_subscription(JointState, 'feedback/joint_states', self.feedback_callback, 10)
        self.create_subscription(JointState, 'ik/ik_result', self.ik_result_callback, latch_qos)
        self.create_subscription(Float64MultiArray, '/cube_state', self.cube_callback, 10)

        self.set_state('WAIT_ROBOT')
        self.create_timer(0.02, self.step)
        self.get_logger().info(
            f'Intercept node started. Pyramid of {len(self.slots)} cubes '
            f'(rows {self.pyramid_layers}) at {self.pyramid_center}.')

    # ======================= pyramid layout =======================
    def build_pyramid_slots(self):
        """Slot list [(layer, x, y)] bottom row first. Each row is centred on the
        pyramid centre along y, so a row of n cubes sits on the gaps of the row below."""
        pitch = self.cube_size + self.block_gap
        cx, cy = self.pyramid_center
        slots = []
        for layer, n in enumerate(self.pyramid_layers):
            for i in range(n):
                slots.append((layer, cx, cy + (i - (n - 1) / 2.0) * pitch))

        # sanity check: the pyramid must not sit inside the conveyor intercept region,
        # otherwise a placed cube could be mistaken for a new one.
        ys = [s[2] for s in slots]
        half = self.cube_size / 2.0
        x_overlap = cx + half >= self.x_range[0] and cx - half <= self.x_range[1]
        y_overlap = max(ys) + half >= self.y_range[0] and min(ys) - half <= self.y_range[1]
        if x_overlap and y_overlap:
            self.get_logger().warn('The pyramid footprint overlaps the intercept region; '
                                   'move pyramid_center.')
        return slots

    # ======================= callbacks =======================
    def feedback_callback(self, msg):
        pos = dict(zip(msg.name, msg.position))
        if all(n in pos for n in ARM_JOINTS):
            self.q = np.array([pos[n] for n in ARM_JOINTS])
        if 'gripper' in pos:
            self.gripper_width = float(pos['gripper'])

    def ik_result_callback(self, msg):
        pos = dict(zip(msg.name, msg.position))
        if not all(n in pos for n in ARM_JOINTS):
            return
        if self.goal_source != 'ik':
            return   # the arm is following a joint-space goal, not an IK result
        self.goal_q = np.array([pos[n] for n in ARM_JOINTS])
        self.goal_time = self.now()
        self.waiting_ik = False

    def cube_callback(self, msg):
        data = np.asarray(msg.data, dtype=float)
        if data.shape == (6,):
            self.cube = (data[:3], data[3:], self.now())

    # ======================= helpers =======================
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def elapsed(self):
        return self.now() - self.state_start

    def set_state(self, state):
        self.state = state
        self.state_start = self.now()
        self.get_logger().info(f'State -> {state}')

    def cube_prediction(self, max_age=None):
        """Predicted cube (pos, vel) now, or None if there is no recent estimate."""
        if self.cube is None:
            return None
        pos, vel, t = self.cube
        age = self.now() - t
        if age > (self.cube_timeout if max_age is None else max_age):
            return None
        return pos + vel * age, vel

    def send_joint_goal(self, q):
        msg = JointState()
        msg.name = list(ARM_JOINTS)
        msg.position = [float(v) for v in q]
        self.joint_goal_pub.publish(msg)
        self.goal_q = np.asarray(q, dtype=float)
        self.goal_time = self.now()
        self.goal_source = 'joint'
        self.waiting_ik = False

    def send_pose(self, xyz):
        msg = Float64MultiArray()
        # main_node expects roll/pitch/yaw in degrees and a 7th gripper element; the
        # gripper is driven by gripper_command, the value here is only informative.
        msg.data = ([float(v) for v in xyz] + [float(np.degrees(a)) for a in self.grasp_rpy]
                    + [float(self.gripper_target)])
        self.goal_source = 'ik'
        self.waiting_ik = True
        self.goal_q = None
        self.target_pub.publish(msg)
        self.get_logger().info(f'Target pose: {np.round(msg.data, 3).tolist()}')

    def send_gripper(self, width):
        self.gripper_target = float(width)
        self.gripper_pub.publish(Float64(data=float(width)))

    def arrived(self):
        """True when the arm is at its goal and no new IK goals arrived for settle_time."""
        if self.q is None or self.goal_q is None or self.waiting_ik:
            return False
        if self.now() - self.goal_time < self.settle_time:
            return False
        return np.max(np.abs(self.q - self.goal_q)) < self.joint_tol

    def move_timed_out(self):
        if self.elapsed() > self.move_timeout:
            self.get_logger().error(f'{self.state}: the arm did not reach its goal in '
                                    f'{self.move_timeout:.0f} s (IK failed or arm blocked).')
            return True
        return False

    def holding_cube(self):
        """False if the gripper closed completely (cube slipped out). Unknown = assume yes."""
        return self.gripper_width is None or self.gripper_width >= self.grasp_min_width

    def in_region(self, point):
        return (self.x_range[0] <= point[0] <= self.x_range[1]
                and self.y_range[0] <= point[1] <= self.y_range[1])

    def plan_intercept(self, t_needed):
        """Earliest point of the predicted straight path inside the reachable region
        that the cube reaches after t_needed seconds. Static cube: its own position."""
        pred = self.cube_prediction()
        if pred is None:
            return None
        pos, vel = pred
        speed = np.linalg.norm(vel)
        if speed < self.min_speed:
            return (pos, 0.0, None) if self.in_region(pos) else None
        for t in np.arange(t_needed, 60.0, 0.05):
            point = pos + vel * t
            if self.in_region(point):
                return point, t, vel / speed
        return None

    def time_to_intercept(self):
        """Seconds until the cube reaches the intercept point (negative = it passed)."""
        pred = self.cube_prediction()
        if pred is None or self.motion_dir is None:
            return None
        pos, vel = pred
        speed = max(np.linalg.norm(vel), 1e-6)
        return np.dot(self.intercept - pos, self.motion_dir) / speed

    def go_pregrasp(self, t_needed, reason=''):
        plan = self.plan_intercept(t_needed)
        if plan is None:
            if self.state == 'WAIT_CUBE':
                # already at the ready pose: keep waiting (cube still, or out of reach)
                self.get_logger().info('No reachable intercept point yet; waiting.',
                                       throttle_duration_sec=3.0)
                return
            self.get_logger().warn(f'{reason}No reachable intercept point; back to ready.')
            self.send_joint_goal(self.ready_joints)
            self.set_state('MOVE_READY')
            return
        self.intercept, t_arrival, self.motion_dir = plan
        self.get_logger().info(
            f'{reason}Intercept point {np.round(self.intercept, 3).tolist()}, '
            f'cube arrives in {t_arrival:.2f} s')
        self.send_pose([self.intercept[0], self.intercept[1], self.pregrasp_z])
        self.set_state('PREGRASP')

    # ======================= state machine =======================
    def step(self):
        s = self.state

        if s == 'WAIT_ROBOT':
            # Commands are not latched: wait until the arm feedback arrives AND can_module /
            # main_node are subscribed, otherwise the first commands are lost.
            connected = (self.joint_goal_pub.get_subscription_count() > 0
                         and self.gripper_pub.get_subscription_count() > 0
                         and self.target_pub.get_subscription_count() > 0)
            if self.q is None or not connected:
                if self.elapsed() > 5.0:
                    self.get_logger().warn(
                        'Waiting for feedback/joint_states and for can_module/main_node...',
                        throttle_duration_sec=5.0)
                return
            self.send_gripper(self.gripper_open)
            self.send_joint_goal(self.ready_joints)
            self.set_state('MOVE_READY')

        elif s == 'MOVE_READY':
            if self.arrived():
                self.set_state('WAIT_CUBE')
            elif self.move_timed_out():
                self.set_state('DONE')

        elif s == 'WAIT_CUBE':
            if self.attempts >= self.max_attempts:
                self.get_logger().error(
                    f'Giving up on cube {self.blocks_placed + 1} after {self.attempts} attempts.')
                self.set_state('DONE')
                return
            if self.cube_prediction(max_age=0.3) is None:
                return   # wait for a fresh estimate
            self.go_pregrasp(self.approach_time)

        elif s == 'PREGRASP':
            if self.move_timed_out():
                self.set_state('RETREAT')
                return
            if not self.arrived():
                return
            if self.motion_dir is None:   # static cube
                self.descend()
                return
            t_left = self.time_to_intercept()
            if t_left is None or t_left < self.descend_time + self.time_margin:
                # arrived too late for this point: choose a later one
                self.go_pregrasp(self.descend_time + self.time_margin,
                                 reason='Too late for the intercept point. ')
                return
            self.descend()

        elif s == 'DESCEND':
            if self.move_timed_out():
                self.set_state('RETREAT')
                return
            if self.motion_dir is not None:
                t_left = self.time_to_intercept()
                if t_left is not None and t_left < -0.05:
                    self.get_logger().warn('The cube passed before the gripper got down.')
                    self.retreat()
                    return
            if self.arrived():
                self.set_state('WAIT_ARRIVAL')

        elif s == 'WAIT_ARRIVAL':
            if self.motion_dir is None:
                self.close()
                return
            t_left = self.time_to_intercept()
            if t_left is None:
                self.get_logger().warn('Lost the cube estimate.')
                self.retreat()
            elif t_left <= self.close_lead_time:
                self.close()

        elif s == 'CLOSE':
            if self.elapsed() < self.close_wait:
                return
            width = self.gripper_width
            if width is not None and width < self.grasp_min_width:
                self.get_logger().warn(f'Missed the cube (gripper width {width:.3f} m).')
                self.retreat()
                return
            self.get_logger().info(
                f'Cube grasped (gripper width {width if width is not None else float("nan"):.3f} m). Lifting.')
            self.send_pose([self.intercept[0], self.intercept[1], self.lift_z])
            self.set_state('LIFT')

        elif s == 'LIFT':
            if self.arrived():
                self.start_transport()
            elif self.move_timed_out():
                self.set_state('DONE')

        # ---------------- pyramid placement ----------------
        elif s == 'TRANSPORT':
            # moving above the slot of the pyramid at hover height
            if not self.holding_cube():
                self.cube_dropped()
                return
            if self.move_timed_out():
                self.set_state('DONE')
                return
            if self.arrived():
                self.send_pose([self.place_xy[0], self.place_xy[1], self.place_z])
                self.set_state('PLACE_DESCEND')

        elif s == 'PLACE_DESCEND':
            if not self.holding_cube():
                self.cube_dropped()
                return
            if self.move_timed_out():
                self.set_state('DONE')
                return
            if self.arrived():
                self.get_logger().info('At the slot: releasing the cube.')
                self.send_gripper(self.gripper_open)
                self.set_state('RELEASE')

        elif s == 'RELEASE':
            if self.elapsed() < self.release_wait:
                return
            self.send_pose([self.place_xy[0], self.place_xy[1], self.hover_z])
            self.set_state('PLACE_RETREAT')

        elif s == 'PLACE_RETREAT':
            if self.move_timed_out():
                self.set_state('DONE')
                return
            if not self.arrived():
                return
            self.blocks_placed += 1
            self.attempts = 0   # attempts are counted per cube
            self.get_logger().info(f'Cube {self.blocks_placed}/{len(self.slots)} placed.')
            if self.blocks_placed >= len(self.slots):
                self.get_logger().info('Pyramid complete.')
                self.send_joint_goal(self.ready_joints)
                self.set_state('DONE')
            else:
                self.next_cube_pub.publish(Empty())
                self.send_joint_goal(self.ready_joints)
                self.set_state('MOVE_READY')

        elif s == 'RETREAT':
            if self.arrived() or self.elapsed() > self.move_timeout:
                self.send_joint_goal(self.ready_joints)
                self.set_state('MOVE_READY')

    # ======================= actions =======================
    def descend(self):
        p = self.intercept
        self.send_pose([p[0], p[1], p[2] + self.grasp_z_offset])
        self.set_state('DESCEND')

    def close(self):
        self.get_logger().info('Cube at the intercept point: closing the gripper.')
        self.send_gripper(self.gripper_closed)
        self.attempts += 1
        self.set_state('CLOSE')

    def retreat(self):
        """Open the gripper and go up; then back to the ready pose to try again."""
        self.send_gripper(self.gripper_open)
        if self.intercept is not None:
            self.send_pose([self.intercept[0], self.intercept[1], self.pregrasp_z])
        self.set_state('RETREAT')

    def start_transport(self):
        """Cube is lifted: compute the slot for this cube and move above it."""
        layer, x, y = self.slots[self.blocks_placed]
        if self.base_z is None:
            # cube-centre height on the conveyor = floor height of the pyramid
            self.base_z = float(self.intercept[2])
        # same TCP-to-cube-centre offset as in the grasp, plus a small clearance
        self.place_z = (self.base_z + layer * self.cube_size
                        + self.grasp_z_offset + self.drop_clearance)
        self.hover_z = max(self.lift_z, self.place_z + self.place_hover)
        self.place_xy = (x, y)
        self.get_logger().info(
            f'Cube {self.blocks_placed + 1}/{len(self.slots)} -> row {layer}, '
            f'slot ({x:.3f}, {y:.3f}), place z {self.place_z:.3f}')
        self.send_pose([x, y, self.hover_z])
        self.set_state('TRANSPORT')

    def cube_dropped(self):
        """The gripper closed completely while carrying: the cube slipped out."""
        self.get_logger().warn('Cube lost while carrying it; going back to ready.')
        self.send_gripper(self.gripper_open)
        self.send_joint_goal(self.ready_joints)
        self.set_state('MOVE_READY')


def main(args=None):
    rclpy.init(args=args)
    node = InterceptNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
