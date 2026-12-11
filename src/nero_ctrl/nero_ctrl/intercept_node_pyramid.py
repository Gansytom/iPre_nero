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
        # Wider than this after close_wait = the gripper did not close (real gripper once
        # stayed at 0.099 m although the command was sent): not a grasp.
        self.declare_parameter('grasp_max_width', 0.07)
        # While closing, re-send the close command every this many s (a single command
        # was lost / ignored by the real gripper driver once).
        self.declare_parameter('gripper_resend_period', 0.2)
        # Test with a VIRTUAL cube on the real arm (mode:=real sensor:=sim): the real
        # gripper closes on nothing, so its width cannot tell a grasp from a miss. True =
        # every close counts as a grasp (and the cube is never "dropped") so the whole
        # pyramid motion runs. Never on a real cube run.
        self.declare_parameter('skip_grasp_check', False)
        # Where the cube ended up in the gripper (along the belt): estimated at the moment
        # the fingers touch it (gripper width stops shrinking) from the cube prediction.
        # The place pose is shifted by that offset so the cube CENTRE lands on its slot.
        self.declare_parameter('compensate_grasp_offset', True)
        self.declare_parameter('max_grasp_offset', 0.025)   # m, clamp (half a cube)
        # Time from "start moving to the conveyor" until the gripper waits at grasp
        # height (IK + pregrasp + descend). Too short is recovered by re-planning.
        self.declare_parameter('approach_time', 5.0)
        self.declare_parameter('descend_time', 2.0)
        self.declare_parameter('time_margin', 0.5)
        self.declare_parameter('close_lead_time', 0.15)    # s the fingers need to close
        # TEMPORARY fix: close this many METRES earlier on top of close_lead_time (a
        # fixed distance, converted with the current speed estimate). 0 = off.
        self.declare_parameter('close_early_distance', 0.0)
        self.declare_parameter('close_wait', 1.5)          # s before checking the grasp
        self.declare_parameter('min_speed', 0.01)          # m/s, slower = static cube
        # Plan only once the speed estimate is stable: during the last speed_settle_time s
        # every estimate is moving and they differ by at most speed_tolerance. Right after
        # the cube starts, the tracker window still mixes static samples (speed too low).
        self.declare_parameter('speed_settle_time', 1.0)   # s
        self.declare_parameter('speed_tolerance', 0.006)   # m/s
        # arrival detection
        self.declare_parameter('joint_tolerance', 0.02)    # rad
        self.declare_parameter('settle_time', 0.3)         # s without new IK goals
        self.declare_parameter('move_timeout', 20.0)       # s
        self.declare_parameter('cube_timeout', 3.0)        # s to keep predicting without data
        # Max time waiting at grasp height for the cube; then retreat and re-plan
        # (cube stopped / taken off the belt / false echo kept the estimate alive).
        self.declare_parameter('max_wait_arrival', 12.0)
        self.declare_parameter('max_attempts', 3)          # grasp attempts PER cube

        # ---- pyramid ----
        # 'pyramid': stack the cubes (default). 'pick': grasp, lift and hold (the plain
        # cube_intercept routine, same node so both share every improvement).
        self.declare_parameter('task', 'pyramid')
        # SIMPLE mode: no intercept planning, the arm does not follow the cube. It goes
        # once to a FIXED grasp pose on the belt (simple_grasp_point = cube centre there),
        # waits with the gripper open and only closes it when the cube arrives (timing
        # from the cube estimate and close_lead_time, as in the normal mode).
        self.declare_parameter('simple_mode', False)
        self.declare_parameter('simple_grasp_point', [-0.335, 0.20, 0.089])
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
        self.grasp_max_width = float(p('grasp_max_width'))
        self.gripper_resend_period = float(p('gripper_resend_period'))
        self.skip_grasp_check = bool(p('skip_grasp_check'))
        self.last_gripper_send = 0.0
        self.compensate_offset = bool(p('compensate_grasp_offset'))
        self.max_grasp_offset = float(p('max_grasp_offset'))
        self.close_log = []                # (t, gripper width) while closing
        self.close_cmd_time = None
        self.grasp_offset_xy = np.zeros(2)
        self.approach_time = float(p('approach_time'))
        self.descend_time = float(p('descend_time'))
        self.time_margin = float(p('time_margin'))
        self.close_lead_time = float(p('close_lead_time'))
        self.close_early_distance = float(p('close_early_distance'))
        self.close_wait = float(p('close_wait'))
        self.min_speed = float(p('min_speed'))
        self.speed_settle_time = float(p('speed_settle_time'))
        self.speed_tolerance = float(p('speed_tolerance'))
        self.speed_history = []       # (receive time, speed) of the recent estimates
        self.joint_tol = float(p('joint_tolerance'))
        self.settle_time = float(p('settle_time'))
        self.move_timeout = float(p('move_timeout'))
        self.cube_timeout = float(p('cube_timeout'))
        self.max_wait_arrival = float(p('max_wait_arrival'))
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
        self.task = str(p('task'))
        if self.task not in ('pyramid', 'pick'):
            raise ValueError(f"task must be 'pyramid' or 'pick', not {self.task!r}")
        self.simple_mode = bool(p('simple_mode'))
        self.simple_point = np.array(p('simple_grasp_point'), dtype=float)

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
        what = (f'pyramid of {len(self.slots)} cubes (rows {self.pyramid_layers}) at '
                f'{self.pyramid_center}' if self.task == 'pyramid' else 'pick and lift')
        how = (f'SIMPLE mode: fixed grasp pose at {self.simple_point.tolist()}, closes when '
               'the cube arrives' if self.simple_mode else 'intercept planning')
        self.get_logger().info(f'Intercept node started: {what}; {how}.')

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
            if self.state == 'CLOSE':
                self.close_log.append((self.now(), self.gripper_width))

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
            t = self.now()
            self.cube = (data[:3], data[3:], t)
            self.speed_history.append((t, float(np.linalg.norm(data[3:]))))
            # keep a bit more than the settle window
            horizon = t - 2.0 * self.speed_settle_time - 1.0
            self.speed_history = [h for h in self.speed_history if h[0] >= horizon]

    def speed_stable(self):
        """(ok, info). ok: the cube is static, or every estimate of the last
        speed_settle_time s is moving and their spread is within speed_tolerance.
        speed_settle_time <= 0 disables the check (plan with the first estimate)."""
        if not self.speed_history:
            return False, 'no estimate'
        t_last, v_last = self.speed_history[-1]
        if v_last < self.min_speed or self.speed_settle_time <= 0.0:
            return True, ''
        recent = [v for (t, v) in self.speed_history if t >= t_last - self.speed_settle_time]
        spread = max(recent) - min(recent)
        info = (f'speed {v_last:.3f} m/s, last {self.speed_settle_time:.1f} s: '
                f'min {min(recent):.3f} max {max(recent):.3f} spread {spread:.3f} '
                f'(tolerance {self.speed_tolerance:.3f})')
        if t_last - self.speed_history[0][0] < self.speed_settle_time:
            return False, info + ', not enough history'
        return min(recent) >= self.min_speed and spread <= self.speed_tolerance, info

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
        self.last_gripper_send = self.now()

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
        return (self.skip_grasp_check or self.gripper_width is None
                or self.grasp_min_width <= self.gripper_width <= self.grasp_max_width)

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
                if self.simple_mode:
                    self.go_simple_pose()
                else:
                    self.set_state('WAIT_CUBE')
            elif self.move_timed_out():
                self.set_state('DONE')

        # ---------------- simple mode: fixed grasp pose ----------------
        elif s == 'SIMPLE_PREGRASP':
            if self.move_timed_out():
                self.set_state('DONE')
            elif self.arrived():
                self.descend()   # DESCEND -> SIMPLE_WAIT (see DESCEND)

        elif s == 'SIMPLE_WAIT':
            self.simple_wait()

        elif s == 'SIMPLE_REOPEN':
            # missed: gripper reopened, stay at the grasp pose and wait for the next cube
            if self.elapsed() >= 0.5:
                self.set_state('SIMPLE_WAIT')

        elif s == 'WAIT_CUBE':
            if self.attempts >= self.max_attempts:
                self.get_logger().error(
                    f'Giving up on cube {self.blocks_placed + 1} after {self.attempts} attempts.')
                self.set_state('DONE')
                return
            if self.cube_prediction(max_age=0.3) is None:
                return   # wait for a fresh estimate
            stable, info = self.speed_stable()
            if not stable:
                self.get_logger().info(f'Cube moving, waiting for a stable speed: {info}',
                                       throttle_duration_sec=0.5)
                return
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
                self.set_state('SIMPLE_WAIT' if self.simple_mode else 'WAIT_ARRIVAL')

        elif s == 'WAIT_ARRIVAL':
            if self.motion_dir is None:
                self.close()
                return
            if self.elapsed() > self.max_wait_arrival:
                self.get_logger().warn(
                    f'The cube did not arrive in {self.max_wait_arrival:.0f} s: retreating.')
                self.retreat()
                return
            t_left = self.time_to_intercept()
            if t_left is None:
                self.get_logger().warn('Lost the cube estimate.')
                self.retreat()
            elif t_left <= self.close_lead():
                self.close()

        elif s == 'CLOSE':
            if self.elapsed() < self.close_wait:
                if self.now() - self.last_gripper_send >= self.gripper_resend_period:
                    self.send_gripper(self.gripper_closed)
                return
            width = self.gripper_width
            if self.skip_grasp_check:
                width = None   # virtual cube: assume it is in the gripper
            if width is not None and width < self.grasp_min_width:
                self.get_logger().warn(f'Missed the cube (gripper width {width:.3f} m).')
                self.missed()
                return
            if width is not None and width > self.grasp_max_width:
                self.get_logger().error(
                    f'The gripper did not close (width {width:.3f} m after '
                    f'{self.close_wait:.1f} s): check the gripper / driver. Retrying.')
                self.missed()
                return
            self.get_logger().info(
                f'Cube grasped (gripper width {width if width is not None else float("nan"):.3f} m). Lifting.')
            self.measure_grasp_offset()
            self.send_pose([self.intercept[0], self.intercept[1], self.lift_z])
            self.set_state('LIFT')

        elif s == 'LIFT':
            if self.arrived():
                if self.task == 'pick':
                    self.get_logger().info('Cube picked and lifted. Done (task: pick).')
                    self.set_state('DONE')
                else:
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

    # ======================= simple mode =======================
    def go_simple_pose(self):
        """Fixed grasp pose: above the simple grasp point, then down with the gripper
        open. No planning: the cube has to come into the gripper."""
        self.intercept = self.simple_point.copy()
        self.motion_dir = None
        self.send_gripper(self.gripper_open)
        self.send_pose([self.intercept[0], self.intercept[1], self.pregrasp_z])
        self.set_state('SIMPLE_PREGRASP')

    def simple_wait(self):
        """Waiting at the grasp pose: close when the PREDICTED cube is close_lead()
        seconds from the gripper (moving cube) or already under it (static cube)."""
        if self.attempts >= self.max_attempts:
            self.get_logger().error(
                f'Giving up on cube {self.blocks_placed + 1} after {self.attempts} attempts.')
            self.set_state('DONE')
            return
        pred = self.cube_prediction()
        if pred is None:
            return
        pos, vel = pred
        speed = float(np.linalg.norm(vel))
        if speed < self.min_speed:
            if np.linalg.norm(pos[:2] - self.intercept[:2]) < 0.01:
                self.motion_dir = None
                self.close()
            return
        self.motion_dir = vel / speed
        t_left = self.time_to_intercept()
        if t_left is None:
            return
        if t_left < -0.1:
            self.get_logger().info('The predicted cube already passed the gripper; waiting '
                                   'for the next one.', throttle_duration_sec=3.0)
            return
        if t_left <= self.close_lead():
            self.close()

    def missed(self):
        """Normal mode: retreat and re-plan. Simple mode: reopen and keep waiting."""
        if self.simple_mode:
            self.send_gripper(self.gripper_open)
            self.cube = None   # do not close again on the cube that just went by
            self.set_state('SIMPLE_REOPEN')
        else:
            self.retreat()

    # ======================= actions =======================
    def descend(self):
        p = self.intercept
        self.send_pose([p[0], p[1], p[2] + self.grasp_z_offset])
        self.set_state('DESCEND')

    def close(self):
        self.get_logger().info('Cube at the intercept point: closing the gripper.')
        self.send_gripper(self.gripper_closed)
        self.attempts += 1
        self.close_log = []
        self.close_cmd_time = self.now()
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
        # The cube centre is grasp_offset_xy away from the TCP: move the TCP the other way
        # so the cube centre (not the gripper) lands on the slot. Same grasp yaw, so the
        # offset keeps its direction in the base frame.
        x_tcp, y_tcp = x - self.grasp_offset_xy[0], y - self.grasp_offset_xy[1]
        self.place_xy = (x_tcp, y_tcp)
        self.get_logger().info(
            f'Cube {self.blocks_placed + 1}/{len(self.slots)} -> row {layer}, '
            f'slot ({x:.3f}, {y:.3f}), place z {self.place_z:.3f}'
            + (f', TCP shifted ({-self.grasp_offset_xy[0] * 100:+.1f}, '
               f'{-self.grasp_offset_xy[1] * 100:+.1f}) cm for the grasp offset'
               if np.any(self.grasp_offset_xy) else ''))
        self.send_pose([x_tcp, y_tcp, self.hover_z])
        self.set_state('TRANSPORT')

    def close_lead(self):
        """Total time before the predicted arrival to start closing: close_lead_time
        plus the fixed close_early_distance converted with the current speed."""
        lead = self.close_lead_time
        pred = self.cube_prediction()
        if self.close_early_distance > 0.0 and pred is not None:
            speed = float(np.linalg.norm(pred[1]))
            if speed >= self.min_speed:
                lead += self.close_early_distance / speed
        return lead

    def measure_grasp_offset(self):
        """Cube offset along the belt relative to the gripper centre when the fingers
        touched it. Negative = the cube had not reached the centre yet (closed early)."""
        self.grasp_offset_xy = np.zeros(2)
        if len(self.close_log) < 3 or self.motion_dir is None or self.cube is None:
            return
        final = self.close_log[-1][1]
        t_contact = next(t for (t, w) in self.close_log if w <= final + 0.002)
        pos, vel, t_est = self.cube
        cube_at_contact = pos + vel * (t_contact - t_est)
        offset = float(np.dot(cube_at_contact - self.intercept, self.motion_dir))
        speed = max(float(np.linalg.norm(vel)), 1e-6)
        # what the timing would have needed, with close_early_distance kept as it is
        ideal_lead = (self.close_lead_time + offset / speed)
        self.get_logger().info(
            f'Grasp (as PREDICTED from the cube estimate at {speed:.3f} m/s): fingers touched '
            f'the cube {t_contact - self.close_cmd_time:.2f} s after the command; cube '
            f'{offset * 100:+.1f} cm from the gripper centre along the belt (- = closed '
            f'early). close_lead_time that would centre it: {ideal_lead:.2f} s')
        if self.compensate_offset:
            offset = float(np.clip(offset, -self.max_grasp_offset, self.max_grasp_offset))
            self.grasp_offset_xy = offset * np.asarray(self.motion_dir[:2], dtype=float)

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
