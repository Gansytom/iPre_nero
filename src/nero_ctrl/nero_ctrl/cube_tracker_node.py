#!/usr/bin/env python3
import math
import os
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState, Range
from std_msgs.msg import Float64MultiArray

ARM_JOINTS = [f'joint{i}' for i in range(1, 8)]


def find_scene_xml():
    """Same search as main_node.find_scene_xml (NERO_SCENE_XML overrides)."""
    env = os.environ.get('NERO_SCENE_XML')
    if env and Path(env).is_file():
        return env
    rel = Path('src/models_for_simulation/agilex_nero/scene.xml')
    for parent in Path(__file__).resolve().parents:
        if (parent / rel).is_file():
            return str(parent / rel)
    raise FileNotFoundError('scene.xml not found. Set NERO_SCENE_XML to its full path.')


class ArmMask:
    """Which sensor ranges belong to the ARM, not to the cube.

    When the arm works on the conveyor (cube avoidance sweeps along it) the gripper
    crosses the sensor beam and the sensor measures the arm. With the joint feedback
    and forward kinematics of the MuJoCo model, every geom of `bodies` that lies inside
    the beam corridor (radius r0 + s tan(half_angle) around the sensor axis) occupies
    the ranges [s - rbound, s + rbound]; a reading inside one of them (+- margin) is
    the arm and is dropped. The cube behind the arm is occluded anyway: the tracker
    keeps predicting it (lost_timeout / the consumer's cube_timeout).
    """

    def __init__(self, xml, bodies, sensor_p, sensor_d, half_angle, r0, margin):
        import mujoco
        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.data = mujoco.MjData(self.model)
        self.qadr = [self.model.joint(n).qposadr[0] for n in ARM_JOINTS]
        ids = {self.model.body(b).id for b in bodies}
        # collision geoms only (visual meshes have contype = conaffinity = 0)
        self.geoms = [g for g in range(self.model.ngeom)
                      if self.model.geom_bodyid[g] in ids
                      and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])]
        self.p, self.d = sensor_p, sensor_d
        self.tan = math.tan(half_angle)
        self.r0, self.margin = r0, margin

    def intervals(self, q):
        self.data.qpos[self.qadr] = q
        self.mj.mj_kinematics(self.model, self.data)
        out = []
        for g in self.geoms:
            c = self.data.geom_xpos[g] - self.p
            s = float(c @ self.d)
            if s <= 0.0:
                continue
            lateral = float(np.linalg.norm(c - s * self.d))
            rb = float(self.model.geom_rbound[g])
            if lateral - rb <= self.r0 + s * self.tan:
                out.append((s - rb - self.margin, s + rb + self.margin))
        return out

"""Estimates the cube position and velocity from the ultrasonic sensor.

The sensor sits at one end of the conveyor looking along it, so each reading is
the distance to the face of the cube that faces the sensor:

    cube_center = sensor_position + sensor_direction * (range + cube_half_size)

The velocity is the slope of a least-squares line fitted to the positions along
the conveyor in a sliding time window (robust to the sensor noise, unlike the
difference of two consecutive readings).

Works the same with the real Arduino (ultrasonic_sensor_node) and with the
simulated sensor of the MuJoCo bridge (mujoco_viewer.py --sensor-pose ...): both
publish sensor_msgs/Range on 'distance'.

Publishes /cube_state = [x, y, z, vx, vy, vz] in the robot base frame, only while
a cube is detected and the estimate is reliable.
"""


class CubeTrackerNode(Node):
    def __init__(self):
        super().__init__('cube_tracker_node')

        self.declare_parameter('distance_topic', 'distance')
        # Sensor pose in the robot base frame (base_link)
        self.declare_parameter('sensor_position', [-0.38, -0.40, 0.084])
        self.declare_parameter('sensor_direction', [0.0, 1.0, 0.0])
        self.declare_parameter('cube_half_size', 0.02)
        # Readings beyond this distance mean "nothing on the conveyor" (conveyor end)
        self.declare_parameter('max_valid_range', 0.75)
        self.declare_parameter('min_valid_range', 0.03)
        self.declare_parameter('window', 0.6)        # s, velocity fitting window
        self.declare_parameter('min_samples', 6)
        # Max jump between consecutive readings (m); larger means a glitch or a new cube
        self.declare_parameter('max_jump', 0.08)
        # Robustness to the real ultrasonic sensor (spurious echoes, missed readings):
        # - an out-of-range or jumping reading is DROPPED, the window is kept;
        # - the cube is lost only after lost_timeout s without any valid reading;
        # - outlier_reset_count consecutive readings that agree with each other but not
        #   with the window mean the cube really is somewhere else (new cube): restart.
        self.declare_parameter('lost_timeout', 0.6)
        # > 0: known belt speed (m/s). The sensor is used only for the position and the
        # published speed is this one (no estimation noise). 0 = estimate it.
        self.declare_parameter('fixed_speed', 0.0)
        # Range bands to ignore, flat list [lo1, hi1, lo2, hi2, ...] (m): fixed echoes of
        # the setup. A reading there is dropped like an invalid one (the window is kept).
        self.declare_parameter('ignore_bands', [0.0, 0.0])
        # Robust fit: readings farther than this (m) from the fitted line are dropped and
        # the line refitted (stray echoes at the end of the measurement zone). 0 = off.
        self.declare_parameter('fit_outlier_tol', 0.02)
        # Publish only when the samples span at least this long (s): a few readings right
        # after a gap (e.g. the cube crossing an ignored echo band) gave ~0 speed and
        # replaced the good estimate the consumer keeps predicting with.
        self.declare_parameter('min_span', 0.0)
        # Plausibility: estimates faster than this (m/s) are not published. Short glimpses
        # between arm occlusions gave 0.15-0.22 m/s for a 0.065 m/s belt. 0 = off.
        self.declare_parameter('max_speed', 0.0)
        # Arm mask (see ArmMask): drop readings that are the arm crossing the beam.
        self.declare_parameter('arm_mask', False)
        self.declare_parameter('arm_mask_bodies',
                               ['link5', 'link6', 'link7', 'gripper_link1', 'gripper_link2'])
        self.declare_parameter('arm_mask_margin', 0.03)        # m added around each part
        self.declare_parameter('beam_half_angle_deg', 10.0)    # with the tubes on
        self.declare_parameter('beam_radius', 0.04)            # m at the sensor face
        self.declare_parameter('model_xml', '')
        self.declare_parameter('outlier_reset_count', 3)

        p = lambda name: self.get_parameter(name).value
        self.sensor_position = np.asarray(p('sensor_position'), dtype=float)
        direction = np.asarray(p('sensor_direction'), dtype=float)
        self.sensor_direction = direction / np.linalg.norm(direction)
        self.cube_half_size = float(p('cube_half_size'))
        self.max_valid = float(p('max_valid_range'))
        self.min_valid = float(p('min_valid_range'))
        self.window = float(p('window'))
        self.min_samples = int(p('min_samples'))
        self.max_jump = float(p('max_jump'))
        self.lost_timeout = float(p('lost_timeout'))
        self.fixed_speed = float(p('fixed_speed'))
        flat = [float(v) for v in p('ignore_bands')]
        self.ignore_bands = [(flat[i], flat[i + 1]) for i in range(0, len(flat) - 1, 2)
                             if flat[i + 1] > flat[i]]
        self.fit_tol = float(p('fit_outlier_tol'))
        self.min_span = float(p('min_span'))
        self.max_speed = float(p('max_speed'))
        self.outlier_reset_count = int(p('outlier_reset_count'))
        self.pending = []        # consecutive rejected (jumping) readings
        self.last_valid_t = None

        self.samples = deque()   # (t, s) with s = distance of the cube center to the sensor
        self.detected = False

        self.publisher = self.create_publisher(Float64MultiArray, '/cube_state', 10)
        self.mask = None
        self.q = None
        self.masked = 0
        if p('arm_mask'):
            xml = p('model_xml') or find_scene_xml()
            self.mask = ArmMask(xml, list(p('arm_mask_bodies')), self.sensor_position,
                                self.sensor_direction,
                                math.radians(float(p('beam_half_angle_deg'))),
                                float(p('beam_radius')), float(p('arm_mask_margin')))
            self.create_subscription(JointState, 'feedback/joint_states', self.joints_cb, 10)
            self.get_logger().info(
                f'Arm mask ON ({len(self.mask.geoms)} geoms of {list(p("arm_mask_bodies"))}): '
                'readings at the arm\'s distance along the beam are ignored.')
        self.create_subscription(Range, p('distance_topic'), self.range_callback, 10)
        self.get_logger().info(
            f'Cube tracker: sensor at {self.sensor_position.tolist()} looking '
            f'{self.sensor_direction.tolist()}, listening on "{p("distance_topic")}"')

    def joints_cb(self, msg):
        pos = dict(zip(msg.name, msg.position))
        if all(n in pos for n in ARM_JOINTS):
            self.q = np.array([pos[n] for n in ARM_JOINTS])

    def is_arm(self, r):
        if self.mask is None:
            return False
        if self.q is None:
            return True   # no joint feedback yet: cannot tell the arm from a cube
        return any(lo <= r <= hi for lo, hi in self.mask.intervals(self.q))

    def lose_cube(self):
        if self.detected:
            self.get_logger().info('Cube no longer detected.')
        self.samples.clear()
        self.pending.clear()
        self.detected = False

    def range_callback(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if t == 0.0:
            t = self.get_clock().now().nanoseconds * 1e-9
        r = float(msg.range)

        # Long enough without valid readings: the cube left the sensor's range.
        if self.last_valid_t is not None and t - self.last_valid_t > self.lost_timeout:
            self.lose_cube()
            self.last_valid_t = None

        if any(lo <= r <= hi for lo, hi in self.ignore_bands):
            return   # fixed echo of the setup, not the cube
        if self.min_valid <= r <= self.max_valid and self.is_arm(r):
            self.masked += 1
            self.get_logger().info(f'Reading {r:.3f} m is the arm, ignored '
                                   f'({self.masked} so far).', throttle_duration_sec=2.0)
            return
        if not (self.min_valid <= r <= self.max_valid):
            return   # single invalid reading: drop it, keep the window

        s = r + self.cube_half_size
        if self.samples and abs(s - self.samples[-1][1]) > self.max_jump:
            # Glitch, or the cube is really somewhere else: only restart after several
            # consecutive readings that agree with each other.
            if self.pending and abs(s - self.pending[-1][1]) > self.max_jump:
                self.pending.clear()
            self.pending.append((t, s))
            if len(self.pending) < self.outlier_reset_count:
                return
            self.samples = deque(self.pending)
            self.pending = []
        else:
            self.pending.clear()
            self.samples.append((t, s))
        self.last_valid_t = t

        while self.samples and t - self.samples[0][0] > self.window:
            self.samples.popleft()
        if len(self.samples) < self.min_samples:
            return
        if self.samples[-1][0] - self.samples[0][0] < self.min_span:
            return

        ts = np.array([x[0] for x in self.samples])
        ss = np.array([x[1] for x in self.samples])
        ts = ts - ts[-1]
        # least squares s(t) = s_now + speed * t  (t = 0 at the newest sample)
        A = np.vstack((np.ones_like(ts), ts)).T
        (s_now, speed), *_ = np.linalg.lstsq(A, ss, rcond=None)
        if self.fit_tol > 0.0:
            for _ in range(2):
                keep = np.abs(ss - (s_now + speed * ts)) <= self.fit_tol
                if keep.all() or keep.sum() < self.min_samples:
                    break
                (s_now, speed), *_ = np.linalg.lstsq(A[keep], ss[keep], rcond=None)
        if self.max_speed > 0.0 and abs(speed) > self.max_speed:
            self.get_logger().info(f'Implausible speed {speed:.3f} m/s (> {self.max_speed}): '
                                   'not published.', throttle_duration_sec=2.0)
            return
        if self.fixed_speed > 0.0:
            speed = self.fixed_speed
            s_now = float(np.mean(ss - speed * ts))   # same line, known slope

        if not self.detected:
            self.detected = True
            self.get_logger().info(f'Cube detected at {s_now:.3f} m, speed {speed:.3f} m/s')

        pos = self.sensor_position + self.sensor_direction * s_now
        vel = self.sensor_direction * speed
        out = Float64MultiArray()
        out.data = np.concatenate((pos, vel)).tolist()
        self.publisher.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = CubeTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
