#!/usr/bin/env python3
"""Pick a cube at a fixed position and throw it into a target (simulation first).

Sequence
  PLAN        IK of the pick and the whole throw (throw_planner), at start-up
  WAIT_ROBOT  feedback + can_module connected
  PREGRASP -> DESCEND -> CLOSE -> LIFT     top-down grasp, fingers across the throw
  WINDUP      joint goal = first sample of the throw (slow, via move_j)
  THROW       joint trajectory streamed at stream_rate on control/joint_states
              (direct actuator positions, no speed limit); the gripper opens when the
              landing point PREDICTED from the measured hand state reaches the target
  OBSERVE     (sim) waits for the cube to stop and reports the error to the target
  REST        back to the pregrasp pose, DONE

Inputs   feedback/joint_states (joint1..7 + velocities, 'gripper' width)
         sim/cube_state (simulation only, to measure the landing point)
Outputs  joint_goal, gripper_command (-> can_module -> control/move_j / joint_states)
         control/joint_states (THROW only: arm + gripper in one message)

All positions in base_link, metres.
"""
import math
import os
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray

from nero_ctrl.throw_planner import (ARM_JOINTS, ArmModel, best_ik, down_orientation,
                                     feedforward_ctrl, find_release, landing_point)


def find_throw_scene():
    """src/models_for_simulation/agilex_nero/scene_throw.xml, searched upwards from this
    file (like main_node.find_scene_xml); NERO_THROW_SCENE_XML overrides."""
    env = os.environ.get('NERO_THROW_SCENE_XML')
    if env and Path(env).is_file():
        return env
    rel = Path('src/models_for_simulation/agilex_nero/scene_throw.xml')
    for parent in Path(__file__).resolve().parents:
        if (parent / rel).is_file():
            return str(parent / rel)
    raise FileNotFoundError('scene_throw.xml not found. Set NERO_THROW_SCENE_XML.')


class ThrowNode(Node):
    def __init__(self):
        super().__init__('throw_node')
        dp = self.declare_parameter
        # pick
        dp('cube_position', [-0.335, 0.20, 0.089])
        dp('pregrasp_z', 0.16)
        dp('grasp_z_offset', -0.004)
        dp('gripper_open', 0.10)
        dp('gripper_closed', 0.035)
        dp('grasp_min_width', 0.040)
        dp('grasp_max_width', 0.07)
        dp('close_wait', 1.5)
        # throw
        dp('target_position', [-0.90, 0.20, 0.03])   # cube centre when it lands
        dp('release_position', [-0.45, 0.30, 0.25])
        dp('release_angle_deg', 30.0)
        dp('joint_accel', 40.0)        # rad/s^2, peak of the fastest joint (speed-up)
        dp('brake_decel', 12.0)        # m/s^2, gentle braking (0 = use brake_accel)
        dp('brake_accel', 100.0)       # rad/s^2, hard braking (only if brake_decel = 0)
        dp('coast', 0.02)              # s at release speed after the planned release
        dp('speed_scale', 1.03)        # plan a bit faster; the closed-loop release cuts it
        dp('release_lead', 0.02)       # s the fingers need to let the cube go
        dp('aim_bias', 0.04)           # m beyond the target the HAND prediction aims at
        dp('release_window', 0.15)     # s before the planned release the trigger is armed
        dp('feedforward', True)        # sim: inverse-dynamics feed-forward for MuJoCo servos
        dp('stream_rate', 200.0)
        dp('ik_seeds', 60)
        # motion bookkeeping
        dp('joint_tolerance', 0.02)
        dp('settle_time', 0.3)
        dp('move_timeout', 20.0)
        dp('observe_time', 3.0)
        dp('model_xml', '')

        p = lambda n: self.get_parameter(n).value
        self.cube_pos = np.array(p('cube_position'), float)
        self.pregrasp_z = float(p('pregrasp_z'))
        self.grasp_z_offset = float(p('grasp_z_offset'))
        self.gripper_open = float(p('gripper_open'))
        self.gripper_closed = float(p('gripper_closed'))
        self.grasp_min_width = float(p('grasp_min_width'))
        self.grasp_max_width = float(p('grasp_max_width'))
        self.close_wait = float(p('close_wait'))
        self.target = np.array(p('target_position'), float)
        self.release_lead = float(p('release_lead'))
        self.aim_bias = float(p('aim_bias'))
        self.release_window = float(p('release_window'))
        self.joint_tol = float(p('joint_tolerance'))
        self.settle_time = float(p('settle_time'))
        self.move_timeout = float(p('move_timeout'))
        self.observe_time = float(p('observe_time'))
        self.stream_dt = 1.0 / float(p('stream_rate'))

        # ---------------- plan everything up front
        xml = p('model_xml') or find_throw_scene()
        self.arm = ArmModel(xml)
        self.get_logger().info(f'Planning with the model {xml} ...')
        rng = np.random.default_rng(4)
        seeds = [np.zeros(7)] + [rng.uniform(self.arm.q_lo, self.arm.q_hi)
                                 for _ in range(int(p('ik_seeds')))]
        theta = math.radians(float(p('release_angle_deg')))
        self.plan, _ = find_release(
            self.arm, p('release_position'), self.target, theta, seeds,
            joint_accel=float(p('joint_accel')), coast=float(p('coast')),
            speed_scale=float(p('speed_scale')), brake_accel=float(p('brake_accel')),
            brake_decel=float(p('brake_decel')) if float(p('brake_decel')) > 0 else None)
        if self.plan is None:
            raise RuntimeError('No feasible throw from release_position: move it, change '
                               'release_angle_deg or the target.')
        h = self.plan.direction
        # pick: tool down, fingers across the throw (the same as at the release)
        R_down = down_orientation(self.arm, [h[1], -h[0], 0.0])
        pre = self.cube_pos + np.array([0.0, 0.0, self.pregrasp_z - self.cube_pos[2]])
        grasp = self.cube_pos + np.array([0.0, 0.0, self.grasp_z_offset])
        self.q_pre = best_ik(self.arm, pre, R_down, seeds)
        if self.q_pre is None:
            raise RuntimeError(f'No IK for the pregrasp pose {pre.tolist()}')
        self.q_grasp, ok = self.arm.ik(grasp, R_down, self.q_pre)
        if not ok:
            raise RuntimeError(f'No IK for the grasp pose {grasp.tolist()}')
        self.q_lift = self.q_pre
        self.q_windup = self.plan.Q[0]
        self.ctrl_seq = self.plan.Q
        if p('feedforward'):
            kp, kv = self._servo_gains()
            self.ctrl_seq = feedforward_ctrl(self.arm, self.plan, kp, kv)
        self.aim = self.target + self.aim_bias * h
        self.get_logger().info(
            f'Throw: release at {np.round(self.plan.p_release, 3).tolist()} with '
            f'{np.linalg.norm(self.plan.v_release):.2f} m/s, '
            f'{float(p("release_angle_deg")):.0f} deg -> target '
            f'{np.round(self.target, 3).tolist()}; peak joint speed '
            f'{np.abs(self.plan.Qd).max():.1f} rad/s, throw lasts {self.plan.duration:.2f} s '
            f'(braking {self.plan.duration - self.plan.t_release:.2f} s)')

        # ---------------- ROS
        self.q = None
        self.qd = None
        self.gripper_width = None
        self.cube_state = None
        self.goal_q = None
        self.goal_time = 0.0
        self.state = None
        self.state_start = 0.0
        self.released = None

        self.joint_goal_pub = self.create_publisher(JointState, 'joint_goal', 10)
        self.gripper_pub = self.create_publisher(Float64, 'gripper_command', 10)
        self.direct_pub = self.create_publisher(JointState, 'control/joint_states', 10)
        self.create_subscription(JointState, 'feedback/joint_states', self.feedback_cb, 10)
        self.create_subscription(Float64MultiArray, 'sim/cube_state', self.cube_cb, 10)
        self.create_timer(0.02, self.step)
        self.throw_timer = None
        self.set_state('WAIT_ROBOT')

    def _servo_gains(self):
        m = self.arm.model
        aid = [m.actuator(n).id for n in ARM_JOINTS]
        return m.actuator_gainprm[aid, 0].copy(), -m.actuator_biasprm[aid, 2].copy()

    # ------------------------------------------------------------- callbacks
    def feedback_cb(self, msg):
        pos = dict(zip(msg.name, msg.position))
        vel = dict(zip(msg.name, msg.velocity)) if len(msg.velocity) == len(msg.name) else {}
        if all(n in pos for n in ARM_JOINTS):
            self.q = np.array([pos[n] for n in ARM_JOINTS])
            if vel:
                self.qd = np.array([vel[n] for n in ARM_JOINTS])
        if 'gripper' in pos:
            self.gripper_width = float(pos['gripper'])

    def cube_cb(self, msg):
        if len(msg.data) == 6:
            self.cube_state = np.asarray(msg.data, float)

    # ------------------------------------------------------------- helpers
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def elapsed(self):
        return self.now() - self.state_start

    def set_state(self, s):
        self.state = s
        self.state_start = self.now()
        self.get_logger().info(f'State -> {s}')

    def send_joint_goal(self, q):
        msg = JointState()
        msg.name = list(ARM_JOINTS)
        msg.position = [float(v) for v in q]
        self.joint_goal_pub.publish(msg)
        self.goal_q = np.asarray(q, float)
        self.goal_time = self.now()

    def send_gripper(self, width):
        self.gripper_pub.publish(Float64(data=float(width)))

    def arrived(self):
        if self.q is None or self.goal_q is None:
            return False
        if self.now() - self.goal_time < self.settle_time:
            return False
        return float(np.max(np.abs(self.q - self.goal_q))) < self.joint_tol

    def moved(self, next_state, q_next=None):
        """When the arm reached its goal go to next_state (sending q_next first)."""
        if self.arrived():
            if q_next is not None:
                self.send_joint_goal(q_next)
            self.set_state(next_state)
        elif self.elapsed() > self.move_timeout:
            self.get_logger().error(f'{self.state}: goal not reached in {self.move_timeout:.0f} s')
            self.set_state('DONE')

    # ------------------------------------------------------------- state machine
    def step(self):
        s = self.state
        if s == 'WAIT_ROBOT':
            ready = (self.q is not None
                     and self.joint_goal_pub.get_subscription_count() > 0
                     and self.gripper_pub.get_subscription_count() > 0)
            if ready:
                self.send_gripper(self.gripper_open)
                self.send_joint_goal(self.q_pre)
                self.set_state('PREGRASP')
        elif s == 'PREGRASP':
            self.moved('DESCEND', self.q_grasp)
        elif s == 'DESCEND':
            if self.arrived():
                self.send_gripper(self.gripper_closed)
                self.set_state('CLOSE')
            else:
                self.moved('DESCEND')
        elif s == 'CLOSE':
            if self.elapsed() < self.close_wait:
                return
            w = self.gripper_width
            if w is not None and not (self.grasp_min_width <= w <= self.grasp_max_width):
                self.get_logger().error(f'Grasp failed (gripper width {w:.3f} m).')
                self.send_gripper(self.gripper_open)
                self.send_joint_goal(self.q_pre)
                self.set_state('REST')
                return
            self.get_logger().info(f'Cube grasped (width {w:.3f} m). Lifting.')
            self.send_joint_goal(self.q_lift)
            self.set_state('LIFT')
        elif s == 'LIFT':
            self.moved('WINDUP', self.q_windup)
        elif s == 'WINDUP':
            if self.arrived() and self.qd is not None:
                self.start_throw()
            else:
                self.moved('WINDUP')
        elif s == 'THROW':
            pass   # driven by throw_timer
        elif s == 'OBSERVE':
            self.observe()
        elif s == 'REST':
            self.moved('DONE')

    # ------------------------------------------------------------- throw
    def start_throw(self):
        self.released = None
        self.throw_t0 = self.now()
        self.set_state('THROW')
        self.throw_timer = self.create_timer(self.stream_dt, self.throw_tick)

    def throw_tick(self):
        t = self.now() - self.throw_t0
        plan = self.plan
        k = min(int(t / (plan.t[1] - plan.t[0])), len(plan.t) - 1)
        msg = JointState()
        msg.name = list(ARM_JOINTS)
        msg.position = [float(v) for v in self.ctrl_seq[k]]
        if self.released is None and self.should_release(t):
            msg.name.append('gripper')
            msg.position.append(self.gripper_open)
        self.direct_pub.publish(msg)
        if t >= plan.duration + 0.2:
            self.throw_timer.cancel()
            self.destroy_timer(self.throw_timer)
            self.throw_timer = None
            # hand control back to move_j at the end pose of the throw
            self.send_joint_goal(plan.Q[-1])
            self.set_state('OBSERVE')

    def should_release(self, t):
        """Open when the landing point predicted from the MEASURED hand state (looking
        release_lead s ahead) reaches the aim point along the throw direction."""
        plan = self.plan
        fallback = t >= plan.t_release + 0.02   # never keep the cube past the release
        armed = t >= plan.t_release - self.release_window
        if not armed or self.q is None or self.qd is None:
            return False
        p, _ = self.arm.fk(self.q)
        v = self.arm.site_velocity(self.q, self.qd)
        lp = landing_point(p + v * self.release_lead, v, self.target[2])
        reached = lp is not None and np.dot(lp[0][:2] - self.aim[:2], plan.direction[:2]) >= 0.0
        if reached or fallback:
            self.released = (t, p, v, None if lp is None else lp[0])
            self.get_logger().info(
                f'RELEASE at t = {t:.3f} s (planned {plan.t_release:.3f}): hand at '
                f'{np.round(p, 3).tolist()}, {np.linalg.norm(v):.2f} m/s; predicted landing '
                f'{np.round(lp[0], 3).tolist() if lp is not None else "?"}'
                + ('' if reached else ' (fallback: prediction never reached the target)'))
            return True
        return False

    def observe(self):
        """Simulation: report where the cube came to rest."""
        cs = self.cube_state
        settled = cs is not None and np.linalg.norm(cs[3:]) < 0.02 and self.elapsed() > 0.5
        if settled or self.elapsed() > self.observe_time:
            if cs is not None:
                err = cs[:2] - self.target[:2]
                self.get_logger().info(
                    f'Cube at rest at {np.round(cs[:3], 3).tolist()}: '
                    f'{np.linalg.norm(err) * 100:.1f} cm from the target '
                    f'(along the throw {np.dot(err, self.plan.direction[:2]) * 100:+.1f} cm, '
                    f'sideways {np.cross(self.plan.direction[:2], err) * 100:+.1f} cm)')
            else:
                self.get_logger().info('No sim/cube_state: landing not measured (real arm?).')
            self.send_joint_goal(self.q_pre)
            self.set_state('REST')


def main(args=None):
    rclpy.init(args=args)
    node = ThrowNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
