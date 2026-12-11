#!/usr/bin/env python3
import rclpy
import os
import sys
import threading
import mujoco
import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from std_msgs.msg import String, Bool, Float64MultiArray
from sensor_msgs.msg import JointState
"""This nodes handle the inverse kinematics calculation and send the reasult to
the controller node and then to the indermediary node"""

class InverseKinematicsNodeBodyJacobian(Node):
    def __init__(self):
        super().__init__('inverse_kinematics_node')
        self.get_logger().info('Inverse Kinematics Node has been started.')

        # ---------- QoS profiles ----------
        latch_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        model_path_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        ik_qos = QoSProfile(depth=10, durability=DurabilityPolicy.VOLATILE)

        # ---------- Attributes ----------
        # Timer for 100 Hz control loop
        self.control_period = 0.01  # 100 Hz
        self.q_cmd = None          # commanded joint position (7,)
        self.current_q = None      # measured joint positions (7,)
        self.latest_target = None  # latest Cartesian target (3,)
        self.q_star = None         # full-pose IK joint solution (7,)
        self.ik_seed = None        # persistent IK seed = last good solution (7,)
        self.gripper_cmd = 0.0     # gripper width from /obj_point
        self.max_cmd_lead = 0.5    # max difference (rad) between q_cmd and current_q

        # Model / robot state (populated by callbacks)
        self.model = None
        self.robot_data = None
        self.model_path = None
        self.init_q = None
        self.body_ids = None
        self.ee_site_ids = None
        self.jacp = None
        self.jacr = None
        self.filter_data = None
        self.filter_jacp = None
        self.filter_jacr = None
        self.ik_data = None        # scratch data for full-pose IK
        self.ik_jacp = None
        self.ik_jacr = None

        # CBF filter state
        self.ready_sent = False
        # Keep-out spheres, one dict per obstacle:
        # {'center': (3,), 'vel': (3,), 'radius': float, 'gamma': float, 't': float}
        self.cbf_obstacles = []

        self.mujoco_lock = threading.Lock()

        # Parameters for ideal cube state (sim only)
        self.declare_parameter('cube_use_ideal_state', True)
        self.cube_use_ideal_state = bool(self.get_parameter('cube_use_ideal_state').value)

        # CBF parameters
        self.declare_parameter('cbf_enabled', True)
        self.declare_parameter('cbf_expand_margin', 0.0)      # extra clearance, m
        self.declare_parameter('cbf_timeout', 0.5)            # s, obstacle freshness
        self.declare_parameter('cbf_max_gamma', 0.20)         # cap on effective gamma
        self.declare_parameter('cbf_z_bias', 0.03)           # m, z-bias for head-on symmetry
        # Floor for the TCP (pinch_site, the fingertips): extra CBF half-space
        # z_tcp >= cbf_floor_z, so the arm dodges up/sideways instead of diving next to
        # the belt (real runs went down to z = 0.057, below the belt top 0.064).
        # Negative = off.
        self.declare_parameter('cbf_floor_z', -1.0)
        self.declare_parameter('cbf_floor_gamma', 0.3)
        # Lateral walls for the TCP: |x_tcp - cbf_x_center| <= cbf_x_halfwidth (two CBF
        # half-spaces). Keeps the dodge over the belt (up / along it) instead of swinging
        # sideways (real runs: up to 12 cm off the belt axis). halfwidth <= 0 = off.
        self.declare_parameter('cbf_x_center', -0.335)
        self.declare_parameter('cbf_x_halfwidth', -1.0)
        self.declare_parameter('max_step_joint', 0.05)        # rad, nominal joint step
        self.declare_parameter('max_step_cbf', 0.12)         # rad, CBF joint step limit
        self.declare_parameter('joint_speed', 0.8)           # rad/s, for arrival-time estimate
        self.declare_parameter('cbf_lookahead', 0.10)        # s, actuator/follow lag to compensate
        # Known-good IK seed (used only to pick the right branch; not commanded).
        self.declare_parameter('ready_joints',
                               [0.018, 0.577, -0.878, 1.443, 0.64, 0.661, 1.264])
        self.cbf_enabled = bool(self.get_parameter('cbf_enabled').value)
        self.cbf_expand_margin = float(self.get_parameter('cbf_expand_margin').value)
        self.cbf_timeout = float(self.get_parameter('cbf_timeout').value)
        self.cbf_max_gamma = float(self.get_parameter('cbf_max_gamma').value)
        self.cbf_z_bias = float(self.get_parameter('cbf_z_bias').value)
        self.cbf_floor_z = float(self.get_parameter('cbf_floor_z').value)
        self.cbf_floor_gamma = float(self.get_parameter('cbf_floor_gamma').value)
        self.cbf_x_center = float(self.get_parameter('cbf_x_center').value)
        self.cbf_x_halfwidth = float(self.get_parameter('cbf_x_halfwidth').value)
        self.cbf_lookahead = float(self.get_parameter('cbf_lookahead').value)
        self.max_step_joint = float(self.get_parameter('max_step_joint').value)
        self.max_step_cbf = float(self.get_parameter('max_step_cbf').value)
        self.joint_speed = float(self.get_parameter('joint_speed').value)
        self.ready_joints = np.asarray(self.get_parameter('ready_joints').value, dtype=float)

        # publishers
        self.publisher_state = self.create_publisher(Bool, 'inverse_kinematics_ready', latch_qos)
        self.publisher_result = self.create_publisher(JointState, 'ik/ik_result', latch_qos)

        # subscriptions
        self.subscription = self.create_subscription(
            Bool,
            'start_running_nodes',
            self.start_running_nodes_callback,
            latch_qos,
        )
        # NOTE: duplicate start_running_nodes subscription removed (was at line 121)
        self.state_subscription = self.create_subscription(
            JointState,
            'ik/joint_states',
            self.state_callback,
            ik_qos,
        )
        self.init_vel_subscription = self.create_subscription(
            Float64MultiArray,
            'init_vel_robot',
            self.init_vel_callback,
            10)
        self.obj_point_subscription = self.create_subscription(
            Float64MultiArray,
            '/obj_point',
            self.obj_point_callback,
            latch_qos)
        self.cbf_subscription = self.create_subscription(
            Float64MultiArray,
            '/cbf_obstacle',
            self.cbf_obstacle_callback,
            10)
        self.get_model_path_subscription = self.create_subscription(
            String,
            '/model_path',
            self.get_model_callback,
            model_path_qos,
        )

        # ---------- Timer: 100 Hz reactive loop ----------
        self.create_timer(self.control_period, self.control_step)

        self.get_logger().info(
            f'CBF max_gamma={self.cbf_max_gamma}, z_bias={self.cbf_z_bias:.3f} m, '
            f'step_joint={self.max_step_joint:.3f} rad, step_cbf={self.max_step_cbf:.3f} rad')

    # ------------------------------------------------------------------ Control loop (100 Hz timer)
    def control_step(self):
        """Reactive 100 Hz step toward the full-pose IK joint goal (self.q_star),
        with a CBF safety projection on the TCP linear velocity. No blocking solve;
        the expensive full-pose IK runs in obj_point_callback."""
        with self.mujoco_lock:
            if self.robot_data is not None:
                self.current_q = np.array(self.robot_data.qpos[:7], dtype=float)

        # Wait until model, state, site and a target solution are ready
        if self.model is None or self.robot_data is None or self.current_q is None:
            return
        if self.ee_site_ids is None or 'pinch_site' not in self.ee_site_ids:
            return
        if self.q_star is None:
            return

        arm_dof = min(7, self.model.nv)
        q_cur = self.current_q[:arm_dof]
        q_goal = self.q_star[:arm_dof]

        # --- TCP linearised state at the measured configuration ---
        p_tcp, J_lin = self._tcp_state(self.current_q, self.ee_site_ids['pinch_site'], arm_dof)

        # --- Nominal joint step toward the IK solution ---
        delta_q_nom = 0.5 * (q_goal - q_cur)
        n_nom = float(np.linalg.norm(delta_q_nom))
        if n_nom > self.max_step_joint:
            delta_q_nom = delta_q_nom / n_nom * self.max_step_joint
            n_nom = self.max_step_joint

        # --- CBF safety projection (on the linear/position part) ---
        # Each keep-out sphere gives one half-space constraint on the joint step:
        #   g_i . dq >= n_i.v_i*dt - gamma_i*h_i
        # The nominal step is projected onto the intersection of all of them.  With
        # one obstacle this is the original one-shot projection; with several
        # (several cubes) it is solved by a few sequential projections.
        delta_q_safe = delta_q_nom.copy()
        used_cbf = False
        terms = []          # per-obstacle linearised CBF data
        nearest = None      # nearest obstacle, for the diagnostic log
        if self.cbf_enabled and self.cbf_obstacles:
            now = self.get_clock().now().nanoseconds * 1e-9
            T_arrival = self.cbf_lookahead + (n_nom / self.joint_speed
                                              if self.joint_speed > 0 else 0.0)
            z_bias = self.cbf_z_bias
            for ob in self.cbf_obstacles:
                age = now - ob['t']
                if age > self.cbf_timeout:
                    continue
                p_obs_now = ob['center'] + ob['vel'] * age
                # z-bias for head-on symmetry
                p_obs_eff = p_obs_now.copy()
                p_obs_eff[2] -= z_bias
                r_eff = max(float(ob['radius']), 0.0) + z_bias

                diff = p_tcp - p_obs_eff
                dist_meas = float(np.linalg.norm(diff))
                n_meas = (diff / dist_meas if dist_meas > 1e-6
                          else np.array([0.0, 0.0, 1.0]))
                h_meas = dist_meas - r_eff

                # Delay compensation: obstacle position when this step has executed
                p_obs_future = p_obs_now + ob['vel'] * (age + T_arrival)
                h_future = float(np.linalg.norm(p_tcp - p_obs_future)) - r_eff
                h = min(h_meas, h_future)

                g = n_meas @ J_lin
                gg = float(np.sum(g * g))
                n_dot_v = float(n_meas @ ob['vel'])
                rhs = n_dot_v * self.control_period - float(ob['gamma']) * h
                term = {'g': g, 'gg': gg, 'rhs': rhs, 'h': h, 'h_meas': h_meas,
                        'h_future': h_future, 'dist': dist_meas, 'p_obs': p_obs_now,
                        'v_obs': ob['vel'], 'r_eff': r_eff}
                terms.append(term)
                if nearest is None or dist_meas < nearest['dist']:
                    nearest = term

        if self.cbf_enabled and self.cbf_floor_z >= 0.0:
            # floor: h = z_tcp - floor >= 0  ->  J_z . dq >= -gamma * h
            g = J_lin[2].copy()
            h_floor = float(p_tcp[2]) - self.cbf_floor_z
            terms.append({'g': g, 'gg': float(np.sum(g * g)),
                          'rhs': -self.cbf_floor_gamma * h_floor})

        if self.cbf_enabled and self.cbf_x_halfwidth > 0.0:
            gx = J_lin[0].copy()
            gg = float(np.sum(gx * gx))
            x = float(p_tcp[0])
            h_hi = (self.cbf_x_center + self.cbf_x_halfwidth) - x    # x <= centre + w
            h_lo = x - (self.cbf_x_center - self.cbf_x_halfwidth)    # x >= centre - w
            terms.append({'g': -gx, 'gg': gg, 'rhs': -self.cbf_floor_gamma * h_hi})
            terms.append({'g': gx, 'gg': gg, 'rhs': -self.cbf_floor_gamma * h_lo})

        if terms:
            # Sequential projection onto all constraints (min-norm, along g).
            for _ in range(12):
                worst = 0.0
                for tm in terms:
                    if tm['gg'] <= 1e-12:
                        continue
                    lhs = float(tm['g'] @ delta_q_safe)
                    viol = tm['rhs'] - lhs
                    if viol > 1e-9:
                        delta_q_safe = delta_q_safe + (viol / tm['gg']) * tm['g']
                        worst = max(worst, viol)
                        used_cbf = True
                if worst <= 1e-9:
                    break

            if nearest is not None and nearest['dist'] < nearest['r_eff'] + 0.15:
                tm = nearest
                self.get_logger().info(
                    f'diag: n_obs={len(terms)} p_tcp={np.round(p_tcp, 3)} '
                    f'p_obs={np.round(tm["p_obs"], 3)} v_obs={np.round(tm["v_obs"], 3)} '
                    f'h={tm["h"]:+.3f} meas={tm["h_meas"]:+.3f} fut={tm["h_future"]:+.3f} '
                    f'T={T_arrival:.2f}s cbf={used_cbf} '
                    f'|dq_nom|={float(np.linalg.norm(delta_q_nom)):.4f} '
                    f'|dq_safe|={float(np.linalg.norm(delta_q_safe)):.4f}',
                    throttle_duration_sec=1.0)

        # Cap the safe step and clamp to joint ranges
        n_safe = float(np.linalg.norm(delta_q_safe))
        if n_safe > self.max_step_cbf:
            delta_q_safe = delta_q_safe / n_safe * self.max_step_cbf

        q_next = q_cur + delta_q_safe
        jr = self.model.jnt_range[:arm_dof]
        q_next = np.clip(q_next, jr[:, 0], jr[:, 1])

        # Reactive command: measured joints + safe step (rate-limited by the step cap)
        self.q_cmd = self.current_q.copy()
        self.q_cmd[:arm_dof] = q_next

        self._publish_ik_result()

    def _tcp_state(self, q, site_id, arm_dof):
        """Return (p_tcp (3,), J_lin (3, arm_dof)) for joint config q using a scratch
        MjData so the measured robot_data is not disturbed."""
        if self.filter_data is None:
            self.filter_data = mujoco.MjData(self.model)
            self.filter_jacp = np.zeros((3, self.model.nv))
            self.filter_jacr = np.zeros((3, self.model.nv))
        d = self.filter_data
        d.qpos[:] = self.robot_data.qpos[:]
        d.qpos[:arm_dof] = q[:arm_dof]
        mujoco.mj_forward(self.model, d)
        p_tcp = np.array(d.site_xpos[site_id], dtype=float).copy()
        self.filter_jacp[:] = 0.0
        self.filter_jacr[:] = 0.0
        mujoco.mj_jacSite(self.model, d, self.filter_jacp, self.filter_jacr, site_id)
        J_lin = np.array(self.filter_jacp[:, :arm_dof], dtype=float).copy()
        return p_tcp, J_lin

    def _diag_log_tick(self):
        pass

    def solve_full_ik(self, target, q_seed, max_iter=200, tol=1e-4, alpha=0.3):
        """Full-pose (position + orientation) damped Newton-Raphson IK, solved on a
        scratch MjData so the measured robot_data state is untouched. target is
        [x, y, z, roll, pitch, yaw, gripper]. Returns (q_star, ok)."""
        if self.model is None or self.robot_data is None:
            return None, False
        if self.ee_site_ids is None or 'pinch_site' not in self.ee_site_ids:
            return None, False
        if q_seed is None or target is None or len(target) < 6:
            return None, False
        arm_dof = min(7, self.model.nv)
        ee_id = self.ee_site_ids['pinch_site']
        target_pos = np.asarray(target[:3], dtype=float)
        target_R = self.rpy_to_rotation_matrix(target[3:6])
        jr = self.model.jnt_range[:arm_dof]

        if self.ik_data is None:
            self.ik_data = mujoco.MjData(self.model)
            self.ik_jacp = np.zeros((3, self.model.nv))
            self.ik_jacr = np.zeros((3, self.model.nv))
        d = self.ik_data
        d.qpos[:] = self.robot_data.qpos[:]          # keep non-arm dofs (cube etc.)
        q = np.array(q_seed[:arm_dof], dtype=float)

        for _ in range(max_iter):
            d.qpos[:arm_dof] = q
            mujoco.mj_forward(self.model, d)
            cur_pos = np.array(d.site_xpos[ee_id], dtype=float)
            cur_R = np.array(d.site_xmat[ee_id], dtype=float).reshape(3, 3)
            e_v = target_pos - cur_pos
            R_err = target_R @ cur_R.T
            angle = np.arccos(np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0))
            if angle > 1e-6:
                axis = np.array([R_err[2, 1] - R_err[1, 2],
                                 R_err[0, 2] - R_err[2, 0],
                                 R_err[1, 0] - R_err[0, 1]])
                na = np.linalg.norm(axis)
                axis = axis / na if na > 1e-6 else np.array([0.0, 0.0, 1.0])
                e_w = axis * angle
            else:
                e_w = np.zeros(3)
            err = np.concatenate((e_v, e_w))
            if float(np.linalg.norm(err)) < tol:
                break
            # cap the twist to avoid large jumps
            nerr = float(np.linalg.norm(err))
            if nerr > 0.05:
                err = err / nerr * 0.05
            self.ik_jacp[:] = 0.0
            self.ik_jacr[:] = 0.0
            mujoco.mj_jacSite(self.model, d, self.ik_jacp, self.ik_jacr, ee_id)
            J = np.vstack((self.ik_jacp, self.ik_jacr))[:, :arm_dof]
            Ad_inv = np.linalg.inv(self.calculate_adj_matrix(cur_R, cur_pos))
            J_b = Ad_inv @ J
            body_err = Ad_inv @ err
            dq = np.linalg.pinv(J_b) @ body_err
            ndq = float(np.linalg.norm(dq))
            if ndq > 0.2:
                dq = dq / ndq * 0.2
            q = np.clip(q + alpha * dq, jr[:, 0], jr[:, 1])
            if not np.all(np.isfinite(q)):
                return None, False
        # Evaluate the achieved pose to reject bad local minima / limit-pinned solves.
        d.qpos[:arm_dof] = q
        mujoco.mj_forward(self.model, d)
        cur_pos = np.array(d.site_xpos[ee_id], dtype=float)
        cur_R = np.array(d.site_xmat[ee_id], dtype=float).reshape(3, 3)
        perr = float(np.linalg.norm(target_pos - cur_pos))
        R_err = target_R @ cur_R.T
        oerr = float(np.arccos(np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)))
        ok = bool(perr < 5e-3 and oerr < 0.17)
        d.qpos[:] = self.robot_data.qpos[:]          # restore scratch after solve
        return q, ok

    def _publish_ik_result(self):
        """Publish current q_cmd as JointState on ik/ik_result."""
        result_msg = JointState()
        result_msg.name = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "gripper"]
        result_msg.position = list(self.q_cmd.tolist() + [float(self.gripper_cmd)])
        result_msg.effort = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        self.publisher_result.publish(result_msg)

    # ------------------------------------------------------------------ Helpers (callback-driven)

    def obj_point_callback(self, msg):
        """Receive nominal Cartesian target [x,y,z,roll,pitch,yaw,gripper] from
        avoid_node / main_node and solve the full-pose IK for a joint goal q_star."""
        data = np.asarray(msg.data, dtype=float)
        if data.shape[0] < 3:
            return
        self.latest_target = data[:3].copy()
        if data.shape[0] >= 7:
            self.gripper_cmd = float(np.clip(data[6], 0.0, 0.05))

        # Full-pose IK only when a full 6-D target (position + orientation) is available
        if data.shape[0] >= 6:
            target = np.zeros(7, dtype=float)
            target[:min(7, data.shape[0])] = data[:7]
            # Seed from a known-good config and then chain the previous solution so the
            # solver stays on the same (reachable) branch instead of flipping joint1 to
            # its limit when seeded from the zero/straight-up pose.
            if self.ik_seed is None:
                self.ik_seed = self.ready_joints.copy()
            q_star, ok = self.solve_full_ik(target, self.ik_seed)
            if q_star is not None and ok:
                self.ik_seed = q_star.copy()
                self.q_star = q_star

    def cbf_obstacle_callback(self, msg):
        """Keep-out spheres from an upper layer.

        Multi-sphere format: one group of 8 floats per obstacle
            [x, y, z, vx, vy, vz, radius, gain]   (N groups, len = 8*N)
        Legacy single-sphere fallbacks:
            8 floats  -> one obstacle with velocity (same as a single group)
            5 floats  -> [x, y, z, radius, gain] (no velocity)
        """
        data = np.asarray(msg.data, dtype=float)
        if data.size == 0 or not np.all(np.isfinite(data)):
            return
        t = self.get_clock().now().nanoseconds * 1e-9

        # --- groups of 8: N obstacles with velocity (covers a single 8-d too) ---
        if data.size >= 8 and data.size % 8 == 0:
            obstacles = []
            for i in range(0, data.size, 8):
                d = data[i:i + 8]
                gain = max(float(d[7]), 0.0)
                obstacles.append({
                    'center': d[:3].copy(),
                    'vel': d[3:6].copy(),
                    'radius': max(float(d[6]), 0.0),
                    'gamma': min(float(np.clip(gain, 1e-3, 1.0)), self.cbf_max_gamma),
                    't': t,
                })
            self.cbf_obstacles = obstacles
            self.get_logger().debug(f'CBF obstacles: {len(obstacles)} sphere(s)')
            return

        # --- legacy single 5-element: [x, y, z, radius, gain] ---
        if data.size == 5:
            gain = max(float(data[4]), 0.0)
            self.cbf_obstacles = [{
                'center': data[:3].copy(),
                'vel': np.zeros(3),
                'radius': max(float(data[3]), 0.0),
                'gamma': min(float(np.clip(gain, 1e-3, 1.0)), self.cbf_max_gamma),
                't': t,
            }]
            self.get_logger().debug(
                f'CBF obstacle 5-d: center={data[:3]}, r={data[3]}')

    # ---------- Callbacks for robot state and clock ----------

    def state_callback(self, msg):
        """Receive measured joint states from feedback/joint_states or can_module."""
        if not msg.position or len(msg.position) < 7:
            return
        with self.mujoco_lock:
            # store first 7 positions as arm joints
            self.current_q = np.array(msg.position[:7], dtype=float)
            # Initialize init_q and q_cmd on first state
            if self.init_q is None:
                self.init_q = self.current_q.copy()
            if self.q_cmd is None:
                self.q_cmd = self.current_q.copy()
            # Forward into robot_data so FK/Jacobian reflect reality
            if self.model is not None and self.robot_data is not None:
                qpos = np.zeros(self.model.nq)
                qpos[:7] = self.current_q
                # set remaining qpos from init (cube, gripper, etc.)
                if self.init_q is not None and len(self.init_q) > 7:
                    qpos[7:] = self.init_q[7:]  # keep rest as initialized
                self.robot_data.qpos[:] = qpos
                mujoco.mj_forward(self.model, self.robot_data)
            # If the model arrived before the first state, finish assignment now
            if self.model is not None and self.ee_site_ids is None:
                self._try_assign_model_data()
        # Initialize q_cmd on first state
        if self.q_cmd is None:
            self.q_cmd = self.current_q.copy()

    def init_vel_callback(self, msg):
        if msg.data:
            self.get_logger().info('Robot initial velocity received.')

    def start_running_nodes_callback(self, msg):
        if msg.data and not self.ready_sent:
            self.get_logger().info('Starting Inverse Kinematics Node.')
            self.publisher_state.publish(Bool(data=True))
            self.ready_sent = True

    def get_model_callback(self, msg):
        if msg.data:
            self.model_path = msg.data
            import mujoco
            self.model = mujoco.MjModel.from_xml_path(self.model_path)
            self.robot_data = mujoco.MjData(self.model)
            # separate scratch data + Jacobian buffers for the CBF command filter
            self.filter_data = mujoco.MjData(self.model)
            self.filter_jacp = np.zeros((3, self.model.nv))
            self.filter_jacr = np.zeros((3, self.model.nv))
            self.get_logger().info(f'Model path received: {self.model_path}')
            self._try_assign_model_data()

    def _try_assign_model_data(self):
        if self.model is None or self.robot_data is None or self.init_q is None:
            return False
        self.assign_model_data(self.init_q, None)
        return True

    def assign_model_data(self, init_q, init_vel):
        if self.model is not None and self.robot_data is not None:
            qpos = np.zeros(self.model.nq)
            qpos[:min(len(init_q), self.model.nq)] = init_q[:self.model.nq]
            qvel = np.zeros(self.model.nv)
            if init_vel is not None:
                qvel[:min(len(init_vel), self.model.nv)] = init_vel[:self.model.nv]

            self.robot_data.qpos[:] = qpos
            self.robot_data.qvel[:] = qvel
            self.body_ids = {
                self.model.body(i).name: self.model.body(i).id
                for i in range(self.model.nbody) if self.model.body(i).name
                            }
            self.ee_site_ids = {
                self.model.site(i).name: self.model.site(i).id
                for i in range(self.model.nsite) if self.model.site(i).name
                           }
            # assign jacobian matrixes
            self.jacp = np.zeros((3, self.model.nv))
            self.jacr = np.zeros((3, self.model.nv))
            self.get_logger().info('Model data assigned successfully.')
            return True
        else:
            self.get_logger().error('Model or robot data is not initialized. Cannot assign data.')
            return False

    # Math functions (kept from original)
    def rpy_to_rotation_matrix(self, rpy):
        roll, pitch, yaw = rpy
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        Rx = np.array([[1, 0, 0],
                       [0, cr, -sr],
                       [0, sr, cr]])
        Ry = np.array([[cp, 0, sp],
                       [0, 1, 0],
                       [-sp, 0, cp]])
        Rz = np.array([[cy, -sy, 0],
                       [sy, cy, 0],
                       [0, 0, 1]])
        R = Rz @ Ry @ Rx
        return R

    def vector_to_skew_symmetric(self, p):
        p = np.asarray(p, dtype=float).flatten()
        return np.array([[0, -p[2], p[1]],
                         [p[2], 0, -p[0]],
                         [-p[1], p[0], 0]])
    def calculate_adj_matrix(self, R, p):
        R = np.asarray(R, dtype=float)
        p_skew = self.vector_to_skew_symmetric(p)
        adj = np.zeros((6, 6))
        adj[0:3, 0:3] = R
        # adj[0:3, 3:6] is already zero
        adj[3:6, 0:3] = p_skew @ R
        adj[3:6, 3:6] = R
        return adj


def main(args=None):
    rclpy.init(args=args)
    inverse_kinematics_node = InverseKinematicsNodeBodyJacobian()
    try:
        rclpy.spin(inverse_kinematics_node)
    except KeyboardInterrupt:
        pass
    inverse_kinematics_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()