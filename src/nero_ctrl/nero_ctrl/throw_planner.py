"""Throw planning for the Nero arm (pure numpy + MuJoCo, no ROS).

Used by throw_node and by offline tests. All positions are in base_link (= MuJoCo world
frame in the Nero scenes: the base sits at the origin, z = 0 is the table).

Throw model
-----------
The cube is held at the 'pinch_site' (gripper centre), gripper pointing down. During the
throw the hand moves in a STRAIGHT LINE with CONSTANT ORIENTATION along

    u = (cos(theta) * h, sin(theta))        h = horizontal unit vector to the target

through the release point p_r. Speed profile along the line: smooth acceleration
(sin^2) from rest to v_r, reached exactly at p_r, then a smooth braking (cos^2) to rest.
v_r comes from ballistics so that a point released at p_r lands on the target.

The fingers open perpendicular to the throw (along the horizontal normal of h), so they
never get in the way of the cube when they open.
"""

import math

import mujoco
import numpy as np

G = 9.81
ARM_JOINTS = [f'joint{i}' for i in range(1, 8)]


# ------------------------------------------------------------------ ballistics
def release_speed(p_release, target, theta):
    """Speed (m/s) to land on `target` (x, y, z) from `p_release` with elevation theta."""
    p_release, target = np.asarray(p_release, float), np.asarray(target, float)
    d = float(np.linalg.norm(target[:2] - p_release[:2]))
    dz = float(target[2] - p_release[2])
    den = 2.0 * math.cos(theta) ** 2 * (d * math.tan(theta) - dz)
    if den <= 0.0:
        raise ValueError('target not reachable with this elevation angle')
    return math.sqrt(G * d * d / den)


def landing_point(p, v, z_land):
    """Where a point at p with velocity v (gravity only) crosses z = z_land going down."""
    p, v = np.asarray(p, float), np.asarray(v, float)
    a, b, c = -0.5 * G, v[2], p[2] - z_land
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    t = (-b - math.sqrt(disc)) / (2.0 * a)   # the later root (a < 0)
    if t < 0.0:
        return None
    return np.array([p[0] + v[0] * t, p[1] + v[1] * t, z_land]), t


# ------------------------------------------------------------------ kinematics
class ArmModel:
    """FK / Jacobian / IK of the Nero arm on a private MjData (thread-safe for the caller)."""

    def __init__(self, scene_xml, site='pinch_site'):
        self.model = mujoco.MjModel.from_xml_path(scene_xml)
        self.data = mujoco.MjData(self.model)
        self.site = self.model.site(site).id
        self.qadr = np.array([self.model.joint(n).qposadr[0] for n in ARM_JOINTS])
        self.dadr = np.array([self.model.joint(n).dofadr[0] for n in ARM_JOINTS])
        jid = [self.model.joint(n).id for n in ARM_JOINTS]
        self.q_lo = self.model.jnt_range[jid, 0].copy()
        self.q_hi = self.model.jnt_range[jid, 1].copy()
        self.jacp = np.zeros((3, self.model.nv))
        self.jacr = np.zeros((3, self.model.nv))

    def fk(self, q):
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        return (self.data.site_xpos[self.site].copy(),
                self.data.site_xmat[self.site].reshape(3, 3).copy())

    def jacobian(self, q):
        self.fk(q)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.site)
        return np.vstack((self.jacp[:, self.dadr], self.jacr[:, self.dadr]))

    def site_velocity(self, q, qd):
        return self.jacobian(q)[:3] @ np.asarray(qd, float)

    def ik(self, p, R, q_seed, iters=300, tol_p=1e-4, tol_r=1e-3, damping=1e-3,
           centering=0.1, rot_weight=1.0):
        """Damped least squares, joint limits clipped. Returns (q, ok).

        rot_weight < 1 makes the orientation a soft task: the position is solved exactly
        and the orientation only as well as the remaining freedom allows (ok then only
        checks the position).

        The arm has 7 joints for a 6-D pose: the spare degree of freedom (null space of
        J) pulls the joints towards the middle of their ranges (gain `centering`), so
        the solution stays away from the limits (joint7 is only +-90 deg)."""
        q = np.clip(np.asarray(q_seed, float).copy(), self.q_lo, self.q_hi)
        q_mid = 0.5 * (self.q_lo + self.q_hi)
        span = self.q_hi - self.q_lo
        for _ in range(iters):
            pc, Rc = self.fk(q)
            ep = p - pc
            er = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1])
                        + np.cross(Rc[:, 2], R[:, 2]))
            if np.linalg.norm(ep) < tol_p and (rot_weight < 1.0
                                               or np.linalg.norm(er) < tol_r):
                return q, True
            J = self.jacobian(q)
            J[3:] *= rot_weight
            e = np.concatenate((ep, rot_weight * er))
            Jp = J.T @ np.linalg.inv(J @ J.T + damping * np.eye(6))
            dq = Jp @ e
            if centering > 0.0:
                # exact null-space projector (the damped one leaks into the task and
                # stops the IK from converging)
                N = np.eye(7) - np.linalg.pinv(J, rcond=1e-4) @ J
                dq += N @ (centering * (q_mid - q) / span)
            n = np.linalg.norm(dq)
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, self.q_lo, self.q_hi)
        return q, False

    def limit_margin(self, q):
        return float(np.min(np.minimum(q - self.q_lo, self.q_hi - q)))

    def finger_axis_local(self):
        """Direction the fingers open, in the pinch_site frame (from the slide joints)."""
        m = self.model
        j = m.joint('gripper_joint1')
        b = j.bodyid[0]
        self.fk(np.zeros(7))
        axis_w = self.data.xmat[b].reshape(3, 3) @ m.jnt_axis[j.id]
        Rs = self.data.site_xmat[self.site].reshape(3, 3)
        a = Rs.T @ axis_w
        return a / np.linalg.norm(a)


def down_orientation(arm, finger_dir_world):
    """Tool pointing down (-z), fingers opening along `finger_dir_world` (horizontal)."""
    return tool_orientation(arm, [0.0, 0.0, -1.0], finger_dir_world)


def tool_orientation(arm, tool_dir_world, finger_dir_world):
    """Rotation of pinch_site with the tool axis (palm -> fingertips) along
    `tool_dir_world` and the fingers opening along `finger_dir_world` (made orthogonal).
    The tool axis is the site's local x (pinch_site sits on link7's +x)."""
    tool_local = np.array([1.0, 0.0, 0.0])
    fing_local = arm.finger_axis_local()
    fing_local = fing_local - tool_local * np.dot(fing_local, tool_local)
    fing_local /= np.linalg.norm(fing_local)
    third_local = np.cross(tool_local, fing_local)
    tool_w = np.asarray(tool_dir_world, float)
    tool_w = tool_w / np.linalg.norm(tool_w)
    fing_w = np.asarray(finger_dir_world, float)
    fing_w = fing_w - tool_w * np.dot(fing_w, tool_w)
    fing_w /= np.linalg.norm(fing_w)
    third_w = np.cross(tool_w, fing_w)
    L = np.column_stack((tool_local, fing_local, third_local))
    W = np.column_stack((tool_w, fing_w, third_w))
    return W @ L.T


def best_ik(arm, p, R, seeds, direction=None, min_margin=0.15):
    """IK from several seeds.

    direction=None: the converged solution farthest from the joint limits.
    direction=u: among the solutions with at least min_margin rad from every limit, the
    one that needs the SLOWEST joints to move the hand along u (smallest
    |pinv(J_p) u|): for the release configuration of a throw.
    """
    best, best_cost = None, None
    for s in seeds:
        q, ok = arm.ik(p, R, s)
        if not ok:
            continue
        if direction is None:
            cost = -arm.limit_margin(q)
        else:
            if arm.limit_margin(q) < min_margin:
                continue
            J = arm.jacobian(q)
            cost = float(np.linalg.norm(np.linalg.pinv(J[:3]) @ np.asarray(direction, float)))
        if best_cost is None or cost < best_cost:
            best, best_cost = q, cost
    return best


# ------------------------------------------------------------------ throw plan
class ThrowPlan:
    """Joint trajectory of the throw, sampled every dt."""

    def __init__(self, t, Q, Qd, P, V, t_release, p_release, v_release, direction):
        self.t, self.Q, self.Qd, self.P, self.V = t, Q, Qd, P, V
        self.t_release = t_release
        self.p_release = p_release
        self.v_release = v_release
        self.direction = direction

    def sample(self, t):
        """Joint positions at time t (linear interpolation, clamped)."""
        t = min(max(t, self.t[0]), self.t[-1])
        i = int(np.clip(np.searchsorted(self.t, t) - 1, 0, len(self.t) - 2))
        a = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        return (1.0 - a) * self.Q[i] + a * self.Q[i + 1]

    @property
    def duration(self):
        return float(self.t[-1])


def plan_throw(arm, p_release, target, theta, R, q_seed, accel=12.0, brake=8.0,
               coast=0.05, speed_scale=1.0, dt=0.005, rot_weight=0.2):
    """Straight-line throw through p_release towards target (see module docstring).

    accel / brake: peak accelerations (m/s^2) of the sin^2 / cos^2 speed ramps.
    coast: s at constant speed after p_release, before braking, so the fingers have
    time to open while the hand still moves at the release speed.
    speed_scale > 1 throws slightly faster than needed (the closed-loop release then
    opens the gripper as soon as the predicted landing reaches the target).
    rot_weight: weight of the orientation along the line (1 = constant orientation,
    needs much faster joints; small = the hand may rotate a little, the position path
    and the release speed are exact). The orientation is exact at the release point
    (q_seed must be the full IK there).
    """
    p_release, target = np.asarray(p_release, float), np.asarray(target, float)
    h = target[:2] - p_release[:2]
    h = np.array([h[0], h[1], 0.0]) / np.linalg.norm(h)
    u = math.cos(theta) * h + math.sin(theta) * np.array([0.0, 0.0, 1.0])
    v_r = release_speed(p_release, target, theta) * speed_scale

    # sin^2 ramp: v(t) = v_r sin^2(pi t / 2Ta); peak accel = pi v_r / (2 Ta)
    Ta = math.pi * v_r / (2.0 * accel)
    Tb = math.pi * v_r / (2.0 * brake)
    La, Lb = v_r * Ta / 2.0, v_r * Tb / 2.0
    Lc = v_r * coast
    t = np.arange(0.0, Ta + coast + Tb + dt, dt)
    s = np.empty_like(t)
    sd = np.empty_like(t)
    for k, tk in enumerate(t):
        if tk <= Ta:
            s[k] = v_r * (tk / 2.0 - Ta / (2.0 * math.pi) * math.sin(math.pi * tk / Ta))
            sd[k] = v_r * math.sin(math.pi * tk / (2.0 * Ta)) ** 2
        elif tk <= Ta + coast:
            s[k] = La + v_r * (tk - Ta)
            sd[k] = v_r
        else:
            tb = min(tk - Ta - coast, Tb)
            s[k] = La + Lc + v_r * (tb / 2.0 + Tb / (2.0 * math.pi)
                                    * math.sin(math.pi * tb / Tb))
            sd[k] = v_r * math.cos(math.pi * tb / (2.0 * Tb)) ** 2
    p_start = p_release - La * u
    P = p_start[None, :] + s[:, None] * u[None, :]
    V = sd[:, None] * u[None, :]

    # Follow the line outwards from the release point (exact orientation there), so
    # the soft orientation drifts away from R only far from the release.
    Q = np.empty((len(t), 7))
    k_rel = int(np.argmin(np.abs(t - Ta)))
    for rng_k in (range(k_rel, -1, -1), range(k_rel, len(t))):
        q = np.asarray(q_seed, float)
        for k in rng_k:
            # no centering: the nearest solution to the previous sample = smooth,
            # minimum-norm joint motion
            q, ok = arm.ik(P[k], R, q, iters=200, rot_weight=rot_weight, centering=0.0)
            if not ok:
                raise ValueError(f'IK failed on the throw line at {np.round(P[k], 3).tolist()}')
            Q[k] = q
    Qd = np.gradient(Q, dt, axis=0)
    return ThrowPlan(t, Q, Qd, P, V, Ta, p_release, v_r * u, h)


def _quintic(q0, v0, q1, v1, T, t):
    """Quintic with zero acceleration at both ends: positions and velocities at t."""
    q0, v0, q1, v1 = (np.asarray(a, float) for a in (q0, v0, q1, v1))
    a0, a1 = q0, v0
    c3 = (20 * (q1 - q0) - (8 * v1 + 12 * v0) * T) / (2 * T ** 3)
    c4 = (30 * (q0 - q1) + (14 * v1 + 16 * v0) * T) / (2 * T ** 4)
    c5 = (12 * (q1 - q0) - 6 * (v1 + v0) * T) / (2 * T ** 5)
    t = np.asarray(t, float)[:, None]
    q = a0 + a1 * t + c3 * t ** 3 + c4 * t ** 4 + c5 * t ** 5
    qd = a1 + 3 * c3 * t ** 2 + 4 * c4 * t ** 3 + 5 * c5 * t ** 4
    return q, qd


def plan_throw_joint(arm, q_release, target, theta, joint_accel=25.0, coast=0.04,
                     speed_scale=1.0, dt=0.005, zero_spin=True, brake_accel=None,
                     brake_decel=None):
    """Throw planned in JOINT space (lowest joint speeds; preferred).

    At q_release the hand (pinch_site) must move with the ballistic release velocity
    v_r * u. The joint velocity giving it with minimum norm is qd_r = pinv(J_p) v_r u.
    Accelerate from rest to (q_release, qd_r) and brake back to rest with quintics
    (zero acceleration at the ends); in between `coast` s at constant joint velocity.
    joint_accel: peak joint acceleration (rad/s^2) of the fastest joint.
    brake_accel: the same for the braking (default 2 x joint_accel). Brake HARD: once
    the fingers open the cube starts falling while the hand keeps going, and a slow,
    curved braking path lets a finger catch up with the cube and hit it again.
    brake_decel (m/s^2): GENTLE braking instead. The hand starts braking right at the
    release with this deceleration, which then fades linearly to zero (joint speed
    (1 - t/Tb)^2 * qd_r, Tb = 2 v_r / brake_decel). Why it must start at once: after the
    release gravity slows the cube by g sin(theta) along the throw; a brake that starts
    at zero deceleration lets the hand outrun the cube for ~50 ms and a finger hits it.
    Any brake_decel above ~g sin(theta) keeps the hand behind the cube.
    The hand path is curved away from the release, but position and velocity AT the
    release are exact, which is all the ballistics needs.
    zero_spin: the hand does not rotate at the release (qd_r from the full 6-D
    Jacobian with zero angular velocity). The cube is never exactly at the gripper
    centre: a rotating hand would add omega x offset to its velocity.
    """
    p_r, _ = arm.fk(q_release)
    target = np.asarray(target, float)
    h = target[:2] - p_r[:2]
    h = np.array([h[0], h[1], 0.0]) / np.linalg.norm(h)
    u = math.cos(theta) * h + math.sin(theta) * np.array([0.0, 0.0, 1.0])
    v_r = release_speed(p_r, target, theta) * speed_scale
    J = arm.jacobian(q_release)
    if zero_spin:
        qd_r = np.linalg.pinv(J) @ np.concatenate((v_r * u, np.zeros(3)))
    else:
        qd_r = np.linalg.pinv(J[:3]) @ (v_r * u)
    w = float(np.max(np.abs(qd_r)))
    # quintic from rest to speed w with zero end accelerations: peak accel = 1.875 w / T
    Ta = max(0.05, 1.875 * w / joint_accel)
    if brake_decel is not None:
        Tb = 2.0 * v_r / brake_decel
    else:
        Tb = max(0.05, 1.875 * w / (brake_accel or 2.0 * joint_accel))
    q_s = q_release - qd_r * Ta / 2.0          # symmetric ramp (average speed w/2)
    q_c = q_release + qd_r * coast
    q_e = q_c + qd_r * Tb / 2.0
    ta = np.arange(0.0, Ta, dt)
    tc = np.arange(0.0, coast, dt)
    tb = np.arange(0.0, Tb + dt / 2, dt)
    Qa, Qda = _quintic(q_s, np.zeros(7), q_release, qd_r, Ta, ta)
    Qc = q_release + np.outer(tc, qd_r)
    Qdc = np.tile(qd_r, (len(tc), 1))
    if brake_decel is not None:
        x = tb[:, None]
        Qb = q_c + qd_r * (x - x ** 2 / Tb + x ** 3 / (3.0 * Tb ** 2))
        Qdb = qd_r * (1.0 - x / Tb) ** 2
    else:
        Qb, Qdb = _quintic(q_c, qd_r, q_e, np.zeros(7), Tb, tb)
    Q = np.vstack((Qa, Qc, Qb))
    Qd = np.vstack((Qda, Qdc, Qdb))
    t = np.arange(len(Q)) * dt
    if np.any(Q < arm.q_lo) or np.any(Q > arm.q_hi):
        k = np.argmax(np.maximum(arm.q_lo - Q, Q - arm.q_hi).max(1))
        raise ValueError(f'joint limit on the throw path at t = {t[k]:.3f} s')
    P = np.array([arm.fk(q)[0] for q in Q])
    V = np.array([arm.site_velocity(q, qd) for q, qd in zip(Q, Qd)])
    return ThrowPlan(t, Q, Qd, P, V, Ta, p_r, v_r * u, h)


def find_release(arm, p_release, target, theta, seeds, joint_accel=25.0, coast=0.04,
                 finger_dir=None, speed_scale=1.0, zero_spin=True, brake_accel=None,
                 brake_decel=None):
    """Release configuration at p_release for a joint-space throw.

    Tool (palm -> fingertips) along the throw direction u, fingers opening horizontally
    across it. Every IK solution from `seeds` is turned into a full plan; the feasible one
    (whole path inside the joint limits) with the lowest peak joint speed wins.
    Returns (plan, R) or (None, R).
    """
    p_release, target = np.asarray(p_release, float), np.asarray(target, float)
    h = target[:2] - p_release[:2]
    h = np.array([h[0], h[1], 0.0]) / np.linalg.norm(h)
    u = math.cos(theta) * h + math.sin(theta) * np.array([0.0, 0.0, 1.0])
    if finger_dir is None:
        finger_dir = [h[1], -h[0], 0.0]
    R = tool_orientation(arm, u, finger_dir)
    best, best_w = None, None
    for s in seeds:
        q, ok = arm.ik(p_release, R, s)
        if not ok:
            continue
        try:
            plan = plan_throw_joint(arm, q, target, theta, joint_accel=joint_accel,
                                    coast=coast, speed_scale=speed_scale,
                                    zero_spin=zero_spin, brake_accel=brake_accel,
                                    brake_decel=brake_decel)
        except ValueError:
            continue
        w = float(np.abs(plan.Qd).max())
        if best_w is None or w < best_w:
            best, best_w = plan, w
    return best, R


def feedforward_ctrl(arm, plan, kp, kv, gravity=False):
    """Position commands that make MuJoCo position servos follow the plan closely.

    A position actuator applies  tau = kp (ctrl - q) - kv qd.  To get the torque the
    motion needs (inverse dynamics: M qdd + C qd [+ g]) at the planned state:
        ctrl = q + (kv qd + tau_id) / kp
    Without it the soft wrist servos (kp 10) lag the throw by ~0.1 s and the release
    velocity comes out tens of degrees off. gravity=False: the MuJoCo bridge cancels
    gravity (the real arm compensates its own weight).
    Simulation only: the real arm runs its own joint controller.
    """
    m = arm.model
    d = mujoco.MjData(m)
    if not gravity:
        g_saved = m.opt.gravity.copy()
        m.opt.gravity[:] = 0.0
    dt = plan.t[1] - plan.t[0]
    Qdd = np.gradient(plan.Qd, dt, axis=0)
    kp, kv = np.asarray(kp, float), np.asarray(kv, float)
    C = np.empty_like(plan.Q)
    try:
        for k in range(len(plan.t)):
            d.qpos[arm.qadr] = plan.Q[k]
            d.qvel[:] = 0.0
            d.qvel[arm.dadr] = plan.Qd[k]
            d.qacc[:] = 0.0
            d.qacc[arm.dadr] = Qdd[k]
            mujoco.mj_inverse(m, d)
            tau = d.qfrc_inverse[arm.dadr]
            C[k] = plan.Q[k] + (kv * plan.Qd[k] + tau) / kp
    finally:
        if not gravity:
            m.opt.gravity[:] = g_saved
    return C
