"""Joint trajectories for the gesture responses (planning only, no ROS).

Every motion is a Cartesian path of the gripper (MuJoCo site 'pinch_site') turned into
joint positions with inverse kinematics, and checked for reach and collisions. These
joint paths are a pre-check and set the timing: at run time gesture_motion_node sends
the gripper poses along them to ik_node, which computes the joints the arm follows.
"""
import mujoco
import numpy as np

ARM_JOINTS = [f'joint{i}' for i in range(1, 8)]
SAMPLES = 300


def min_jerk(s):
    """0..1 -> 0..1 with zero velocity and acceleration at both ends."""
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


def ramped(u, ramp=0.15):
    """0..1 -> 0..1 at constant speed with short acceleration ramps (for oscillations)."""
    if u < ramp:
        return u * u / (2 * ramp * (1 - ramp))
    if u > 1 - ramp:
        return 1 - (1 - u) ** 2 / (2 * ramp * (1 - ramp))
    return (u - ramp / 2) / (1 - ramp)


def rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


# corner angles of the polygons, in degrees clockwise from the top
CORNERS = {'square': (-45, 45, 135, 225), 'triangle': (0, 120, 240)}
FIGURES = ('circle', *CORNERS)

def axis_angle(axis, angle):
    """Rotation matrix of `angle` radians about `axis`."""
    k = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def rpy_degrees(R):
    """[roll, pitch, yaw] in degrees with R = Rz(yaw) Ry(pitch) Rx(roll), the convention
    of ik_node (it gets them in degrees on input_obj_position, through main_node)."""
    cos_pitch = np.hypot(R[2, 1], R[2, 2])
    pitch = np.arctan2(-R[2, 0], cos_pitch)
    if cos_pitch > 1e-6:
        roll, yaw = np.arctan2(R[2, 1], R[2, 2]), np.arctan2(R[1, 0], R[0, 0])
    else:   # pitch = +-90 deg: only roll -+ yaw is defined, take roll = 0
        roll, yaw = 0.0, np.arctan2(-R[0, 1], R[1, 1])
    return np.degrees([roll, pitch, yaw]).tolist()


class MotionPlanner:
    def __init__(self, model_path, home, centre_offset=(0.0, 0.0, 0.10)):
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.site = self.model.site('pinch_site').id
        self.lo, self.hi = self.model.jnt_range[:7].T.copy()
        self.home = np.asarray(home, dtype=float)
        self.home_pos, self.home_rot = self.fk(self.home)
        # Centre of the up-down motion and of the figures. Above home, because the
        # elbow (joint4) is close to its limit when the gripper goes lower.
        self.centre = self.home_pos + centre_offset

    def fk(self, q):
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[:7] = q
        self.data.qpos[7:9] = 0.025
        mujoco.mj_forward(self.model, self.data)
        return (self.data.site_xpos[self.site].copy(),
                self.data.site_xmat[self.site].reshape(3, 3).copy())

    def collisions(self, q):
        """Names of the bodies in contact (the two fingers touching each other is fine)."""
        self.fk(q)
        pairs = set()
        for contact in self.data.contact:
            names = tuple(sorted(self.model.body(self.model.geom_bodyid[g]).name
                                 for g in (contact.geom1, contact.geom2)))
            if names != ('gripper_link1', 'gripper_link2'):
                pairs.add(names)
        return pairs

    def ik(self, pos, rot, seed):
        """Damped least squares; the redundant DoF is pulled towards the seed."""
        q = np.array(seed, dtype=float)
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        quat, omega = np.zeros(4), np.zeros(3)
        for _ in range(200):
            p, R = self.fk(q)
            mujoco.mju_mat2Quat(quat, (rot @ R.T).flatten())
            mujoco.mju_quat2Vel(omega, quat, 1.0)
            error = np.concatenate([pos - p, omega])
            if np.linalg.norm(error) < 1e-4:
                break
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site)
            J = np.vstack([jacp, jacr])[:, :7]
            J_inv = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            step = J_inv @ error + (np.eye(7) - J_inv @ J) @ (0.1 * (seed - q))
            step *= min(1.0, 0.2 / max(np.linalg.norm(step), 1e-9))
            q = np.clip(q + step, self.lo, self.hi)
        p, R = self.fk(q)
        angle = np.arccos(np.clip((np.trace(rot @ R.T) - 1) / 2, -1, 1))
        if np.linalg.norm(pos - p) > 0.005 or angle > 0.05:
            raise ValueError(f'unreachable pose: position {np.round(pos, 3).tolist()}')
        return q

    def check(self, path):
        for q in path:
            hits = self.collisions(q)
            if hits:
                raise ValueError(f'the path collides: {sorted(hits)}')

    def approach(self, rot):
        """Seed for a pose whose orientation is far from home: rotate there gradually."""
        q = self.home
        p0, R0 = self.fk(self.home)
        quat, rotvec = np.zeros(4), np.zeros(3)
        mujoco.mju_mat2Quat(quat, (rot @ R0.T).flatten())
        mujoco.mju_quat2Vel(rotvec, quat, 1.0)

        def partial(s, goal_pos):
            angle = np.linalg.norm(rotvec) * s
            turn = np.eye(3)
            if angle > 1e-9:
                k = rotvec / np.linalg.norm(rotvec)
                K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                turn = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
            return p0 + s * (goal_pos - p0), turn @ R0

        def run(goal_pos):
            nonlocal q
            for s in np.linspace(0, 1, 20)[1:]:
                q = self.ik(*partial(s, goal_pos), q)
            return q

        return run

    def cartesian(self, pose, ease=min_jerk):
        """Joint path for pose(u) -> (position, rotation), u from 0 to 1. Solved as one
        continuous path, so that the redundant joint never jumps."""
        position, rotation = pose(0.0)
        q = self.approach(rotation)(position)
        path = []
        for s in np.linspace(0, 1, SAMPLES):
            q = self.ik(*pose(ease(s)), q)
            path.append(q)
        path = np.array(path)
        self.check(path)
        return path

    def pointing(self):
        """Direction the gripper points (wrist to fingertips), in the tool frame. The
        tool frame's own z axis is the direction the fingers close in, not this."""
        self.fk(self.home)
        wrist = self.data.xanchor[self.model.joint('joint7').id].copy()
        v = self.home_rot.T @ (self.home_pos - wrist)
        return v / np.linalg.norm(v)

    def tilted_up(self, degrees):
        """Home orientation turned so that the gripper points `degrees` further up
        (90 is straight up only if it points horizontally at home)."""
        now = self.home_rot @ self.pointing()
        up = np.array([0.0, 0.0, 1.0])
        angle = min(np.radians(degrees), np.arccos(np.clip(now @ up, -1, 1)))
        return axis_angle(np.cross(now, up), angle) @ self.home_rot

    def grip_pose(self, roll_degrees=90.0):
        """Joints with the gripper at self.centre, turned about the direction it points
        so that the fingers close vertically (at home they close sideways)."""
        roll = axis_angle(self.pointing(), np.radians(roll_degrees))
        q = self.approach(self.home_rot @ roll)(self.centre)
        if self.collisions(q):
            raise ValueError(f'the grip pose collides: {sorted(self.collisions(q))}')
        return q

    def wave(self, height=0.12, width=0.10, tilt=0.5, up_degrees=55.0, cycles=2):
        """Gripper tilted up, swaying from side to side while it leans towards the side
        it moves to, like a waving hand (tilt in radians at each end). Fully upright
        is out of reach near home: it needs a very different arm configuration."""
        centre = self.home_pos + [0, 0, height]
        upright = self.tilted_up(up_degrees)

        def pose(u):
            swing = np.sin(2 * np.pi * cycles * u)
            return centre + [0, width * swing, 0], rot_x(-tilt * swing) @ upright

        return self.cartesian(pose, ease=ramped)

    def up_down(self, amplitude=0.08, cycles=2):
        def pose(u):
            return (self.centre + [0, 0, amplitude * np.sin(2 * np.pi * cycles * u)],
                    self.home_rot)

        return self.cartesian(pose, ease=ramped)

    def figure(self, name, radius=0.08):
        """Draw a figure in the air, in the vertical y-z plane around self.centre.

        The gripper traces the ideal shape, starting at the top; it does not copy the
        movement of the person's hand. To add a figure, list its corners in CORNERS and
        record a gesture class with the same name.
        """
        def offset(y, z):
            return self.centre + radius * np.array([0, y, z])

        if name == 'circle':
            def pose(u):
                a = 2 * np.pi * u
                return offset(np.sin(a), np.cos(a)), self.home_rot
            return self.cartesian(pose)

        # polygon: straight edges, stopping at each corner so that it stays sharp
        corners = [np.array([np.sin(a), np.cos(a)]) for a in np.radians(CORNERS[name])]
        corners.append(corners[0])
        edges = len(corners) - 1

        def pose(u):
            i = min(int(u * edges), edges - 1)
            along = min_jerk(u * edges - i)
            return offset(*(corners[i] + along * (corners[i + 1] - corners[i]))), self.home_rot

        return self.cartesian(pose, ease=lambda u: u)


def timed(path, seconds, max_speed, rate):
    """Resample a joint path to `rate` Hz, slowing it down if a joint would be too fast."""
    fastest = np.abs(np.diff(path, axis=0)).max() * (len(path) - 1)  # rad per full path
    seconds = max(seconds, fastest / max_speed)
    t = np.linspace(0, 1, max(2, int(seconds * rate)))
    s = np.linspace(0, 1, len(path))
    return np.stack([np.interp(t, s, path[:, j]) for j in range(path.shape[1])], axis=1)


def transfer(q_from, q_to, max_speed, rate):
    """Smooth joint-space move; min-jerk peaks at 1.875 times the mean speed."""
    seconds = max(0.5, 1.875 * np.abs(q_to - q_from).max() / max_speed)
    s = min_jerk(np.linspace(0, 1, int(seconds * rate)))[:, None]
    return q_from + s * (q_to - q_from)
