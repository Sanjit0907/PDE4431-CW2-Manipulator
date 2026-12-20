"""
robot.py - Kinematic model of a 5-DOF "column" manipulator (R-P-R-R-R).

Joint layout
------------
  J1  waist      revolute   rotates the whole arm about the vertical base axis
  J2  lift       PRISMATIC  slides the shoulder up/down a vertical mast
  J3  shoulder   revolute   pitch
  J4  elbow      revolute   pitch
  J5  wrist      revolute   pitch (keeps the tool pointing straight down)

All transforms use STANDARD Denavit-Hartenberg convention:
    T(i-1 -> i) = Rz(theta_i) * Tz(d_i) * Tx(a_i) * Rx(alpha_i)

Units: metres and radians.
"""

import numpy as np

# ----------------------------------------------------------------------------
# Kinematic parameters (the "D-H table")
# ----------------------------------------------------------------------------
# Each row: joint type, theta (fixed part / offset), d (fixed part), a, alpha
#   type 'R' -> theta_i = theta_offset + q_i
#   type 'P' -> d_i     = d_offset     + q_i
BASE_HEIGHT = 0.30   # d1 : height of the waist bearing above the floor
L_UPPER = 0.50       # a3 : shoulder -> elbow
L_FORE = 0.45        # a4 : elbow -> wrist
L_TOOL = 0.15        # a5 : wrist -> tool centre point (TCP)

DH = [
    # type  theta_off   d_off        a        alpha
    ("R",   0.0,        BASE_HEIGHT, 0.0,     0.0),          # 1 waist
    ("P",   0.0,        0.0,         0.0,     np.pi / 2),    # 2 lift (prismatic)
    ("R",   0.0,        0.0,         L_UPPER, 0.0),          # 3 shoulder
    ("R",   0.0,        0.0,         L_FORE,  0.0),          # 4 elbow
    ("R",   0.0,        0.0,         L_TOOL,  0.0),          # 5 wrist
]

JOINT_NAMES = ["theta1 (waist)", "d2 (lift)", "theta3 (shoulder)",
               "theta4 (elbow)", "theta5 (wrist)"]

# Joint limits [min, max] (rad for R joints, m for the P joint)
LIMITS = np.array([
    [np.radians(-170), np.radians(170)],
    [0.00, 0.80],
    [np.radians(-100), np.radians(110)],
    [np.radians(-160), np.radians(160)],
    [np.radians(-150), np.radians(150)],
])

HOME = np.array([0.0, 0.40, np.radians(60), np.radians(-110), np.radians(-40)])


# ----------------------------------------------------------------------------
# Forward kinematics
# ----------------------------------------------------------------------------
def dh_transform(theta, d, a, alpha):
    """Homogeneous transform for one standard D-H link."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ])


def link_params(q):
    """Return the (theta, d, a, alpha) of every link for joint vector q."""
    rows = []
    for qi, (jtype, th0, d0, a, alpha) in zip(q, DH):
        if jtype == "R":
            rows.append((th0 + qi, d0, a, alpha))
        else:
            rows.append((th0, d0 + qi, a, alpha))
    return rows


def fk_all(q):
    """List of 4x4 transforms T0_0, T0_1, ... T0_5 (base to every frame)."""
    T = np.eye(4)
    frames = [T.copy()]
    for theta, d, a, alpha in link_params(q):
        T = T @ dh_transform(theta, d, a, alpha)
        frames.append(T.copy())
    return frames


def fk(q):
    """Pose of the tool frame (T0_5)."""
    return fk_all(q)[-1]


def tool_position(q):
    return fk(q)[:3, 3]


def tool_pitch(q):
    """Pitch of the tool in its vertical plane (-90 deg = pointing down)."""
    return q[2] + q[3] + q[4]


# ----------------------------------------------------------------------------
# Inverse kinematics (closed form + redundancy resolution)
# ----------------------------------------------------------------------------
class IKError(ValueError):
    pass


def ik(target, pitch=-np.pi / 2, lift_clearance=0.15, elbow_up=True):
    """
    Analytic inverse kinematics.

    target          : (x, y, z) position for the tool centre point
    pitch           : desired tool pitch in the arm plane (-pi/2 = vertical down)
    lift_clearance  : the arm has 5 DOF but a position+pitch task needs only 4,
                      so the prismatic lift is REDUNDANT. We resolve it by
                      parking the shoulder `lift_clearance` above the wrist
                      (clipped to the mast travel), which keeps the elbow
                      high and away from shelves and the floor.
    """
    x, y, z = target

    # 1) Waist angle: point the arm plane at the target
    th1 = np.arctan2(y, x)
    r = np.hypot(x, y)

    # 2) Wrist centre = target backed off along the tool axis
    rw = r - L_TOOL * np.cos(pitch)
    zw = z - L_TOOL * np.sin(pitch)

    # 3) Redundancy: choose the prismatic stroke
    h_min = BASE_HEIGHT + LIMITS[1, 0]
    h_max = BASE_HEIGHT + LIMITS[1, 1]
    h_shoulder = np.clip(zw + lift_clearance, h_min, h_max)
    d2 = h_shoulder - BASE_HEIGHT

    # 4) Planar two-link problem shoulder -> wrist
    dz = zw - h_shoulder
    c4 = (rw ** 2 + dz ** 2 - L_UPPER ** 2 - L_FORE ** 2) / (2 * L_UPPER * L_FORE)
    if abs(c4) > 1.0:
        raise IKError(f"target {np.round(target, 3)} is out of reach")
    s4 = -np.sqrt(1 - c4 ** 2) if elbow_up else np.sqrt(1 - c4 ** 2)
    th4 = np.arctan2(s4, c4)
    th3 = np.arctan2(dz, rw) - np.arctan2(L_FORE * s4, L_UPPER + L_FORE * c4)

    # 5) Wrist pitch gives the requested tool orientation
    th5 = pitch - th3 - th4

    q = np.array([th1, d2, th3, th4, wrap(th5)])
    if not within_limits(q):
        raise IKError(f"solution for {np.round(target, 3)} violates joint limits: "
                      f"{np.round(q, 3)}")
    return q


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def within_limits(q, tol=1e-9):
    return bool(np.all(q >= LIMITS[:, 0] - tol) and np.all(q <= LIMITS[:, 1] + tol))


# ----------------------------------------------------------------------------
# Jacobian, manipulability and singularities
# ----------------------------------------------------------------------------
def jacobian(q):
    """
    Geometric Jacobian (6 x 5) of the tool frame, built from the D-H frames:
      revolute joint i :  Jv = z(i-1) x (o_tool - o(i-1)),  Jw = z(i-1)
      prismatic joint i:  Jv = z(i-1),                      Jw = 0
    Maps joint rates [th1', d2', th3', th4', th5'] to the tool's linear and
    angular velocity [vx, vy, vz, wx, wy, wz].
    """
    T = fk_all(q)
    o_tool = T[-1][:3, 3]
    J = np.zeros((6, 5))
    for i, (jtype, *_rest) in enumerate(DH):
        z, o = T[i][:3, 2], T[i][:3, 3]
        if jtype == "R":
            J[:3, i] = np.cross(z, o_tool - o)
            J[3:, i] = z
        else:
            J[:3, i] = z
    return J


def task_jacobian(q):
    """
    4 x 5 Jacobian of the task actually used here: tool position (x, y, z)
    plus tool pitch (theta3 + theta4 + theta5). One column more than rows, so
    the arm is kinematically redundant by one degree of freedom.
    """
    return np.vstack([jacobian(q)[:3], [0.0, 0.0, 1.0, 1.0, 1.0]])


def manipulability(q):
    """Yoshikawa manipulability w = sqrt(det(J J^T)); w -> 0 at a singularity."""
    J = task_jacobian(q)
    return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))


def velocity_ellipsoid(q):
    """Principal axes (columns) and lengths of the tool's linear-velocity ellipsoid."""
    Jv = jacobian(q)[:3]
    vals, vecs = np.linalg.eigh(Jv @ Jv.T)
    return vecs, np.sqrt(np.clip(vals, 0.0, None))


def _reference_manipulability(n=4000, seed=1):
    """Largest w found over random poses - used to scale the on-screen gauge."""
    rng = np.random.default_rng(seed)
    qs = rng.uniform(LIMITS[:, 0], LIMITS[:, 1], size=(n, 5))
    return max(manipulability(q) for q in qs)


W_REF = _reference_manipulability()


def singularity_note(q):
    """Human-readable reason when the arm is near one of its singularities."""
    notes = []
    if abs(np.sin(q[3])) < 0.12:
        notes.append("elbow straight (theta4 ~ 0)")
    wrist = fk_all(q)[4][:3, 3]
    if np.hypot(wrist[0], wrist[1]) < 0.08:
        notes.append("wrist over waist axis")
    return "; ".join(notes)


# ----------------------------------------------------------------------------
# Trajectory generation
# ----------------------------------------------------------------------------
def quintic(s):
    """Quintic time-scaling: s in [0,1] -> [0,1] with zero vel & acc at ends."""
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def joint_move(q0, q1, n):
    """Joint-space interpolation (smooth quintic profile), n samples."""
    return [q0 + (q1 - q0) * quintic(i / (n - 1)) for i in range(n)]


def cartesian_move(p0, p1, n, pitch=-np.pi / 2):
    """Straight-line tool path, solved with IK at every sample."""
    out = []
    for i in range(n):
        p = p0 + (p1 - p0) * quintic(i / (n - 1))
        out.append(ik(p, pitch))
    return out


def dh_table_rows(q=None):
    """Human-readable D-H table (used by the GUI and README)."""
    rows = []
    for i, (jtype, th0, d0, a, alpha) in enumerate(DH, start=1):
        th = f"q{i}" if jtype == "R" else f"{np.degrees(th0):.0f}"
        d = f"q{i}" if jtype == "P" else f"{d0:.2f}"
        if q is not None:
            if jtype == "R":
                th = f"{np.degrees(th0 + q[i - 1]):7.1f}"
            else:
                d = f"{d0 + q[i - 1]:.3f}"
        rows.append((i, jtype, th, d, f"{a:.2f}", f"{np.degrees(alpha):.0f}"))
    return rows
