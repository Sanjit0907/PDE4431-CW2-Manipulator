"""
task.py - The work cell (floor blocks + three shelves) and the motion plan
that picks each block off the floor and places it on its shelf.

The plan is a list of Frame objects, which the interactive GUI plays back
one after another.
"""

from dataclasses import dataclass, field
import numpy as np

import robot

BLOCK = 0.06            # block edge length (m)
SHELF_SIZE = 0.26       # shelf board is SHELF_SIZE x SHELF_SIZE
SHELF_THICK = 0.02
APPROACH = 0.15         # approach / retreat height above pick & place points
FPS = 30

# Default camera (degrees) used by the GUI
CAM_ELEV = 16
CAM_AZIM = 105


@dataclass
class Shelf:
    name: str
    centre: np.ndarray      # (x, y) of the board centre
    height: float           # top surface height above the floor


# Three blocks lying on the floor (x, y)
FLOOR_BLOCKS = [np.array([0.72, -0.28]),
                np.array([0.48, -0.58]),
                np.array([0.12, -0.74])]

BLOCK_COLOURS = ["#e4572e", "#29a8ab", "#f3a712"]

# Three shelves at different heights and locations around the robot
SHELVES = [Shelf("Shelf 1 (low)",  np.array([0.66, 0.36]),  0.35),
           Shelf("Shelf 2 (mid)",  np.array([0.10, 0.76]),  0.75),
           Shelf("Shelf 3 (high)", np.array([-0.58, 0.42]), 1.15)]


def pick_point(i):
    """TCP position when gripping block i on the floor (TCP at block top)."""
    x, y = FLOOR_BLOCKS[i]
    return np.array([x, y, BLOCK])


def place_point(i):
    """TCP position when block i sits on shelf i."""
    s = SHELVES[i]
    return np.array([s.centre[0], s.centre[1], s.height + BLOCK])


def above(p, dz=APPROACH):
    return p + np.array([0.0, 0.0, dz])


# ----------------------------------------------------------------------------
# Collision clearance between the arm and the work cell
# ----------------------------------------------------------------------------
SHELF_RADIUS = SHELF_SIZE / 2 + 0.02   # hexagonal board, treated as a cylinder
COLUMN_RADIUS = 0.015                  # shelf support column
LINK_RADIUS = 0.025                    # links treated as 50 mm diameter capsules
_LINK_NAMES = ["upper arm", "forearm", "wrist/tool"]


def _dist_to_board(p, s):
    dr = max(np.hypot(p[0] - s.centre[0], p[1] - s.centre[1]) - SHELF_RADIUS, 0.0)
    dz = max(s.height - SHELF_THICK - p[2], 0.0, p[2] - s.height)
    return np.hypot(dr, dz)


def _dist_to_column(p, s):
    z0, z1 = 0.08, s.height - SHELF_THICK
    dz = max(z0 - p[2], 0.0, p[2] - z1)
    return np.hypot(np.hypot(p[0] - s.centre[0], p[1] - s.centre[1]), dz) - COLUMN_RADIUS


def clearance(q, samples=24):
    """
    Smallest gap (m) between the arm links (upper arm, forearm, wrist/tool,
    modelled as capsules) and every shelf board, shelf column and the floor.
    Returns (gap, description). A negative gap would mean a collision.
    """
    P = [T[:3, 3] for T in robot.fk_all(q)]
    best, what = np.inf, ""
    for k, (a, b) in enumerate([(P[2], P[3]), (P[3], P[4]), (P[4], P[5])]):
        for t in np.linspace(0.0, 1.0, samples):
            p = a + (b - a) * t
            for s in SHELVES:
                for d, part in ((_dist_to_board(p, s), "board"), (_dist_to_column(p, s), "column")):
                    d -= LINK_RADIUS
                    if d < best:
                        best, what = d, f"{_LINK_NAMES[k]} - {s.name.split(' (')[0]} {part}"
            if k < 2 and p[2] - LINK_RADIUS < best:      # tool is meant to reach the floor
                best, what = p[2] - LINK_RADIUS, f"{_LINK_NAMES[k]} - floor"
    return best, what


@dataclass
class Frame:
    q: np.ndarray
    blocks: np.ndarray                # (3, 3) block bottom-centre positions
    caption: str = ""
    gripper_closed: bool = False
    holding: int = -1                 # index of block in the gripper, or -1
    azim: float = None                # optional camera azimuth for the frame
    elev: float = None


@dataclass
class Planner:
    """Accumulates frames while tracking the robot and block state."""
    q: np.ndarray = field(default_factory=lambda: robot.HOME.copy())
    blocks: np.ndarray = None
    holding: int = -1
    closed: bool = False
    frames: list = field(default_factory=list)

    def __post_init__(self):
        if self.blocks is None:
            self.blocks = initial_blocks()

    # -- helpers ---------------------------------------------------------
    def _emit(self, q, caption):
        self.q = np.array(q)
        if self.holding >= 0:
            tcp = robot.tool_position(self.q)
            self.blocks[self.holding] = tcp - np.array([0, 0, BLOCK])
        self.frames.append(Frame(self.q.copy(), self.blocks.copy(), caption,
                                 self.closed, self.holding))

    def hold(self, seconds, caption):
        for _ in range(max(1, int(seconds * FPS))):
            self._emit(self.q, caption)

    def move_joint(self, q_goal, seconds, caption):
        for q in robot.joint_move(self.q, np.asarray(q_goal), max(2, int(seconds * FPS))):
            self._emit(q, caption)

    def move_to(self, p, seconds, caption):
        """Joint-space move to a Cartesian target (IK at the goal only)."""
        self.move_joint(robot.ik(p), seconds, caption)

    def move_line(self, p, seconds, caption):
        """Straight-line Cartesian move (IK at every frame)."""
        p0 = robot.tool_position(self.q)
        for q in robot.cartesian_move(p0, np.asarray(p), max(2, int(seconds * FPS))):
            self._emit(q, caption)

    def grip(self, block, seconds, caption):
        self.closed = True
        self.holding = block
        self.hold(seconds, caption)

    def release(self, seconds, caption):
        self.closed = False
        self.holding = -1
        self.hold(seconds, caption)


def initial_blocks():
    return np.array([[x, y, 0.0] for x, y in FLOOR_BLOCKS])


# ----------------------------------------------------------------------------
# Plans
# ----------------------------------------------------------------------------
def plan_reach(target_name, q_start=None, blocks=None, seconds=3.0):
    """Move from the current pose to one of the four required positions."""
    pl = Planner(q=(robot.HOME.copy() if q_start is None else q_start.copy()),
                 blocks=(initial_blocks() if blocks is None else blocks.copy()))
    targets = {"Home": None, "Floor": pick_point(0),
               "Shelf 1": place_point(0), "Shelf 2": place_point(1),
               "Shelf 3": place_point(2)}
    p = targets[target_name]
    if p is None:
        pl.move_joint(robot.HOME, seconds, "Moving to HOME")
    else:
        pl.move_to(above(p), seconds * 0.7, f"Approaching {target_name}")
        pl.move_line(p, seconds * 0.3, f"Reaching {target_name}")
    pl.hold(0.6, f"At {target_name}")
    return pl.frames


def plan_pick_and_place(pl, i, speed=1.0):
    """Append the full pick-and-place cycle for block i to planner pl."""
    s = SHELVES[i]
    n = i + 1
    t = lambda sec: sec / speed
    pl.move_to(above(pick_point(i)), t(3.0), f"Block {n}: moving above floor block")
    pl.move_line(pick_point(i), t(1.6), f"Block {n}: straight-line descent")
    pl.grip(i, t(0.8), f"Block {n}: gripper closed")
    pl.move_line(above(pick_point(i)), t(1.6), f"Block {n}: lifting off the floor")
    pl.move_to(above(place_point(i)), t(3.4), f"Block {n}: transferring to {s.name}")
    pl.move_line(place_point(i), t(1.6), f"Block {n}: lowering onto {s.name}")
    pl.release(t(0.8), f"Block {n}: released on {s.name}")
    pl.move_line(above(place_point(i)), t(1.4), f"Block {n}: retreating")


def plan_full_task(speed=1.0):
    pl = Planner()
    pl.hold(0.8 / speed, "HOME - starting pick-and-place task")
    for i in range(3):
        plan_pick_and_place(pl, i, speed)
    pl.move_joint(robot.HOME, 3.0 / speed, "Task complete - returning HOME")
    pl.hold(1.0 / speed, "All three blocks placed")
    return pl.frames
