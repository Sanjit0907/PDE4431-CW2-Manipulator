"""
simulator.py - 3D animated simulation of the R-P-R-R-R manipulator.

Interactive mode (default):
    python simulator.py
        Buttons: Home | Floor | Shelf 1 | Shelf 2 | Shelf 3 | Run full task | Reset
        Checkboxes: D-H frames, velocity ellipsoid.
"""

import sys
import time

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox
import matplotlib.lines
from matplotlib.widgets import Button, CheckButtons
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import robot
import task

# ----------------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------------
INK = "#1f2933"         # main text
MUTED = "#6b7785"       # secondary text
RULE = "#dde2e8"        # separators, tracks, grid
PANEL = "#f4f6f8"       # sidebar background
ACCENT = "#1f6feb"      # highlights (ellipsoid, primary button, gauges)
GOOD, WARN = "#2f9e44", "#e8590c"

ROBOT_COLOURS = ["#3e4c59", "#9aa5b1", "#f08c2e", "#f08c2e", "#3e4c59"]
ROBOT_WIDTHS = [11, 8, 7, 6, 4.5]
JOINT_COLOURS = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2"]
BLOCK_COLOURS = ["#e15759", "#4e79a7", "#edc948"]
JOINT_NAMES = ["Waist", "Lift", "Shoulder", "Elbow", "Wrist"]

# drawing order of the 3D view, back to front
Z_FLOOR, Z_POST, Z_BOARD, Z_BLOCK, Z_ROBOT = 1, 2, 3, 4, 5

matplotlib.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 9,
    "text.color": INK,
    "axes.edgecolor": "#b8c0ca",
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def box_faces(centre_xy, z0, sx, sy, sz):
    """6 faces of an axis-aligned box whose bottom centre is at (x, y, z0)."""
    x, y = centre_xy
    X = [x - sx / 2, x + sx / 2]
    Y = [y - sy / 2, y + sy / 2]
    Z = [z0, z0 + sz]
    v = np.array([[X[i], Y[j], Z[k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    idx = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    return [v[f] for f in idx]


def disc_faces(cx, cy, r, z0, z1, n=40):
    """Top, bottom and side faces of a flat cylinder (a round shelf board)."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = cx + r * np.cos(t), cy + r * np.sin(t)
    top = np.c_[x, y, np.full(n, z1)]
    bot = np.c_[x, y, np.full(n, z0)]
    sides = [np.array([bot[k - 1], bot[k], top[k], top[k - 1]]) for k in range(n)]
    return [top, bot] + sides


BUTTONS = ["Home", "Floor", "Shelf 1", "Shelf 2", "Shelf 3", "Run full task", "Reset"]
BUTTON_SLOTS = [(0, 0, 1), (0, 1, 1), (0, 2, 1), (0, 3, 1), (1, 0, 1), (1, 1, 2), (1, 3, 1)]
BUTTON_GAP = 0.006


def button_rects(x0, w):
    """Figure-coordinate rectangles (x, y, width, height) of the control buttons."""
    bw = (w - 3 * BUTTON_GAP) / 4
    return [(x0 + col * (bw + BUTTON_GAP), 0.105 - row * 0.045,
             bw * span + BUTTON_GAP * (span - 1), 0.036) for row, col, span in BUTTON_SLOTS]


def block_status(i, p, holding):
    """Plain-language state of block i for the task panel."""
    if holding == i:
        return "In gripper", ACCENT
    s = task.SHELVES[i]
    if abs(p[2] - s.height) < 0.02 and np.hypot(*(p[:2] - s.centre)) < 0.03:
        return "Placed", GOOD
    if p[2] < 0.01:
        return "On floor", MUTED
    return "Moving", ACCENT


# ----------------------------------------------------------------------------
# The view
# ----------------------------------------------------------------------------
class RobotView:
    """Owns the figure and all artists; draw(frame) updates them in place."""

    SIDE_X = 0.705          # left edge of the sidebar
    PAD = 0.018

    def __init__(self, interactive=True):
        self.interactive = interactive
        self.fig = plt.figure(figsize=(16, 9))
        self.fig.canvas.manager.set_window_title("PDE4431 CW2 - R-P-R-R-R manipulator")
        self.show_frames = True
        self.show_ellipsoid = True
        self.trail, self.history = [], []
        self.trail_max = 300
        self.t = 0.0
        self._build_header()
        self._build_scene()
        self._build_robot()
        self._build_sidebar()
        self._build_plots()

    # -- header ------------------------------------------------------------------
    def _build_header(self):
        f = self.fig
        f.text(0.025, 0.952, "R-P-R-R-R manipulator  \u2013  pick and place", fontsize=15,
               weight="semibold")
        self.caption = f.text(0.025, 0.918, "", fontsize=10.5, color=MUTED)
        self.clock = f.text(self.SIDE_X - 0.02, 0.952, "", fontsize=10, color=MUTED,
                            ha="right")

    # -- 3D work cell ------------------------------------------------------------
    def _build_scene(self):
        ax = self.ax = self.fig.add_axes([0.0, 0.27, 0.70, 0.66], projection="3d")
        ax.set_xlim(-0.9, 0.9); ax.set_ylim(-0.9, 0.9); ax.set_zlim(0, 1.4)
        ax.set_box_aspect((1.8, 1.8, 1.4), zoom=1.2)
        ax.view_init(elev=task.CAM_ELEV, azim=task.CAM_AZIM)
        for axis, lab in ((ax.xaxis, "x (m)"), (ax.yaxis, "y (m)"), (ax.zaxis, "z (m)")):
            axis.set_pane_color((1, 1, 1, 0))
            axis._axinfo["grid"].update(color=RULE, linewidth=0.6)
            axis.line.set_color("#b8c0ca")
            axis.set_label_text(lab, fontsize=8, color=MUTED)
        ax.zaxis.set_pane_color((0.965, 0.97, 0.975, 1))
        ax.set_xticks([-0.5, 0, 0.5]); ax.set_yticks([-0.5, 0, 0.5])
        ax.set_zticks([0, 0.5, 1.0])
        ax.tick_params(labelsize=7, pad=0)

        # Fixed drawing order. matplotlib's automatic 3D ordering sorts whole objects
        # by their average depth, which painted the wide shelf boards over the blocks
        # standing on them; layering explicitly keeps every block visibly on its shelf.
        ax.computed_zorder = False

        # reach limit and floor positions
        th = np.linspace(0, 2 * np.pi, 120)
        reach = robot.L_UPPER + robot.L_FORE
        ax.plot(reach * np.cos(th), reach * np.sin(th), 0 * th, "--", color="#b8c0ca", lw=0.8,
                zorder=Z_FLOOR)
        for i, (x, y) in enumerate(task.FLOOR_BLOCKS):
            h = task.BLOCK / 2 + 0.012
            ax.plot([x - h, x + h, x + h, x - h, x - h], [y - h, y - h, y + h, y + h, y - h],
                    [0.001] * 5, color=BLOCK_COLOURS[i], lw=0.9, alpha=0.7, zorder=Z_FLOOR)

        # robot base plate
        ax.add_collection3d(Poly3DCollection(box_faces((0, 0), 0, 0.22, 0.22, 0.02),
                                             facecolor="#cbd2d9", edgecolor="#7b8794",
                                             linewidths=0.6, zorder=Z_FLOOR))

        # shelves: round board on a single post with a base plate
        r = task.SHELF_SIZE / 2
        for i, s in enumerate(task.SHELVES):
            cx, cy = s.centre
            z1, z0 = s.height, s.height - task.SHELF_THICK
            ax.add_collection3d(Poly3DCollection(disc_faces(cx, cy, r, z0, z1),
                                                 facecolor="#d9dde3", edgecolor="none",
                                                 alpha=0.95, zorder=Z_BOARD))
            t = np.linspace(0, 2 * np.pi, 60)
            ax.plot(cx + r * np.cos(t), cy + r * np.sin(t), np.full(60, z1),
                    color=BLOCK_COLOURS[i], lw=1.8, zorder=Z_BOARD + 0.1)
            ax.plot([cx, cx], [cy, cy], [0.015, z0], color="#7b8794", lw=3,
                    solid_capstyle="butt", zorder=Z_POST)
            ax.add_collection3d(Poly3DCollection(box_faces((cx, cy), 0, 0.12, 0.12, 0.015),
                                                 facecolor="#cbd2d9", edgecolor="#7b8794",
                                                 linewidths=0.5, zorder=Z_POST))
            u = s.centre / np.linalg.norm(s.centre)          # label on the far side
            lx, ly = s.centre + u * (r + 0.07)
            ax.text(lx, ly, z1 + 0.01, f"Shelf {i + 1}\n{s.height:.2f} m", ha="center",
                    va="bottom", fontsize=8, color=INK, linespacing=1.25, zorder=100)

    def _build_robot(self):
        ax = self.ax
        self.links = [ax.plot([], [], [], color=c, lw=w, solid_capstyle="round", zorder=Z_ROBOT)[0]
                      for c, w in zip(ROBOT_COLOURS, ROBOT_WIDTHS)]
        self.joints = ax.plot([], [], [], "o", mfc="white", mec="#3e4c59", mew=1.8, ms=8,
                              zorder=Z_ROBOT + 2)[0]
        self.fingers = [ax.plot([], [], [], color="#3e4c59", lw=3, zorder=Z_ROBOT + 1)[0]
                        for _ in range(2)]
        # one line per axis colour for all six D-H frames (segments split by NaN)
        self.triads = [ax.plot([], [], [], color=c, lw=1.0, zorder=Z_ROBOT + 1)[0]
                       for c in ("#e03131", "#2f9e44", "#1971c2")]
        self.ellipse = ax.plot([], [], [], color=ACCENT, lw=1.0, alpha=0.8,
                               zorder=Z_ROBOT + 1)[0]
        self.trail_line = ax.plot([], [], [], color=ACCENT, lw=1.0, alpha=0.35,
                                  zorder=Z_BLOCK + 0.5)[0]
        self.block_polys = []
        for c in BLOCK_COLOURS:
            p = Poly3DCollection(box_faces((0, 0), 0, task.BLOCK, task.BLOCK, task.BLOCK),
                                 facecolor=c, edgecolor="#3e4c59", linewidths=0.5,
                                 zorder=Z_BLOCK)
            ax.add_collection3d(p)
            self.block_polys.append(p)

    # -- sidebar -------------------------------------------------------------------
    def _heading(self, y, text, note=""):
        f, x0, x1 = self.fig, self.SIDE_X + self.PAD, 1 - self.PAD
        f.text(x0, y, text, fontsize=10.5, weight="semibold")
        if note:
            f.text(x1, y, note, fontsize=8, color=MUTED, ha="right")
        f.lines.append(plt.Line2D([x0, x1], [y - 0.012] * 2, transform=f.transFigure,
                                  color=RULE, lw=1))

    def _build_sidebar(self):
        f = self.fig
        f.patches.append(Rectangle((self.SIDE_X, 0), 1 - self.SIDE_X, 1,
                                   transform=f.transFigure, facecolor=PANEL,
                                   edgecolor="none", zorder=-10))
        f.lines.append(plt.Line2D([self.SIDE_X] * 2, [0, 1], transform=f.transFigure,
                                  color=RULE, lw=1))
        x0, x1 = self.SIDE_X + self.PAD, 1 - self.PAD
        w = x1 - x0

        # D-H table
        self._heading(0.952, "Denavit\u2013Hartenberg parameters", "standard convention")
        self.dh_cols = [x0 + w * c for c in (0.04, 0.17, 0.46, 0.66, 0.83, 1.0)]
        heads = ["i", "Type", "\u03b8 (deg)", "d (m)", "a (m)", "\u03b1 (deg)"]
        for k, (cx, h) in enumerate(zip(self.dh_cols, heads)):
            f.text(cx, 0.912, h, fontsize=8.5, color=MUTED,
                   ha="center" if k < 2 else "right")
        self.dh_cells = [[f.text(cx, 0.885 - r * 0.026, str(val).strip(), fontsize=9.5,
                                 ha="center" if k < 2 else "right")
                          for k, (cx, val) in enumerate(zip(self.dh_cols, row))]
                         for r, row in enumerate(robot.dh_table_rows(robot.HOME))]
        # only the joint variable changes: theta for revolute joints, d for the lift
        self.dh_var = [(r, 3 if robot.DH[r][0] == "P" else 2) for r in range(5)]
        self.dh_dyn = [self.dh_cells[r][k] for r, k in self.dh_var]

        # joint positions
        self._heading(0.735, "Joint positions", "bar = position within limits")
        g = self.gauge_ax = f.add_axes([x0, 0.525, w, 0.18])
        g.set_xlim(0, 1); g.set_ylim(0, 5); g.axis("off")
        self.g_fill, self.g_val = [], []
        for j in range(5):
            yb = 4 - j
            g.text(0, yb + 0.55, f"J{j + 1}  {JOINT_NAMES[j]}", fontsize=9)
            g.text(0.30, yb + 0.55, "prismatic" if j == 1 else "revolute", fontsize=8,
                   color=MUTED)
            g.plot([0, 1], [yb + 0.22] * 2, color=RULE, lw=5, solid_capstyle="butt")
            self.g_fill.append(g.plot([0, 0], [yb + 0.22] * 2, color=JOINT_COLOURS[j], lw=5,
                                      solid_capstyle="butt")[0])
            self.g_val.append(g.text(1, yb + 0.55, "", fontsize=9.5, ha="right"))

        # tool point and conditioning
        self._heading(0.48, "Tool point and conditioning")
        rows = ["Tool position", "Manipulability", "Min. clearance", "Closest pair", "Status"]
        self.kv = {}
        for k, lab in enumerate(rows):
            y = 0.445 - k * 0.027
            f.text(x0, y, lab, fontsize=9, color=MUTED)
            self.kv[lab] = f.text(x1, y, "", fontsize=9.5, ha="right")
        bar = f.add_axes([x0 + w * 0.36, 0.4165, w * 0.36, 0.012])
        bar.set_xlim(0, 1); bar.set_ylim(0, 1); bar.axis("off")
        bar.add_patch(Rectangle((0, 0), 1, 1, facecolor=RULE, edgecolor="none"))
        self.w_fill = bar.add_patch(Rectangle((0, 0), 0, 1, facecolor=ACCENT, edgecolor="none"))

        # task progress
        self._heading(0.285, "Task")
        self.task_rows = []
        for i, s in enumerate(task.SHELVES):
            y = 0.25 - i * 0.027
            f.patches.append(Rectangle((x0, y - 0.002), 0.008, 0.014, transform=f.transFigure,
                                       facecolor=BLOCK_COLOURS[i], edgecolor="none"))
            f.text(x0 + 0.014, y, f"Block {i + 1}  \u2192  Shelf {i + 1} ({s.height:.2f} m)",
                   fontsize=9)
            self.task_rows.append(f.text(x1, y, "", fontsize=9, ha="right"))

    # -- bottom plots -------------------------------------------------------------------
    def _build_plots(self):
        f = self.fig

        def style(ax, title):
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(labelsize=7.5, length=3)
            ax.grid(color=RULE, lw=0.6)
            ax.set_axisbelow(True)
            ax.set_title(title, fontsize=9.5, loc="left", pad=6, weight="semibold")
            ax.set_xlabel("time relative to now (s)", fontsize=8)
            ax.set_xlim(-20, 0)

        self.ax_q = f.add_axes([0.05, 0.075, 0.28, 0.16])
        style(self.ax_q, "Joint trajectories")
        self.ax_q.set_ylim(-3.2, 3.2)
        self.ax_q.set_ylabel("rad  /  m", fontsize=8)
        self.q_lines = [self.ax_q.plot([], [], color=c, lw=1.4, label=f"J{j + 1}")[0]
                        for j, c in enumerate(JOINT_COLOURS)]
        self.ax_q.legend(loc="lower right", ncol=5, fontsize=7, frameon=False,
                         handlelength=1.2, columnspacing=0.8, bbox_to_anchor=(1, 1.0))

        self.ax_w = f.add_axes([0.40, 0.075, 0.25, 0.16])
        style(self.ax_w, "Manipulability and clearance")
        self.ax_w.set_ylim(0, 100)
        self.ax_w.set_ylabel("manipulability (%)", fontsize=8)
        self.w_line = self.ax_w.plot([], [], color=ACCENT, lw=1.4)[0]
        self.ax_c = self.ax_w.twinx()
        self.ax_c.set_ylim(0, 600)
        self.ax_c.spines["top"].set_visible(False)
        self.ax_c.tick_params(labelsize=7.5, length=3)
        self.ax_c.set_ylabel("clearance (mm)", fontsize=8)
        self.c_line = self.ax_c.plot([], [], color=GOOD, lw=1.2, ls="--")[0]

    # -- per-frame update -------------------------------------------------------------
    def draw(self, fr, dt=None):
        q = fr.q
        T = robot.fk_all(q)
        P = np.array([t[:3, 3] for t in T])

        for k, line in enumerate(self.links):
            a, b = (np.zeros(3) if k == 0 else P[k]), P[k + 1]
            line.set_data_3d([a[0], b[0]], [a[1], b[1]], [a[2], b[2]])
        self.joints.set_data_3d(P[1:5, 0], P[1:5, 1], P[1:5, 2])

        tcp, R = P[-1], T[-1][:3, :3]
        across, along = R[:, 2], R[:, 0]
        gap = (task.BLOCK / 2 + 0.003) if fr.gripper_closed else 0.06
        for s, fl in zip((-1, 1), self.fingers):
            a = tcp + s * gap * across
            b = a + along * task.BLOCK
            fl.set_data_3d([a[0], b[0]], [a[1], b[1]], [a[2], b[2]])

        for j, line in enumerate(self.triads):
            if self.show_frames:
                seg = np.full((6, 3, 3), np.nan)              # start, end, gap
                seg[:, 0] = P[:6]
                seg[:, 1] = P[:6] + 0.07 * np.array([T[k][:3, j] for k in range(6)])
                seg = seg.reshape(-1, 3)
                line.set_data_3d(seg[:, 0], seg[:, 1], seg[:, 2])
            else:
                line.set_data_3d([], [], [])

        vecs, lens = robot.velocity_ellipsoid(q)
        s = 0.15 / max(lens.max(), 1e-9)
        t = np.linspace(0, 2 * np.pi, 48)
        if self.show_ellipsoid:
            rings = []
            for i, j in [(0, 1), (1, 2), (0, 2)]:
                rings.append(tcp[:, None] + s * (np.outer(vecs[:, i] * lens[i], np.cos(t))
                                                 + np.outer(vecs[:, j] * lens[j], np.sin(t))))
                rings.append(np.full((3, 1), np.nan))
            pts = np.hstack(rings)
            self.ellipse.set_data_3d(pts[0], pts[1], pts[2])
        else:
            self.ellipse.set_data_3d([], [], [])

        self.block_pos = np.array(fr.blocks, float)
        for p, poly in zip(fr.blocks, self.block_polys):
            poly.set_verts(box_faces(p[:2], p[2], task.BLOCK, task.BLOCK, task.BLOCK))

        self.trail.append(tcp.copy())
        self.trail = self.trail[-self.trail_max:]
        tr = np.array(self.trail)
        self.trail_line.set_data_3d(tr[:, 0], tr[:, 1], tr[:, 2])

        if fr.azim is not None:
            self.ax.view_init(elev=fr.elev, azim=fr.azim)

        cap = fr.caption
        self.caption.set_text(cap[:1].upper() + cap[1:] if cap else "")
        self.t += (1 / task.FPS) if dt is None else dt
        self.clock.set_text(f"t = {self.t:5.1f} s")

        # D-H table
        rows = robot.dh_table_rows(q)
        for (r, k), cell in zip(self.dh_var, self.dh_dyn):
            cell.set_text(str(rows[r][k]).strip())

        # joint gauges
        for j in range(5):
            lo, hi = robot.LIMITS[j]
            self.g_fill[j].set_xdata([0, (q[j] - lo) / (hi - lo)])
            self.g_val[j].set_text(f"{q[j]:.3f} m" if j == 1 else f"{np.degrees(q[j]):+.1f}\u00b0")

        # tool point, manipulability, clearance
        self.kv["Tool position"].set_text(f"x {tcp[0]:+.3f}   y {tcp[1]:+.3f}   z {tcp[2]:.3f} m")
        w = robot.manipulability(q) / robot.W_REF
        self.w_fill.set_width(min(w, 1.0))
        self.kv["Manipulability"].set_text(f"{w:.0%}")
        gap_m, what = task.clearance(q)
        self.kv["Min. clearance"].set_text(f"{gap_m * 1000:.0f} mm")
        self.kv["Min. clearance"].set_color(INK if gap_m > 0.03 else WARN)
        self.kv["Closest pair"].set_text(what)
        note = robot.singularity_note(q)
        if note:
            note = note.replace("theta4 ~ 0", "\u03b84 \u2248 0")
        self.kv["Status"].set_text(f"Near singularity: {note}" if note else "Well conditioned")
        self.kv["Status"].set_color(WARN if note else GOOD)

        # task progress
        for i, (p, txt) in enumerate(zip(fr.blocks, self.task_rows)):
            label, col = block_status(i, np.asarray(p), fr.holding)
            txt.set_text(label); txt.set_color(col)

        # time plots (last 20 s)
        self.history.append((self.t, q.copy(), w * 100, gap_m * 1000))
        while self.history[0][0] < self.t - 20.5:
            self.history.pop(0)
        tt = np.array([h[0] for h in self.history]) - self.t
        H = np.array([h[1] for h in self.history])
        for j, line in enumerate(self.q_lines):
            line.set_data(tt, H[:, j])
        self.w_line.set_data(tt, [h[2] for h in self.history])
        self.c_line.set_data(tt, [h[3] for h in self.history])

    # -- fast redraw for the interactive window (blitting) --------------------------
    # The static parts (axes, grid, shelves, labels, panels) are drawn once and cached
    # as a background image. Each frame only the screen areas that change are restored
    # from that image, redrawn and copied to the window: the box around the moving
    # robot every frame; the readouts and plots in four groups, one group per frame.
    TRAIL_INTERACTIVE = 45

    def scene_artists(self):
        return [*self.block_polys, self.trail_line, *self.links, self.joints, *self.fingers,
                *self.triads, self.ellipse]

    def text_groups(self):
        return [[*self.dh_dyn, self.clock],
                [*self.kv.values(), *self.task_rows, self.caption]]

    def dynamic_artists(self):
        return (self.scene_artists() + [a for g in self.text_groups() for a in g]
                + [*self.g_fill, *self.g_val, self.w_fill, *self.q_lines, self.w_line,
                   self.c_line])

    def enable_blit(self):
        self.bg = None
        self.trail_max = self.TRAIL_INTERACTIVE
        self.trail = self.trail[-self.trail_max:]
        self.tick_no = 0
        for a in self.dynamic_artists():
            a.set_animated(True)
        self.fig.canvas.mpl_connect("draw_event", self._on_full_draw)

    def _on_full_draw(self, _event):
        """After any full redraw (start-up, resize, rotating the view) re-cache."""
        canvas = self.fig.canvas
        self.bg = canvas.copy_from_bbox(self.fig.bbox)
        r = canvas.get_renderer()
        for a in self.dynamic_artists():
            if isinstance(a, Poly3DCollection):
                a.do_3d_projection()
            self.fig.draw_artist(a)
        self.text_state = {t: (t.get_text(), t.get_color(), t.get_window_extent(r))
                           for g in self.text_groups() for t in g}
        self.scene_box = None

    def _scene_points(self):
        """Screen-space bounding box of everything that moves in the 3D view."""
        pts = [ln.get_data_3d() for ln in self.scene_artists()
               if isinstance(ln, matplotlib.lines.Line2D)]
        xs = np.concatenate([np.asarray(p[0], float) for p in pts if len(p[0])])
        ys = np.concatenate([np.asarray(p[1], float) for p in pts if len(p[1])])
        zs = np.concatenate([np.asarray(p[2], float) for p in pts if len(p[2])])
        for p in self.block_pos:                     # corners of the blocks
            v = np.concatenate(box_faces(p[:2], p[2], task.BLOCK, task.BLOCK, task.BLOCK))
            xs, ys, zs = np.r_[xs, v[:, 0]], np.r_[ys, v[:, 1]], np.r_[zs, v[:, 2]]
        px, py, _ = proj3d.proj_transform(xs, ys, zs, self.ax.M)
        d = self.ax.transData.transform(np.c_[px, py])
        return Bbox([np.nanmin(d, axis=0), np.nanmax(d, axis=0)])

    def _restore(self, box):
        x0, y0, x1, y1 = (int(np.floor(box.x0)), int(np.floor(box.y0)),
                          int(np.ceil(box.x1)), int(np.ceil(box.y1)))
        box = Bbox([[x0, y0], [x1, y1]])
        # The Agg pixel buffer counts y from the top, display coordinates from the
        # bottom; xy is the origin of the saved full-window image, i.e. (0, 0).
        h = int(round(self.fig.bbox.height))
        self.fig.canvas.restore_region(self.bg, bbox=(x0, h - y1, x1, h - y0), xy=(0, 0))
        return box

    def blit(self, all_text=False):
        canvas = self.fig.canvas
        if self.bg is None:
            canvas.draw()
            return
        dirty = []

        # 1. moving robot: union of this frame's box and last frame's box
        box = self._scene_points().padded(36)
        both = Bbox.union([box, self.scene_box]) if self.scene_box is not None else box
        self.scene_box = box
        both = Bbox.intersection(both, self.ax.bbox)
        if both is not None:
            both = self._restore(both)
            for a in self.scene_artists():
                if isinstance(a, Poly3DCollection):
                    a.do_3d_projection()
                a.set_clip_box(both)          # never paint outside the restored area
                self.fig.draw_artist(a)
                a.set_clip_box(self.ax.bbox)
            dirty.append(both)

        # 2. readouts and plots, one group per frame (each refreshes several times a second)
        g = self.tick_no % 4
        self.tick_no += 1
        r = canvas.get_renderer()
        if all_text or g == 0:
            for t in self.text_groups()[0]:
                dirty += self._blit_text(t, r)
        if all_text or g == 3:
            for axp, arts in ((self.ax_q, self.q_lines), (self.ax_w, [self.w_line, self.c_line])):
                b = self._restore(axp.bbox.padded(2))
                for a in arts:
                    self.fig.draw_artist(a)
                dirty.append(b)
        if all_text or g == 1:
            b = self._restore(self.gauge_ax.bbox.padded(2))
            for a in [*self.g_fill, *self.g_val]:
                self.fig.draw_artist(a)
            dirty.append(b)
        if all_text or g == 2:
            for t in self.text_groups()[1]:
                dirty += self._blit_text(t, r)
            b = self._restore(self.w_fill.axes.bbox.padded(1))
            self.fig.draw_artist(self.w_fill)
            dirty.append(b)

        for b in dirty:
            canvas.blit(b)

    def _blit_text(self, t, r):
        old_s, old_c, old_box = self.text_state[t]
        if (t.get_text(), t.get_color()) == (old_s, old_c):
            return []
        new_box = t.get_window_extent(r)
        box = self._restore(Bbox.union([old_box, new_box]).padded(4))
        self.fig.draw_artist(t)
        self.text_state[t] = (t.get_text(), t.get_color(), new_box)
        return [box]

# ----------------------------------------------------------------------------
# Interactive application
# ----------------------------------------------------------------------------
class App:
    def __init__(self):
        self.view = RobotView(interactive=True)
        self._remove_pan_tool()
        self.queue = []
        self.current = task.Frame(robot.HOME.copy(), task.initial_blocks(), "Home - choose a command")
        self.view.draw(self.current)
        self.view.enable_blit()
        self.dirty = True
        self.last = None

        fig = self.view.fig
        x0 = RobotView.SIDE_X + RobotView.PAD
        w = 1 - RobotView.PAD - x0
        self.view._heading(0.16, "Controls")
        self.buttons = []
        for n, rect in zip(BUTTONS, button_rects(x0, w)):
            bax = fig.add_axes(list(rect))
            primary = n == "Run full task"
            b = Button(bax, n, color=ACCENT if primary else "white",
                       hovercolor="#1a5fcc" if primary else "#e9eef4")
            b.label.set_color("white" if primary else INK)
            b.label.set_fontsize(9)
            for sp in bax.spines.values():
                sp.set_color(ACCENT if primary else "#c3cad3")
            b.on_clicked(lambda _e, n=n: self.on_button(n))
            self.buttons.append(b)

        self.checks = []
        for k, lab in enumerate(["D-H frames", "Velocity ellipsoid"]):
            cax = fig.add_axes([x0 + k * w / 2, 0.012, w / 2, 0.035])
            cax.set_facecolor(PANEL)
            for sp in cax.spines.values():
                sp.set_visible(False)
            cb = CheckButtons(cax, [lab], [True])
            for lbl in cb.labels:
                lbl.set_color(INK); lbl.set_fontsize(9)
            cb.on_clicked(self.toggle)
            self.checks.append(cb)

        # a plain timer instead of FuncAnimation, which would force a full redraw
        # short gap between redraws; tick() keeps the motion in real time
        self.timer = fig.canvas.new_timer(interval=8)
        self.timer.add_callback(self.tick)
        self.timer.start()
        fig.canvas.mpl_connect("close_event", lambda _e: self.timer.stop())

        # Fixed camera: rotating, panning or zooming the 3D view with the mouse would
        # force slow full redraws.
        self.view.ax.mouse_init(rotate_btn=[], pan_btn=[], zoom_btn=[])

    def _remove_pan_tool(self):
        """Hide only the toolbar's Pan button (dragging the work cell is slow)."""
        tb = getattr(self.view.fig.canvas.manager, "toolbar", None)
        if tb is None:
            return
        buttons = getattr(tb, "_buttons", {})          # Tk toolbar
        if "Pan" in buttons:
            buttons["Pan"].pack_forget()
        actions = getattr(tb, "_actions", {})          # Qt toolbar
        if "pan" in actions:
            actions["pan"].setVisible(False)

    def on_button(self, name):
        self.dirty = True
        if name == "Run full task":
            lead = task.Planner(q=self.current.q.copy(), blocks=task.initial_blocks())
            lead.move_joint(robot.HOME, 1.5, "Returning home before the task")
            self.queue = lead.frames + task.plan_full_task()
        elif name == "Reset":
            self.queue = []
            self.view.trail.clear()
            self.current = task.Frame(robot.HOME.copy(), task.initial_blocks(), "Reset")
        else:
            try:
                self.queue = task.plan_reach(name, self.current.q, self.current.blocks)
            except robot.IKError as e:
                self.current.caption = f"IK failed: {e}"

    def toggle(self, label):
        self.dirty = True
        if label == "D-H frames":
            self.view.show_frames = not self.view.show_frames
        else:
            self.view.show_ellipsoid = not self.view.show_ellipsoid

    def tick(self):
        now = time.perf_counter()
        dt = 1 / task.FPS if self.last is None else now - self.last
        self.last = now
        if self.queue:
            # keep real time: if a frame ran late, skip ahead instead of slowing down
            n = min(len(self.queue), max(1, round(dt * task.FPS)))
            self.current = self.queue[n - 1]
            del self.queue[:n]
            self.view.draw(self.current, dt=n / task.FPS)
        elif self.dirty:
            self.view.draw(self.current, dt=0)
        else:
            return                      # idle: nothing to redraw
        self.dirty = False
        self.view.blit(all_text=not self.queue)   # final frame: refresh every readout


def main():
    app = App()  # noqa: F841  (keep a reference so the animation runs)
    plt.show()


if __name__ == "__main__":
    sys.exit(main())
