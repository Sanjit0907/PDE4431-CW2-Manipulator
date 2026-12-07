"""
simulator.py - 3D animated simulation of the R-P-R-R-R manipulator.

Interactive mode (default):
    python simulator.py
        Buttons: Home | Floor | Shelf 1 | Shelf 2 | Shelf 3 | Run full task | Reset
        Checkbox: show the D-H coordinate frames of every link.

Export mode (renders the ~3 minute demonstration to MP4):
    python simulator.py --export demo.mp4 [--seconds 180] [--fps 30]
"""

import argparse
import sys

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.widgets import Button, CheckButtons
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import robot
import task

# ----------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------
LINK_STYLE = [  # (colour, line width) for links 1..5
    ("#4a4e69", 16),   # waist pedestal
    ("#f28f3b", 9),    # prismatic mast
    ("#22577a", 8),    # upper arm
    ("#38a3a5", 7),    # forearm
    ("#57cc99", 5),    # wrist / tool
]


def box_faces(centre_xy, z0, sx, sy, sz):
    """6 faces of an axis-aligned box whose bottom centre is at (x, y, z0)."""
    x, y = centre_xy
    X = [x - sx / 2, x + sx / 2]
    Y = [y - sy / 2, y + sy / 2]
    Z = [z0, z0 + sz]
    v = np.array([[X[i], Y[j], Z[k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    idx = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    return [v[f] for f in idx]


class RobotView:
    """Owns the figure and all artists; draw(frame) updates them in place."""

    def __init__(self, interactive=True):
        self.fig = plt.figure(figsize=(16, 9), facecolor="white")
        self.fig.canvas.manager.set_window_title("PDE4431 CW2 - R-P-R-R-R manipulator")
        self.ax = self.fig.add_axes([0.0, 0.08 if interactive else 0.0, 0.64, 0.86],
                                    projection="3d")
        self.show_frames = True
        self.trail = []
        self._build_scene()
        self._build_robot()
        self._build_panel()

    # -- static scene --------------------------------------------------------
    def _build_scene(self):
        ax = self.ax
        ax.set_xlim(-0.9, 0.9); ax.set_ylim(-0.9, 0.9); ax.set_zlim(0, 1.5)
        ax.set_box_aspect((1.8, 1.8, 1.5))
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
        ax.view_init(elev=22, azim=-60)
        ax.xaxis.pane.set_facecolor((0.95, 0.95, 0.97))
        ax.yaxis.pane.set_facecolor((0.95, 0.95, 0.97))
        ax.zaxis.pane.set_facecolor((0.90, 0.92, 0.95))

        # floor
        g = np.linspace(-0.9, 0.9, 10)
        for v in g:
            ax.plot([v, v], [-0.9, 0.9], [0, 0], color="#d0d4dc", lw=0.6)
            ax.plot([-0.9, 0.9], [v, v], [0, 0], color="#d0d4dc", lw=0.6)

        # shelves: board + four posts
        for i, s in enumerate(task.SHELVES):
            board = Poly3DCollection(
                box_faces(s.centre, s.height - task.SHELF_THICK, task.SHELF_SIZE,
                          task.SHELF_SIZE, task.SHELF_THICK),
                facecolor="#c9a66b", edgecolor="#7a5c2e", linewidths=0.6, alpha=0.9)
            ax.add_collection3d(board)
            h = task.SHELF_SIZE / 2 - 0.01
            for dx in (-h, h):
                for dy in (-h, h):
                    ax.plot([s.centre[0] + dx] * 2, [s.centre[1] + dy] * 2,
                            [0, s.height - task.SHELF_THICK], color="#7a5c2e", lw=1.5)
            ax.text(s.centre[0], s.centre[1], s.height + 0.16,
                    f"{s.name}\nz = {s.height:.2f} m", ha="center", fontsize=8,
                    color="#5a3d12")
            # target marker
            ax.plot([s.centre[0]], [s.centre[1]], [s.height + 0.002], "x",
                    color=task.BLOCK_COLOURS[i], ms=9, mew=2)

        # floor start markers
        for i, (x, y) in enumerate(task.FLOOR_BLOCKS):
            ax.plot([x], [y], [0.001], "o", mfc="none", mec=task.BLOCK_COLOURS[i], ms=14, mew=1.5)

        # world frame
        for vec, c in zip(np.eye(3), ("r", "g", "b")):
            ax.plot([0, 0.2 * vec[0]], [0, 0.2 * vec[1]], [0, 0.2 * vec[2]], color=c, lw=2)
        ax.text(0.22, 0, 0, "x0", color="r", fontsize=8)
        ax.text(0, 0.22, 0, "y0", color="g", fontsize=8)

    # -- robot artists ---------------------------------------------------------
    def _build_robot(self):
        ax = self.ax
        self.links = [ax.plot([], [], [], color=c, lw=w, solid_capstyle="round")[0]
                      for c, w in LINK_STYLE]
        self.joints = ax.plot([], [], [], "o", color="#222222", ms=8, zorder=10)[0]
        self.fingers = [ax.plot([], [], [], color="#333333", lw=3)[0] for _ in range(2)]
        self.triads = [[ax.plot([], [], [], color=c, lw=1.4)[0] for c in ("r", "g", "b")]
                       for _ in range(6)]
        self.trail_line = ax.plot([], [], [], "--", color="#8338ec", lw=1.2, alpha=0.8)[0]
        self.block_polys = []
        for c in task.BLOCK_COLOURS:
            p = Poly3DCollection(box_faces((0, 0), 0, task.BLOCK, task.BLOCK, task.BLOCK),
                                 facecolor=c, edgecolor="#333333", linewidths=0.5)
            ax.add_collection3d(p)
            self.block_polys.append(p)
        self.caption = self.ax.text2D(0.02, 0.97, "", transform=self.ax.transAxes,
                                      fontsize=13, weight="bold", color="#14213d")

    # -- right-hand information panel -----------------------------------------
    def _build_panel(self):
        f = self.fig
        f.text(0.66, 0.95, "PDE4431 CW2 - Manipulator Kinematics",
               fontsize=14, weight="bold", color="#14213d")
        f.text(0.66, 0.92, "5-DOF  R-P-R-R-R column robot  (standard D-H)",
               fontsize=11, color="#444444")

        f.text(0.66, 0.87, "D-H parameters", fontsize=11, weight="bold")
        header = f"{'i':>2} {'type':>4} {'theta(deg)':>11} {'d (m)':>8} {'a (m)':>6} {'alpha':>6}"
        f.text(0.66, 0.845, header, family="monospace", fontsize=9.5)
        self.dh_text = f.text(0.66, 0.735, "", family="monospace", fontsize=9.5,
                              va="bottom")

        f.text(0.66, 0.69, "Joint variables", fontsize=11, weight="bold")
        self.joint_text = f.text(0.66, 0.575, "", family="monospace", fontsize=9.5,
                                 va="bottom")
        f.text(0.66, 0.535, "Tool centre point (FK)", fontsize=11, weight="bold")
        self.tcp_text = f.text(0.66, 0.48, "", family="monospace", fontsize=9.5,
                               va="bottom")

        # joint history plot
        self.hist_ax = f.add_axes([0.685, 0.17, 0.29, 0.25])
        self.hist_ax.set_title("Joint trajectories (quintic profiles)", fontsize=10)
        self.hist_ax.set_xlabel("time (s)", fontsize=8)
        self.hist_ax.tick_params(labelsize=7)
        self.hist_ax.set_ylim(-3.2, 3.2)
        self.hist_ax.grid(alpha=0.3)
        names = ["th1 (rad)", "d2 (m)", "th3 (rad)", "th4 (rad)", "th5 (rad)"]
        self.hist_lines = [self.hist_ax.plot([], [], color=c, lw=1.3, label=n)[0]
                           for (c, _), n in zip(LINK_STYLE, names)]
        self.hist_ax.legend(fontsize=7, loc="upper left", ncol=3)
        self.history = []

    # -- per-frame update -------------------------------------------------------
    def draw(self, fr):
        T = robot.fk_all(fr.q)
        P = np.array([t[:3, 3] for t in T])           # origins of frames 0..5

        for k, line in enumerate(self.links):
            a, b = P[k], P[k + 1]
            if k == 0:                                # pedestal from the floor
                a = np.array([0, 0, 0])
            line.set_data_3d([a[0], b[0]], [a[1], b[1]], [a[2], b[2]])
        self.joints.set_data_3d(P[1:5, 0], P[1:5, 1], P[1:5, 2])

        # simple two-finger gripper hanging from the TCP
        tcp, R = P[-1], T[-1][:3, :3]
        across = R[:, 2]                              # z5 is horizontal, across the jaw
        along = R[:, 0]                               # x5 points along the tool (down)
        gap = (task.BLOCK / 2 + 0.003) if fr.gripper_closed else 0.06
        for s, fl in zip((-1, 1), self.fingers):
            a = tcp + s * gap * across
            b = a + along * task.BLOCK
            fl.set_data_3d([a[0], b[0]], [a[1], b[1]], [a[2], b[2]])

        # D-H frames
        for k, triad in enumerate(self.triads):
            for j, line in enumerate(triad):
                if self.show_frames:
                    o = P[k]; e = o + 0.09 * T[k][:3, j]
                    line.set_data_3d([o[0], e[0]], [o[1], e[1]], [o[2], e[2]])
                else:
                    line.set_data_3d([], [], [])

        # blocks
        for p, poly in zip(fr.blocks, self.block_polys):
            poly.set_verts(box_faces(p[:2], p[2], task.BLOCK, task.BLOCK, task.BLOCK))

        # trail of the tool
        self.trail.append(tcp.copy())
        self.trail = self.trail[-400:]
        tr = np.array(self.trail)
        self.trail_line.set_data_3d(tr[:, 0], tr[:, 1], tr[:, 2])

        if fr.azim is not None:
            self.ax.view_init(elev=fr.elev, azim=fr.azim)

        # text panel
        self.caption.set_text(fr.caption)
        self.dh_text.set_text("\n".join(
            f"{i:>2} {t:>4} {th:>11} {d:>8} {a:>6} {al:>6}"
            for i, t, th, d, a, al in robot.dh_table_rows(fr.q)))
        q = fr.q
        self.joint_text.set_text(
            f"theta1 waist    {np.degrees(q[0]):8.1f} deg\n"
            f"d2     lift     {q[1]:8.3f} m   (prismatic)\n"
            f"theta3 shoulder {np.degrees(q[2]):8.1f} deg\n"
            f"theta4 elbow    {np.degrees(q[3]):8.1f} deg\n"
            f"theta5 wrist    {np.degrees(q[4]):8.1f} deg")
        self.tcp_text.set_text(
            f"x = {tcp[0]:6.3f} m   y = {tcp[1]:6.3f} m   z = {tcp[2]:6.3f} m\n"
            f"tool pitch = {np.degrees(robot.tool_pitch(q)):6.1f} deg (down = -90)")

        self.history.append(q.copy())
        self.history = self.history[-task.FPS * 20:]
        h = np.array(self.history)
        t = np.arange(len(h)) / task.FPS
        for j, line in enumerate(self.hist_lines):
            line.set_data(t, h[:, j])
        self.hist_ax.set_xlim(0, max(5, t[-1]))


# ----------------------------------------------------------------------------
# Interactive application
# ----------------------------------------------------------------------------
class App:
    def __init__(self):
        self.view = RobotView(interactive=True)
        self.queue = []
        self.current = task.Frame(robot.HOME.copy(), task.initial_blocks(), "HOME - click a button")
        self.view.draw(self.current)

        names = ["Home", "Floor", "Shelf 1", "Shelf 2", "Shelf 3", "Run full task", "Reset"]
        self.buttons = []
        for k, n in enumerate(names):
            bax = self.view.fig.add_axes([0.02 + k * 0.088, 0.015, 0.082, 0.05])
            b = Button(bax, n, color="#e9ecef", hovercolor="#ffd166")
            b.on_clicked(lambda _e, n=n: self.on_button(n))
            self.buttons.append(b)
        cax = self.view.fig.add_axes([0.66, 0.02, 0.15, 0.06])
        self.check = CheckButtons(cax, ["Show D-H frames"], [True])
        self.check.on_clicked(self.toggle_frames)

        self.anim = FuncAnimation(self.view.fig, self.tick, interval=1000 / task.FPS,
                                  cache_frame_data=False)

    def on_button(self, name):
        if name == "Run full task":
            frames = task.plan_full_task()
            # start from wherever the robot is now
            lead = task.Planner(q=self.current.q.copy(), blocks=task.initial_blocks())
            lead.move_joint(robot.HOME, 1.5, "Returning HOME before the task")
            self.queue = lead.frames + frames
        elif name == "Reset":
            self.queue = []
            self.view.trail.clear()
            self.current = task.Frame(robot.HOME.copy(), task.initial_blocks(), "Reset")
        else:
            try:
                self.queue = task.plan_reach(name, self.current.q, self.current.blocks)
            except robot.IKError as e:
                self.current.caption = f"IK failed: {e}"

    def toggle_frames(self, _label):
        self.view.show_frames = not self.view.show_frames

    def tick(self, _i):
        if self.queue:
            self.current = self.queue.pop(0)
        self.view.draw(self.current)
        return []


# ----------------------------------------------------------------------------
# MP4 export
# ----------------------------------------------------------------------------
def export(path, seconds, fps):
    import imageio_ffmpeg
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    task.FPS = fps
    frames = task.plan_video(seconds)
    view = RobotView(interactive=False)
    writer = FFMpegWriter(fps=fps, bitrate=6000, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p"])
    n = len(frames)
    print(f"Rendering {n} frames ({n / fps:.1f} s) to {path} ...")
    with writer.saving(view.fig, path, dpi=120):
        for k, fr in enumerate(frames):
            view.draw(fr)
            writer.grab_frame()
            if k % (fps * 10) == 0:
                print(f"  {k / fps:6.1f} s / {n / fps:.1f} s", flush=True)
    print("Done.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", metavar="FILE.mp4", help="render the demo video instead of opening the GUI")
    ap.add_argument("--seconds", type=float, default=180, help="target video length (default 180)")
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args(argv)

    if args.export:
        matplotlib.use("Agg")
        export(args.export, args.seconds, args.fps)
    else:
        app = App()  # noqa: F841  (keep a reference so the animation runs)
        plt.show()


if __name__ == "__main__":
    sys.exit(main())
