# PDE4431 Coursework 2 – Industrial Manipulator Kinematics Modelling

**Video demonstration:** [YouTube – R-P-R-R-R manipulator pick-and-place simulation](https://youtu.be/REPLACE_WITH_VIDEO_ID)

A 5-DOF industrial "column" manipulator, modelled with Denavit–Hartenberg parameters and simulated in Python. It picks up three blocks from the floor and places each one on a different shelf. The shelves are at 0.35 m, 0.75 m and 1.15 m, spread around the robot. The simulation is a 3D stick-figure model with animated trajectories. Analytic inverse kinematics is used for every target, and the whole sequence can be exported to MP4.

![simulation screenshot](docs/screenshot.png)

---

## 1. Robot design

| Joint | Name     | Type          | Purpose |
|------:|----------|---------------|---------|
| 1 | Waist    | Revolute (R)  | Turns the arm to face the floor block or shelf |
| 2 | Lift     | **Prismatic (P)** | Slides the shoulder up and down a vertical mast (0 – 0.80 m stroke) |
| 3 | Shoulder | Revolute (R)  | Pitch of the upper arm |
| 4 | Elbow    | Revolute (R)  | Pitch of the forearm |
| 5 | Wrist    | Revolute (R)  | Pitch of the tool, so it always points straight down to grip |

The layout is similar to a column-and-boom palletising robot. The prismatic lift lets a short arm work at floor level and at the top shelf (1.15 m) without very long links. The links are 0.50 m, 0.45 m and 0.15 m long. All joint axes from the shoulder onward are parallel, so the arm moves in one vertical plane that the waist rotates.

### Coordinate frames

* The base frame {0} is on the floor at the centre of the robot pedestal. **z0 points up** and x0 points forward. The floor is the plane z = 0.
* Frame {1} is at the top of the 0.30 m pedestal (the waist bearing).
* Frame {2} is at the shoulder. Its z-axis has been turned horizontal (α2 = 90°) so that the pitch joints rotate in the vertical plane.
* Frames {3}–{5} sit at the elbow, the wrist and the tool centre point (TCP). x5 points along the tool.

### Denavit–Hartenberg parameters (standard convention)

`T(i-1 → i) = Rz(θi) · Tz(di) · Tx(ai) · Rx(αi)`

| i | Joint type | θi (deg) | di (m) | ai (m) | αi (deg) | Limits |
|--:|:---:|:---:|:---:|:---:|:---:|:---|
| 1 | R | **θ1** | 0.30 | 0    | 0  | ±170° |
| 2 | P | 0      | **d2** | 0  | 90 | 0 – 0.80 m |
| 3 | R | **θ3** | 0    | 0.50 | 0  | −100° … +110° |
| 4 | R | **θ4** | 0    | 0.45 | 0  | ±160° |
| 5 | R | **θ5** | 0    | 0.15 | 0  | ±150° |

Bold entries are the joint variables. Home pose: q = [0°, 0.40 m, 60°, −110°, −40°].

## 2. Work cell

| Item | Position (x, y) m | Height (m) |
|---|---|---|
| Block 1 (red) on the floor   | (0.72, −0.28) | 0 |
| Block 2 (teal) on the floor  | (0.48, −0.58) | 0 |
| Block 3 (yellow) on the floor | (0.12, −0.74) | 0 |
| Shelf 1 – low  | (0.66, 0.36)  | 0.35 |
| Shelf 2 – mid  | (0.10, 0.76)  | 0.75 |
| Shelf 3 – high | (−0.58, 0.42) | 1.15 |

Each block is a 60 mm cube. The TCP grips the top face of the block.

## 3. Kinematics

**Forward kinematics** – the program multiplies the five D-H link transforms to get every frame origin, then draws the links between them.

**Inverse kinematics (closed form)** – each target is solved analytically:

1. Waist: `θ1 = atan2(y, x)`, and the distance from the base axis is `r = √(x² + y²)`.
2. Wrist centre: step back from the TCP along the tool axis. With the tool pointing down (pitch φ = −90°) this gives `r_w = r`, `z_w = z + a5`.
3. **Redundancy resolution (prismatic joint):** the task only needs 4 values (x, y, z and tool pitch), but the robot has 5 joints. The extra freedom is used to place the shoulder 0.15 m above the wrist: `d2 = clip(z_w + 0.15 − d1, 0, 0.8)`. This keeps the elbow high and clear of the shelves and the floor.
4. Two-link planar solution, elbow up:
   `cos θ4 = (r_w² + Δz² − a3² − a4²) / (2·a3·a4)`, `θ4 = atan2(−√(1−cos²θ4), cos θ4)`,
   `θ3 = atan2(Δz, r_w) − atan2(a4 sin θ4, a3 + a4 cos θ4)`, where `Δz = z_w − (d1 + d2)`.
5. Wrist: `θ5 = φ − θ3 − θ4`, which keeps the tool vertical.

If a target is out of reach or breaks a joint limit, the solver raises an error instead of returning a bad pose.

## 4. Trajectories

* **Joint-space moves** (transfers between floor and shelves) use a **quintic polynomial** time profile, `s(τ) = 10τ³ − 15τ⁴ + 6τ⁵`. Velocity and acceleration are zero at both ends of each move.
* **Cartesian straight-line moves** (the final approach to a block or shelf and the retreat from it) solve the IK at every frame, so the gripper goes straight down and straight up.
* Each block's cycle is: move above the block → descend → grip → lift → move above the shelf → lower → release → retreat.

## 5. Running the code

Requires Python 3.9+.

```bash
pip install -r requirements.txt

python test_kinematics.py                     # FK/IK self-checks
python simulator.py                           # interactive 3D simulator
python simulator.py --export demo.mp4         # render the 3-minute demo to MP4
```

**Interactive simulator controls**

* `Home`, `Floor`, `Shelf 1`, `Shelf 2`, `Shelf 3` – the robot moves to that required position, using the IK solution for it.
* `Run full task` – animates the complete pick-and-place of all three blocks.
* `Reset` – puts the blocks back on the floor.
* `Show D-H frames` – shows or hides the coordinate frame of every link.
* The side panel shows the live D-H table, the joint values, the TCP position from forward kinematics, and a plot of the joint trajectories.

## 6. Features beyond the brief

* Closed-form inverse kinematics, with the redundant prismatic joint resolved automatically
* Straight-line Cartesian approach and retreat, with IK solved every frame
* Quintic trajectory profiles and a live joint-trajectory plot
* Joint-limit checking on every IK solution
* Automated tests (`test_kinematics.py`): an FK hand check, the prismatic stroke, IK→FK round trips for every target and for 300+ random poses, joint limits over the whole task, and the final block positions
* One-command MP4 export of the full demonstration, using an ffmpeg pipeline (`imageio-ffmpeg`)

## 7. Files

| File | Contents |
|---|---|
| `robot.py` | D-H table, forward kinematics, inverse kinematics, trajectory functions |
| `task.py` | Work cell layout (blocks and shelves) and the pick-and-place motion plan |
| `simulator.py` | 3D visualisation, button GUI and MP4 exporter |
| `test_kinematics.py` | Kinematics verification |
