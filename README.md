# PDE4431 Coursework 2 – Industrial Manipulator Kinematics Modelling

**Video demonstration:** [YouTube – R-P-R-R-R manipulator pick-and-place simulation](https://youtu.be/REPLACE_WITH_VIDEO_ID)

A 5-DOF industrial "column" manipulator, modelled with Denavit–Hartenberg parameters and simulated in Python. It picks up three blocks from the floor and places each one on a different shelf. The shelves are at 0.35 m, 0.75 m and 1.15 m, spread around the robot. The simulation is an animated 3D stick-figure model built with matplotlib, with live readouts of the D-H parameters, joint positions, manipulability and clearance. It uses closed-form inverse kinematics for every target, a Jacobian-based singularity monitor, and an arm-to-shelf collision clearance check.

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
| Block 2 (blue) on the floor  | (0.48, −0.58) | 0 |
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

## 5. Jacobian, manipulability and singularities

The program builds the **geometric Jacobian** (6 × 5) from the D-H frames. For a revolute joint i, its column is `[z(i−1) × (o_tool − o(i−1)); z(i−1)]`. For the prismatic joint it is `[z(i−1); 0]`. The Jacobian maps joint speeds to the speed of the tool.

* The task uses 4 values (tool position plus tool pitch), so the **task Jacobian** is 4 × 5. Its rank shows whether the arm can still move the tool in every direction it needs.
* **Manipulability** `w = √det(J Jᵀ)` (Yoshikawa) measures how far the arm is from a singularity. It is shown as a live gauge and a time plot, as a percentage of the largest value found over the workspace.
* The program detects two singularities of this arm and names them on screen:
  * **Elbow straight** (θ4 ≈ 0): the shoulder, elbow and wrist are in line, so the tool cannot move along the arm.
  * **Wrist over the waist axis**: the waist rotation no longer moves the tool.
* The **velocity ellipsoid** (from the eigenvectors and eigenvalues of `Jv Jvᵀ`) is drawn around the gripper. It shows the directions in which the tool can move easily, and it flattens as the arm nears a singularity.
* The video drives the arm towards the straight-elbow singularity, where w drops to about 5% and the warning appears. During the real task w stays between 48% and 66%, so the planned motion is always well conditioned.

## 6. Collision clearance

On every frame the program measures the smallest gap between the arm and the work cell. The upper arm, forearm and wrist are treated as 50 mm diameter capsules. The shelf boards are treated as cylinders, the shelf columns as thin rods, and the floor as a plane.

* The panel shows the gap in millimetres and names the closest pair (for example "wrist/tool – Shelf 3 board"). It turns orange if the gap falls below 30 mm. A time plot tracks it alongside the manipulability.
* Over the whole task the smallest gap is **35 mm**. That happens while a block is being lowered onto a shelf, where the block itself sits between the tool and the board. The arm never touches a shelf or the floor.

## 7. Running the code

Requires Python 3.9+.

```bash
pip install -r requirements.txt

python simulator.py                           # interactive 3D simulator
```

The window shows the 3D work cell on the left, with x, y, z axes in metres. Each shelf's rim matches the colour of the block that goes on it. Two time plots underneath show the last 20 seconds. The sidebar on the right holds the live readouts and the controls.

**Interactive simulator controls**

* `Home`, `Floor`, `Shelf 1`, `Shelf 2`, `Shelf 3` – the robot moves to that required position, using the IK solution for it.
* `Run full task` – animates the complete pick-and-place of all three blocks.
* `Reset` – puts the blocks back on the floor.
* `D-H frames` and `Velocity ellipsoid` checkboxes – show or hide those overlays.
* Sidebar readouts:
  * the live D-H table;
  * each joint's position within its limits;
  * the tool position, manipulability, minimum clearance and closest pair, and a singularity status line;
  * a task list showing whether each block is on the floor, in the gripper or placed.
* The camera is fixed at one viewing angle and the toolbar has no Pan tool. Moving the view would force a full redraw of the window, which is slow; keeping it fixed lets the animation redraw only the parts that change, so it runs smoothly.

## 8. Features beyond the brief

* Closed-form inverse kinematics, with the redundant prismatic joint resolved automatically
* Geometric Jacobian, manipulability gauge, singularity detection and the velocity ellipsoid
* Arm-to-shelf collision clearance checked on every frame
* Straight-line Cartesian approach and retreat, with IK solved every frame
* Quintic trajectory profiles, with live plots of the joints, manipulability and clearance
* Joint-limit checking on every IK solution

## 9. Files

| File | Contents |
|---|---|
| `robot.py` | D-H table, forward and inverse kinematics, Jacobian, manipulability, trajectory functions |
| `task.py` | Work cell layout (blocks and shelves), collision clearance, and the motion plans |
| `simulator.py` | 3D visualisation and button GUI |
