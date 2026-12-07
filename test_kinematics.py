"""
test_kinematics.py - checks that the model is self-consistent.

Run:  python test_kinematics.py
"""
import numpy as np

import robot
import task


def check(cond, msg):
    print(("PASS  " if cond else "FAIL  ") + msg)
    assert cond, msg


def main():
    # 1) Forward kinematics at the zero pose matches the hand calculation
    q0 = np.zeros(5)
    p = robot.tool_position(q0)
    expected = np.array([robot.L_UPPER + robot.L_FORE + robot.L_TOOL, 0, robot.BASE_HEIGHT])
    check(np.allclose(p, expected), f"FK zero pose = {np.round(p, 3)}")

    # 2) The prismatic joint moves the tool straight up by exactly d2
    q = q0.copy(); q[1] = 0.5
    check(np.allclose(robot.tool_position(q) - p, [0, 0, 0.5]), "prismatic joint lifts the tool by d2")

    # 3) IK -> FK round trip for every required position, tool pointing down
    named = {"Floor block %d" % (i + 1): task.pick_point(i) for i in range(3)}
    named.update({task.SHELVES[i].name: task.place_point(i) for i in range(3)})
    for name, target in named.items():
        for tgt in (target, task.above(target)):
            q = robot.ik(tgt)
            err = np.linalg.norm(robot.tool_position(q) - tgt)
            down = np.isclose(robot.tool_pitch(q), -np.pi / 2)
            check(err < 1e-9 and down and robot.within_limits(q),
                  f"{name:16s} target {np.round(tgt, 3)} err={err:.1e} "
                  f"q=[{', '.join(f'{v:6.2f}' for v in q)}]")

    # 4) Random reachable points round-trip
    rng = np.random.default_rng(0)
    ok = 0
    for _ in range(500):
        qr = rng.uniform(robot.LIMITS[:, 0], robot.LIMITS[:, 1])
        qr[4] = -np.pi / 2 - qr[2] - qr[3]
        if not robot.within_limits(qr):
            continue
        tgt = robot.tool_position(qr)
        try:
            q = robot.ik(tgt)
        except robot.IKError:
            continue
        ok += np.linalg.norm(robot.tool_position(q) - tgt) < 1e-9
    check(ok > 100, f"{ok} random targets solved exactly by IK")

    # 5) Every frame of the full task respects the joint limits and the
    #    tool never goes below the floor
    frames = task.plan_full_task()
    lim = all(robot.within_limits(f.q) for f in frames)
    zmin = min(robot.tool_position(f.q)[2] for f in frames)
    check(lim, f"all {len(frames)} task frames within joint limits")
    check(zmin > 0.0, f"lowest tool height during task = {zmin:.3f} m")

    # 6) Blocks finish on their shelves
    final = frames[-1].blocks
    for i, s in enumerate(task.SHELVES):
        good = np.allclose(final[i], [*s.centre, s.height], atol=1e-6)
        check(good, f"block {i + 1} ends on {s.name} at {np.round(final[i], 3)}")

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
