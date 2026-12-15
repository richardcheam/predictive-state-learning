"""Public pose, target, private belief, own command history only."""

import numpy as np
from physics import World, wrapped_angle_error
from pymunk import Vec2d
from math import pi


def candidates(x, g, rng, warm):
    c, s = np.cos(x[4]), np.sin(x[4])
    rot = np.array([[c, s], [-s, c]])
    d = g[2:4] - x[2:4]
    u = d / max(np.linalg.norm(d), 1)
    approach = x[2:4] + [0, 45] @ rot - 80 * u
    turn = np.sign(wrapped_angle_error(g[4], x[4]))
    targets = [[g[:2]] * 10, [approach] * 4 + [approach + 120 * u] * 4 + [g[:2]] * 2]
    for point, axis in [
        ([-52, 15], [0, -turn]),
        ([52, 15], [0, turn]),
        ([0, 105], [-turn, 0]),
        ([0, 15], [0, 1]),
        ([0, 100], [0, -1]),
    ]:
        p = x[2:4] + point @ rot
        for v in [np.array(axis) @ rot, u]:
            targets.append([p - 38 * v] * 3 + [p + 65 * v] * 4 + [g[:2]] * 3)
    # Open-loop actions to visit waypoints under approximate free pusher response.
    a = np.swapaxes(np.array(targets), 0, 1)
    p = x[:2]
    vel = x[5:]
    seq = []
    for waypoint in a:
        act = ((waypoint - p - 0.03 * vel) / 52).clip(-1, 1)
        seq.append(act)
        p, vel = p + 29.57 * act + 0.026 * vel, 374 * act - 0.004 * vel
    bank = np.stack(seq, 1)
    base = np.concatenate([bank, warm[None], np.zeros_like(warm[None])])
    noise = rng.normal(size=(64, 5, 2)).repeat(2, axis=1)
    pool = (
        base[np.arange(64) % len(base)]
        + noise * np.linspace(0, 0.65, 64)[:, None, None]
    )
    pool[: len(base)] = base
    return pool.clip(-1, 1)


def predict(x, g, sign, seq):
    m = World(x, g, sign, estimate=True)
    # Start at the observed boundary without another setter step.
    m.agent.position = tuple(x[:2])
    m.agent.velocity = tuple(x[5:])
    m.block.velocity = (0, 0)
    m.block.angular_velocity = 0.0
    m.space.on_collision(0, 0, post_solve=lambda *_: None)
    first = None
    for i, a in enumerate(seq):
        agent = m.agent
        target = agent.position + Vec2d(*a) * 100
        for _ in range(10):
            agent.velocity += (
                100 * (target - agent.position) - 20 * agent.velocity
            ) * 0.01
            m.space.step(0.01)
        y = m._get_obs()
        if i == 0:
            first = y[2:5]
        pos = np.sum((y[:4] - g[:4]) ** 2) / 400
        yaw = (wrapped_angle_error(y[4], g[4]) / (pi / 9)) ** 2
        if pos < 1 and yaw < 1:
            return 0.0, first, i + 1
    return pos + yaw, first, i + 1


def plan(x, g, p, robust, warm, k):
    rng = np.random.default_rng([42, k])
    pool = candidates(x, g, rng, warm)
    count = 0
    for iteration in range(2):
        costs = []
        first = []
        for seq in pool:
            (l, a, n), (r, b, m) = [predict(x, g, s, seq) for s in (-1, 1)]
            count += n + m
            costs.append(max(l, r) if robust else l * (1 - p) + r * p)
            first.append([a, b])
        idx = np.argsort(costs, kind="stable")
        if iteration == 0:
            elite = pool[idx[:8]]
            pool = np.concatenate(
                [
                    elite,
                    rng.normal(
                        elite.mean(0), elite.std(0).clip(0.09, 0.5), (56, 10, 2)
                    ).clip(-1, 1),
                ]
            )
    best = pool[idx[0]]
    return best[0], np.vstack([best[1:], np.zeros(2)]), np.array(first[idx[0]]), count


def update(logodds, y, f):
    e = y[2:5] - f
    e[:, 2] = wrapped_angle_error(y[4], f[:, 2])
    z = np.sum((e / [1, 1, pi / 180]) ** 2, axis=1)
    return logodds + 0.5 * (z[0] - z[1]), e
