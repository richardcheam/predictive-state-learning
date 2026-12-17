"""Load only audited methods from the immutable upstream files outside Git."""

import ast, hashlib, os
from pathlib import Path
import numpy as np, pymunk, pygame
from pymunk import Vec2d

D = Path(os.environ["D"])


def methods(file, sha, cls, names):
    raw = (D / file).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sha
    c = next(
        x for x in ast.parse(raw).body if isinstance(x, ast.ClassDef) and x.name == cls
    )
    ns = {}
    for fn in c.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in names.split():
            exec(
                compile(ast.Module([fn], type_ignores=[]), file, "exec"), globals(), ns
            )
    assert len(ns) == len(names.split())
    return ns


Native = type(
    "Native",
    (),
    methods(
        "base.py",
        "3c4df51ed01ed034386c24961caa638f02b5c0e31c88fec727a9f1cd5808e203",
        "PushT",
        "add_circle add_tee _add_segment _set_state _get_obs eval_state step",
    )
    | methods(
        "stackt.py",
        "dfcbff26db7b80946a895b5b903588a04978ea535ddf2ea110aa243ea7ecfd33",
        "StackT",
        "block_goal_reached",
    ),
)


class World(Native):
    dt = 0.01
    control_hz = 10
    k_p, k_v = 100, 20
    relative = True
    action_scale = 100
    position_tolerance = 20
    angle_tolerance = np.pi / 180

    def _get_info(self):
        return {}

    def __init__(self, s, g, sign, estimate=False):
        self.goal_state = g
        self.space = pymunk.Space()
        self.space.damping = 0
        corners = [(5, 506), (5, 5), (506, 5), (506, 506)]
        self.space.add(
            *(
                self._add_segment(a, b, 2)
                for a, b in list(zip(corners, corners[1:])) + [(corners[0], corners[3])]
            )
        )
        self.agent = self.add_circle((0, 0), scale=40)
        self.block = self.add_tee((0, 0), 0)
        self.block.center_of_gravity = (15 * sign, 45)
        self.contacts = 0
        self.impulse = 0.0
        self.space.on_collision(0, 0, post_solve=self.contact)
        if estimate:
            self.block.angle = float(s[4])
            self.block.position = tuple(s[2:4])
        else:
            self._set_state(s)

    def contact(self, arb, space, data):
        self.impulse += arb.total_impulse.length
        if {x.body for x in arb.shapes} == {self.agent, self.block}:
            self.contacts += 1


def wrapped_angle_error(target, current):
    return (target - current + np.pi) % (2 * np.pi) - np.pi
