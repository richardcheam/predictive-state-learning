"""E01 M1 world: a small finite MiniGrid generator with exact, replayable dynamics.

Relevant hidden factors z = (za, zb, zq, zt): colour of the key in niche a, colour of the key in niche b
(each in KEY_COLOURS), and the colours of two floor tiles (red or green): tile q under the query cell and tile t next to it.
Distractors are an observation overlay (see distractors.py) and never touch the dynamics.
"""
from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass

import numpy as np
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Floor, Key, Wall
from minigrid.minigrid_env import MiniGridEnv

# MiniGrid action codes. 'done' (6) is a no-op used to pad exploration scripts to a common length.
LEFT, RIGHT, FORWARD, PICKUP, DROP, TOGGLE, DONE = 0, 1, 2, 3, 4, 5, 6
CANDIDATE_ALPHABET = (LEFT, RIGHT, FORWARD, PICKUP, TOGGLE)  # drop/done excluded (protocol §5)
KEY_COLOURS = ("red", "blue", "yellow")
TILE_COLOURS = ("red", "green")
H = 10  # candidate horizon

# 'toggle' is a no-op in this generator (no doors or boxes exist); it pads short candidates to length H.
DIR_VEC = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}  # east, south, west, north


@dataclass(frozen=True)
class Layout:
    name: str
    rows: tuple
    item_a: tuple
    item_b: tuple
    tile: tuple
    tile2: tuple
    start: tuple
    start_dir: int
    final_dir: int  # query facing
    paths: dict  # script name -> list of waypoint cells (consecutive cells adjacent)
    item_visits: dict  # script name -> list of (cell index in path where agent stands facing an item)


HIDDEN = Layout(
    name="hidden",
    rows=("#######",
          "#.###.#",
          "#.###.#",
          "#.....#",
          "###.###",
          "###.###",
          "#######"),
    item_a=(1, 1), item_b=(5, 1), tile=(3, 5), tile2=(3, 4), start=(3, 3), start_dir=1, final_dir=1,
    paths={
        "ab": [(3, 3), (2, 3), (1, 3), (1, 2), "PD", (1, 3), (2, 3), (3, 3), (4, 3), (5, 3), (5, 2), "PD",
               (5, 3), (4, 3), (3, 3), (3, 4), (3, 5)],
        "ba": [(3, 3), (4, 3), (5, 3), (5, 2), "PD", (5, 3), (4, 3), (3, 3), (2, 3), (1, 3), (1, 2), "PD",
               (1, 3), (2, 3), (3, 3), (3, 4), (3, 5)],
        "a": [(3, 3), (2, 3), (1, 3), (1, 2), "PD", (1, 3), (2, 3), (3, 3), (3, 4), (3, 5)],
        "none": [(3, 3), (3, 4), (3, 5)],
    },
    item_visits={},
)

# Non-memory control: same corridor idea, facts visible from the query cell. Keys sit in the query row.
VISIBLE = Layout(
    name="visible",
    rows=("#######",
          "#######",
          "#######",
          "#.....#",
          "#######",
          "#######",
          "#######"),
    item_a=(1, 3), item_b=(5, 3), tile=(3, 3), tile2=(2, 3), start=(3, 3), start_dir=2, final_dir=3,
    paths={
        "ab": [(3, 3), (2, 3), "PD", (3, 3), (4, 3), "PD", (3, 3)],
        "ba": [(3, 3), (4, 3), "PD", (3, 3), (2, 3), "PD", (3, 3)],
        "a": [(3, 3), (2, 3), "PD", (3, 3)],
        "none": [(3, 3)],
    },
    item_visits={},
)
LAYOUTS = {"hidden": HIDDEN, "visible": VISIBLE}


def _turn_actions(cur, want):
    d = (want - cur) % 4
    return {0: [], 1: [RIGHT], 2: [RIGHT, RIGHT], 3: [LEFT]}[d]


def build_script(layout: Layout, name: str, length: int):
    """Observation-independent exploration script: waypoints -> actions, padded with DONE to `length`.

    'PD' means pick up then drop the key the agent is facing (puts it back, so the query state is clean).
    """
    path = layout.paths[name]
    pos, d = layout.start, layout.start_dir
    acts = []
    for step in path[1:]:
        if step == "PD":
            acts += [PICKUP, DROP]
            continue
        want = {v: k for k, v in DIR_VEC.items()}[(step[0] - pos[0], step[1] - pos[1])]
        acts += _turn_actions(d, want) + [FORWARD]
        pos, d = step, want
    acts += _turn_actions(d, layout.final_dir)
    assert len(acts) <= length, (name, len(acts), length)
    return tuple(acts + [DONE] * (length - len(acts)))


def local_key(image, action) -> int:
    """Local (observation, action) key used by the support diagnostics: front cell, carried cell, action."""
    return hash((tuple(int(v) for v in image[3, 5]), tuple(int(v) for v in image[3, 6]), int(action))) & 0xFFFFFFFF


class Arena(MiniGridEnv):
    """Deterministic fixed-layout MiniGrid environment with the hidden factors z."""

    def __init__(self, layout: Layout, z: tuple):
        self.layout, self.z = layout, z
        super().__init__(mission_space=MissionSpace(mission_func=lambda: "none"), width=7, height=7,
                         max_steps=100000, see_through_walls=False, agent_view_size=7)

    def _gen_grid(self, width, height):
        L = self.layout
        self.grid = Grid(width, height)
        for y, row in enumerate(L.rows):
            for x, ch in enumerate(row):
                if ch == "#":
                    self.grid.set(x, y, Wall())
        za, zb, zq, zt = self.z
        self.grid.set(*L.item_a, Key(za))
        self.grid.set(*L.item_b, Key(zb))
        self.grid.set(*L.tile, Floor(zq))
        self.grid.set(*L.tile2, Floor(zt))
        self.agent_pos = L.start
        self.agent_dir = L.start_dir
        self.mission = "none"

    # ---- agent-facing observation: the egocentric image only (mission, direction, info excluded) ----
    def image(self) -> np.ndarray:
        return self.gen_obs()["image"].copy()

    # ---- simulator-state outcome features (privileged; protocol §3) ----
    def features(self) -> tuple:
        carry = self.carrying
        carry_c = tuple(int(carry is not None and carry.type == "key" and carry.color == c) for c in KEY_COLOURS)
        tile = self.grid.get(*self.agent_pos)
        end_red = int(tile is not None and tile.type == "floor" and tile.color == "red")
        return carry_c + (end_red,)


FEATURE_NAMES = tuple(f"carry_{c}" for c in KEY_COLOURS) + ("end_on_red_tile",)
MEASURABLE_DECLARED = (0, 1, 2)  # declared as final-view predicates (checked, not assumed, in M1)


def make_env(layout: Layout, z: tuple) -> Arena:
    env = Arena(layout, z)
    env.reset(seed=0)
    return env


def explore(layout: Layout, z: tuple, script: tuple):
    """Run an exploration script. Returns (env at query state, observation images o_0..o_T)."""
    env = make_env(layout, z)
    imgs = [env.image()]
    for a in script:
        env.step(a)
        imgs.append(env.image())
    return env, imgs


def run_candidate(env_q: Arena, seq: tuple):
    """Run a candidate on a deep clone of the query state. Returns (future images o_{T+1..T+H}, features)."""
    env = copy.deepcopy(env_q)
    imgs, loc = [], []
    for a in seq:
        loc.append(local_key(env.image(), a))
        env.step(a)
        imgs.append(env.image())
    return imgs, env.features(), loc


def reset_replay(layout, z, script, seq):
    """Independent reference: fresh env, replay exploration script and then the candidate."""
    env, _ = explore(layout, z, script)
    imgs = []
    for a in seq:
        env.step(a)
        imgs.append(env.image())
    return imgs, env.features(), env.hash()


# ---------------- candidate banks (protocol §5) ----------------

def structured_bank():
    """Goal-independent grammar: [LL]? F^a T1 F^b T2 F^c pickup, padded with the no-op 'toggle' to length H."""
    seen, out = set(), []
    for pre, a, t1, b, t2, c in itertools.product(((), (LEFT, LEFT)), (0, 1, 2), ((), (LEFT,), (RIGHT,)),
                                                  (0, 1, 2), ((), (LEFT,), (RIGHT,)), (0, 1)):
        seq = pre + (FORWARD,) * a + t1 + (FORWARD,) * b + t2 + (FORWARD,) * c + (PICKUP,)
        assert len(seq) <= H
        seq = seq + (TOGGLE,) * (H - len(seq))
        if seq not in seen:
            seen.add(seq)
            out.append(seq)
    return out


def random_bank(k=64, seed=0):
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < k:
        seq = tuple(int(x) for x in rng.choice(CANDIDATE_ALPHABET, size=H))
        if seq not in seen:
            seen.add(seq)
            out.append(seq)
    return out
