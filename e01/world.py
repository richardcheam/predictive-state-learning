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

# MiniGrid action codes. Exploration scripts are padded to a common length with 'toggle', the same no-op token that pads
# short candidates, so that padded steps are not an artefact of an action token absent from the exploration data
# ('done' = 6 stays unused; M1 amendment, decision log round 16).
LEFT, RIGHT, FORWARD, PICKUP, DROP, TOGGLE, DONE = 0, 1, 2, 3, 4, 5, 6
CANDIDATE_ALPHABET = (LEFT, RIGHT, FORWARD, PICKUP, TOGGLE)  # drop/done excluded (protocol §5)
KEY_COLOURS = ("red", "blue", "yellow", "purple")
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


def t_layout(name, spur, left, right):
    """T-shaped memory layout: a corridor (row 3) with a niche above its left and right ends, and a dead-end spur
    below the junction (3, 3) where the agent queries, facing the end wall. Keys sit in the niches (row 1) and are
    not visible from the query cell; the grammar bank reaches a key with `LL F^spur T F^arm T F pickup`.
    """
    xa, xb = 3 - left, 3 + right
    rows = []
    for y in range(7):
        row = ""
        for x in range(7):
            if y in (1, 2):
                open_ = x in (xa, xb)
            elif y == 3:
                open_ = xa <= x <= xb
            else:
                open_ = x == 3 and 3 < y <= 3 + spur
            row += "." if open_ else "#"
        rows.append(row)
    cor = lambda a, b: [(x, 3) for x in (range(a, b + 1) if a <= b else range(a, b - 1, -1))]
    trip_a = cor(3, xa)[1:] + [(xa, 2), "PD", (xa, 3)] + cor(xa, 3)[1:]
    trip_b = cor(3, xb)[1:] + [(xb, 2), "PD", (xb, 3)] + cor(xb, 3)[1:]
    sp = [(3, 3 + i) for i in range(1, spur + 1)]
    st = [(3, 3)]
    return Layout(
        name=name, rows=tuple(rows), item_a=(xa, 1), item_b=(xb, 1), tile=(3, 3 + spur), tile2=(3, 2 + spur),
        start=(3, 3), start_dir=1, final_dir=1,
        paths={"ab": st + trip_a + trip_b + sp, "ba": st + trip_b + trip_a + sp, "a": st + trip_a + sp,
               "b": st + trip_b + sp, "none": st + sp},
        item_visits={})


HIDDEN = t_layout("A", 2, 2, 2)  # spur length, left arm, right arm
HIDDEN_LAYOUTS = (HIDDEN, t_layout("B", 1, 2, 2), t_layout("C", 2, 1, 2), t_layout("D", 2, 2, 1))

# Non-memory control: same corridor idea, facts visible from the query cell. Keys sit in the query row.
VISIBLE = Layout(
    name="V",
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
LAYOUTS = {L.name: L for L in HIDDEN_LAYOUTS + (VISIBLE,)}


def _turn_actions(cur, want):
    d = (want - cur) % 4
    return {0: [], 1: [RIGHT], 2: [RIGHT, RIGHT], 3: [LEFT]}[d]


def build_script(layout: Layout, name: str, length: int):
    """Observation-independent exploration script: waypoints -> actions, padded with the no-op TOGGLE to `length`.

    'PD' means pick up, idle one step (the no-op toggle) and drop the key the agent is facing (puts it back, so the query
    state is clean). The idle step gives the exploration data the (view, carried key, toggle) context in which padded
    candidates idle after their pickup (M1 amendment, decision log round 16).
    """
    path = layout.paths[name]
    pos, d = layout.start, layout.start_dir
    acts = []
    for step in path[1:]:
        if step == "PD":
            acts += [PICKUP, TOGGLE, DROP]  # one idle step while carrying, as candidates idle after their pickup
            continue
        want = {v: k for k, v in DIR_VEC.items()}[(step[0] - pos[0], step[1] - pos[1])]
        acts += _turn_actions(d, want) + [FORWARD]
        pos, d = step, want
    acts += _turn_actions(d, layout.final_dir)
    assert len(acts) <= length, (name, len(acts), length)
    return tuple(acts + [TOGGLE] * (length - len(acts)))


def script_length(layouts) -> int:
    """Length of the longest exploration script (trailing idle padding removed) over the given layouts."""
    layouts = [layouts] if isinstance(layouts, Layout) else layouts
    n = 0
    for L in layouts:
        for name in L.paths:
            s = list(build_script(L, name, 200))
            while s and s[-1] == TOGGLE:
                s.pop()
            n = max(n, len(s))
    return n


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


def agent_observation(env):
    """The ONLY function through which any module reads what the agent sees (audited by checks.observation_interface_audit)."""
    return env.image()


FEATURE_NAMES = tuple(f"carry_{c}" for c in KEY_COLOURS) + ("end_on_red_tile",)
MEASURABLE_DECLARED = (0, 1, 2, 3)  # declared as final-view predicates (checked, not assumed, in M1)


def make_env(layout: Layout, z: tuple) -> Arena:
    env = Arena(layout, z)
    env.reset(seed=0)
    return env


def explore(layout: Layout, z: tuple, script: tuple):
    """Run an exploration script. Returns (env at query state, observation images o_0..o_T)."""
    env = make_env(layout, z)
    imgs = [agent_observation(env)]
    for a in script:
        env.step(a)
        imgs.append(agent_observation(env))
    return env, imgs


def run_candidate(env_q: Arena, seq: tuple):
    """Run a candidate on a deep clone of the query state. Returns (future images o_{T+1..T+H}, features)."""
    env = copy.deepcopy(env_q)
    imgs, loc, chg = [], [], []
    prev = env.features()
    for a in seq:
        loc.append(local_key(agent_observation(env), a))
        env.step(a)
        imgs.append(agent_observation(env))
        cur = env.features()
        chg.append(cur != prev)  # this transition changes an outcome feature (protocol §5, outcome-relevant transitions)
        prev = cur
    return imgs, env.features(), loc, chg


def reset_replay(layout, z, script, seq):
    """Independent reference: fresh env, replay exploration script and then the candidate."""
    env, _ = explore(layout, z, script)
    imgs = []
    for a in seq:
        env.step(a)
        imgs.append(agent_observation(env))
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
