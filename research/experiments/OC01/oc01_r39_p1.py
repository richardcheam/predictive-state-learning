"""Round 39 P1: matched-start drawer-configuration study. Privileged state, local, no learning."""
import sys, json, itertools, time
sys.path.insert(0, '/private/tmp/claude-501/s/004538793312/scratchpad/ccl/cpu'); sys.path.insert(0, '/Users/macbookpro/Desktop/git/predictive-state-learning/research/experiments/OC01')
import numpy as np, mujoco
import oc01_collect as oc
from metaworld.expert_policy import make_expert
from gymnasium.utils import seeding
task = 'compo-draweropen-pickplace'; NREL = 30
QS = [0.0, -0.04, -0.08, -0.12, -0.16]
REL = {'open_still': (0, 0, 0, 0), 'open_out(-y)': (0, -1, 0, 4), 'open_in(+y)': (0, 1, 0, 4), 'open_+x': (1, 0, 0, 4), 'drop_low': (0, 0, -1, 4)}  # (dx,dy,dz,steps of motion) after opening
def mk(seed):
    env = oc.make_env(task, seed); np.random.seed(seed); env.unwrapped.np_random, _ = seeding.np_random(seed); obs, _ = env.reset(seed=seed); return env, obs
def raw_step(b, a):
    b.curr_path_length = 0
    for _ in range(2): b.step(np.asarray(a, np.float32))
STATE = mujoco.mjtState.mjSTATE_INTEGRATION
def snap(b): s = np.empty(mujoco.mj_stateSize(b.model, STATE)); mujoco.mj_getState(b.model, b.data, s, STATE); return s
def rest(b, s): mujoco.mj_setState(b.model, b.data, s, STATE); mujoco.mj_forward(b.model, b.data)
def goto(b, tgt, grip, n=60, tol=0.004):
    for _ in range(n):
        d = tgt - b.tcp_center
        if np.linalg.norm(d) < tol: break
        raw_step(b, np.r_[np.clip(d * 25, -1, 1), grip])
dr_bodies = None
def info(b):
    m, d = b.model, b.data; gb = m.geom_bodyid; names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
    return names
rows = []; t0 = time.time(); bad = []
_orig_step = mujoco.mj_step; MON = {'on': False, 'blk': -1, 'drw': set(), 'hand': set(), 'sub': 0, 'first': None, 'name': None, 'firstdrw': None}
def _hook(m_, d_, *a, **k):
    n = k.get('nstep', a[0] if a else 1)
    for _ in range(n):
        _orig_step(m_, d_)
        if MON['on']:
            MON['sub'] += 1
            for c in d_.contact[:d_.ncon]:
                if MON['blk'] in (c.geom1, c.geom2):
                    o = c.geom2 if c.geom1 == MON['blk'] else c.geom1
                    if o in MON['hand']: continue
                    if MON['first'] is None: MON['first'] = MON['sub']; MON['name'] = 'drawer' if o in MON['drw'] else 'other'
                    if o in MON['drw'] and MON['firstdrw'] is None: MON['firstdrw'] = MON['sub']
mujoco.mj_step = _hook
SEEDS = list(range(50000, 50010))
for seed in SEEDS:
    env, obs = mk(seed); b = env.unwrapped; m, d = b.model, b.data; ex = make_expert(task)
    bid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ('obj', 'drawer', 'drawercase_link', 'drawer_link')}
    jq = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'goal_slidey')]
    blk_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'objGeom')
    drw_geoms = set(i for i in range(m.ngeom) if m.geom_bodyid[i] in (bid['drawer'], bid['drawercase_link'], bid['drawer_link']))
    hand_geoms = set(i for i in range(m.ngeom) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[i]) in ('hand', 'rightclaw', 'leftclaw', 'rightpad', 'leftpad', 'right_l6'))
    # expert until block is held and lifted
    held = False
    for t in range(250):
        a = np.asarray(ex.get_action(oc.priv.__globals__['np'].asarray(obs['original_obs'])), np.float32); 
        for _ in range(2): obs, r, te, tr, inf = env.step(a)
        blk = b.get_body_com('obj'); 
        if b.drawer_opened and blk[2] > 0.1 and np.linalg.norm(blk - b.tcp_center) < 0.03: held = True; break
        if te or tr: break
    if not held: bad.append((seed, 'never held')); env.close(); continue
    drw_y0 = b.drawer_init_pos.copy()      # drawer body position (base of case)
    for (xo, yo) in [(-0.04, -0.20), (0.0, -0.20), (0.04, -0.20), (0.0, -0.15), (0.0, -0.11), (0.04, -0.15)]:
        s0 = snap(b); tgt_hi = np.array([drw_y0[0] + xo, drw_y0[1] + yo, 0.30]); tgt_hi2 = tgt_hi.copy()
        goto(b, np.array([b.tcp_center[0], b.tcp_center[1], 0.30]), 1.0); goto(b, tgt_hi, 1.0)
        for _ in range(6): raw_step(b, [0, 0, 0, 1.0])
        blk = b.get_body_com('obj'); held_ok = np.linalg.norm(blk - b.tcp_center) < 0.04
        if not held_ok: bad.append((seed, xo, yo, 'dropped in premotion')); rest(b, s0); continue
        s1 = snap(b); res = {}
        for q in QS:
            for rname, (dx, dy, dz, nm) in REL.items():
                rest(b, s1); d.qpos[jq] = q; d.qvel[:] = 0; mujoco.mj_forward(m, d)
                # initial penetration among non-hand-block contacts
                pen = 0.0
                for c in d.contact[:d.ncon]:
                    pen = min(pen, c.dist)
                pen_block = min([c.dist for c in d.contact[:d.ncon] if blk_geom in (c.geom1, c.geom2) and (c.geom1 in drw_geoms or c.geom2 in drw_geoms)] + [0.0])
                MON.update(on=True, blk=blk_geom, drw=drw_geoms, hand=hand_geoms, sub=0, first=None, name=None, firstdrw=None)
                Z = []; H = []; first = None; firstany = None; anyname = None; touched = False; ncon_drw = []
                for k in range(NREL):
                    if k < 2: a = [0, 0, 0, 1.0]
                    elif k < 2 + 1: a = [0, 0, 0, -1.0]
                    elif k < 3 + nm: a = [dx, dy, dz, -1.0]
                    else: a = [0, 0, 0, -1.0]
                    raw_step(b, a)
                    bp = b.get_body_com('obj').copy(); Z.append(np.r_[bp, d.qpos[jq]]); H.append(b.tcp_center.copy())
                    if firstany is None:
                        for c in d.contact[:d.ncon]:
                            if blk_geom in (c.geom1, c.geom2) and c.dist < 0.002:
                                o = c.geom2 if c.geom1 == blk_geom else c.geom1
                                if o not in hand_geoms: firstany = k; anyname = ('drawer' if o in drw_geoms else mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, o) or 'geom%d' % o); break
                    if first is None and any((blk_geom in (c.geom1, c.geom2)) and (c.geom1 in drw_geoms or c.geom2 in drw_geoms) and c.dist < 0.002 for c in d.contact[:d.ncon]): first = k
                MON['on'] = False; res[(q, rname)] = dict(sub_first=MON['first'], sub_firstdrw=MON['firstdrw'], sub_name=MON['name'], Z=np.array(Z), H=np.array(H), pen=float(pen), pen_block=float(pen_block), first_contact=first, first_any=firstany, any_name=anyname)
        # analysis per release
        for rname in REL:
            for q in QS[1:]:
                A = res[(0.0, rname)]; B = res[(q, rname)]
                dz = np.linalg.norm(A['Z'][:, :3] - B['Z'][:, :3], axis=1); dh = np.abs(A['H'] - B['H']).max()
                fc = [x for x in (A['first_contact'], B['first_contact']) if x is not None]
                rows.append(dict(seed=seed, xo=xo, yo=yo, release=rname, q=q, pen_closed=A['pen'], pen_q=B['pen'], pen_block_q=B['pen_block'], pen_block_closed=A['pen_block'], hand_diff_max=float(dh),
                                 div=[float(v) for v in dz], first_contact=min(fc) if fc else None, sub_first=[A['sub_first'], B['sub_first']], sub_firstdrw=[A['sub_firstdrw'], B['sub_firstdrw']], first_any=min([x for x in (A['first_any'], B['first_any']) if x is not None] or [None]) if any(x is not None for x in (A['first_any'], B['first_any'])) else None, nameA=A['any_name'], nameB=B['any_name'], zA=float(A['Z'][-1, 2]), zB=float(B['Z'][-1, 2]), xyA=A['Z'][-1, :2].tolist(), xyB=B['Z'][-1, :2].tolist(),
                                 drawerq_end_A=float(A['Z'][-1, 3]), drawerq_end_B=float(B['Z'][-1, 3])))
        rest(b, s0)
    env.close(); print(seed, 'done', len(rows), round(time.time() - t0), flush=True)
json.dump(dict(rows=rows, bad=bad), open('/private/tmp/claude-501/s/004538793312/scratchpad/r39/p1.json', 'w'))
print('bad', bad)
