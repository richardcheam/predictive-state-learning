"""Round 39 P2: observability of drawer and block on REAL simulator renders at several resolutions/colours; local, no learning."""
import sys, json, time
sys.path.insert(0, '/private/tmp/claude-501/s/004538793312/scratchpad/ccl/cpu'); sys.path.insert(0, '/Users/macbookpro/Desktop/git/predictive-state-learning/research/experiments/OC01')
import numpy as np, mujoco
import oc01_collect as oc
from metaworld.expert_policy import make_expert
from gymnasium.utils import seeding
task = 'compo-draweropen-pickplace'; RES = [64, 128, 256]; CAMN = ['topview', 'front']
STATE = mujoco.mjtState.mjSTATE_INTEGRATION
def raw_step(b, a):
    b.curr_path_length = 0
    for _ in range(2): b.step(np.asarray(a, np.float32))
def goto(b, tgt, grip, n=60, tol=0.004):
    for _ in range(n):
        d = tgt - b.tcp_center
        if np.linalg.norm(d) < tol: break
        raw_step(b, np.r_[np.clip(d * 25, -1, 1), grip])
def proj(m, d, ci, p, H):
    pos = d.cam_xpos[ci]; R = d.cam_xmat[ci].reshape(3, 3); f = (H / 2) / np.tan(np.deg2rad(m.cam_fovy[ci]) / 2); pc = (np.asarray(p) - pos) @ R
    return np.array([H / 2 + f * pc[0] / (-pc[2]), H / 2 - f * pc[1] / (-pc[2])]), -pc[2]
def cm_per_px(m, ci, depth, H): return 100 * 2 * depth * np.tan(np.deg2rad(m.cam_fovy[ci]) / 2) / H
def collect(seeds, mode):
    frames = []   # per episode: list of dict(state)
    eps = []
    for seed in seeds:
        env = oc.make_env(task, seed); np.random.seed(seed); env.unwrapped.np_random, _ = seeding.np_random(seed); obs, _ = env.reset(seed=seed); b = env.unwrapped; m, d = b.model, b.data; ex = make_expert(task)
        blk_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'objGeom')
        bid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ('drawer', 'drawercase_link', 'drawer_link')}
        drw_geoms = [i for i in range(m.ngeom) if m.geom_bodyid[i] in bid.values() and m.geom_group[i] == 1]
        rends = {H: mujoco.Renderer(m, H, H) for H in RES}
        cams = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c) for c in CAMN]
        S = []   # states
        o = obs
        for t in range(250):
            a = np.asarray(ex.get_action(o['original_obs']), np.float32)
            for _ in range(2): o, r, te, tr, info = env.step(a)
            if t % 2 == 0: s = np.empty(mujoco.mj_stateSize(m, STATE)); mujoco.mj_getState(m, d, s, STATE); S.append(s)
            if te or tr: break
        env.close(); eps.append((seed, S))
    return eps
t0 = time.time()
eps = collect(range(50000, 50006), 'expert')
print('episodes', [len(S) for _, S in eps], round(time.time() - t0), flush=True)
# render all frames under conditions
def render_set(seed, S):
    env = oc.make_env(task, seed); np.random.seed(seed); env.unwrapped.np_random, _ = seeding.np_random(seed); env.reset(seed=seed); b = env.unwrapped; m, d = b.model, b.data
    blk_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'objGeom'); jq = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'goal_slidey')]
    bid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ('drawer', 'drawercase_link', 'drawer_link')]
    drw_geoms = np.array([i for i in range(m.ngeom) if m.geom_bodyid[i] in bid and m.geom_group[i] == 1])
    rends = {H: mujoco.Renderer(m, H, H) for H in RES}; out = {H: [] for H in RES}
    orig_rgba = m.geom_rgba[blk_geom].copy(); orig_mat = m.geom_matid[blk_geom]
    for s in S:
        mujoco.mj_setState(m, d, s, STATE); mujoco.mj_forward(m, d)
        blkp = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'obj')].copy(); drwp = d.xpos[bid[2]].copy()
        for H in RES:
            r = rends[H]; rec = dict(blk=blkp, drw=drwp, H=H, native=[], recol=[], seg=[], pb=[], pd=[], depth=[], cpp=[])
            for ci, cn in enumerate(CAMN):
                cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cn)
                m.geom_matid[blk_geom] = orig_mat; m.geom_rgba[blk_geom] = orig_rgba
                r.update_scene(d, camera=cn); rec['native'].append(r.render().copy())
                r.enable_segmentation_rendering(); sg = r.render().copy(); r.disable_segmentation_rendering(); rec['seg'].append(sg)
                m.geom_matid[blk_geom] = -1; m.geom_rgba[blk_geom] = np.array([1, 0, 1, 1.0]); r.update_scene(d, camera=cn); rec['recol'].append(r.render().copy())
                pb, dep = proj(m, d, cid, blkp, H); pd_, _ = proj(m, d, cid, drwp, H); rec['pb'].append(pb); rec['pd'].append(pd_); rec['depth'].append(dep); rec['cpp'].append(cm_per_px(m, cid, dep, H))
            m.geom_matid[blk_geom] = orig_mat; m.geom_rgba[blk_geom] = orig_rgba
            out[H].append(rec)
    env.close(); return out, blk_geom, drw_geoms
ALL = {}
for seed, S in eps:
    ALL[seed] = render_set(seed, S); print('rendered', seed, round(time.time() - t0), flush=True)
import pickle; pickle.dump({k: (v[0], v[1], v[2]) for k, v in ALL.items()}, open('/private/tmp/claude-501/s/004538793312/scratchpad/r39/p2_frames.pkl', 'wb'))
