import sys, json, pickle
src=open('/private/tmp/claude-501/s/004538793312/scratchpad/r39/p2.py').read().split("t0 = time.time()")[0]
exec(src)
exec(open('/private/tmp/claude-501/s/004538793312/scratchpad/r39/p2.py').read().split("def render_set")[0].split("eps = collect")[0].split("t0 = time.time()")[0]) if False else None
rs_src="def render_set"+open('/private/tmp/claude-501/s/004538793312/scratchpad/r39/p2.py').read().split("def render_set")[1].split("ALL = {}")[0]
exec(rs_src)
def snap(b): s = np.empty(mujoco.mj_stateSize(b.model, STATE)); mujoco.mj_getState(b.model, b.data, s, STATE); return s
def rest(b, s): mujoco.mj_setState(b.model, b.data, s, STATE); mujoco.mj_forward(b.model, b.data)
OUT = {}
for seed in (50000, 50001, 50002, 50003):
    env = oc.make_env(task, seed); np.random.seed(seed); env.unwrapped.np_random, _ = seeding.np_random(seed); obs, _ = env.reset(seed=seed); b = env.unwrapped; m, d = b.model, b.data; ex = make_expert(task)
    jq = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'goal_slidey')]
    for t in range(250):
        a = np.asarray(ex.get_action(obs['original_obs']), np.float32)
        for _ in range(2): obs, r, te, tr, info = env.step(a)
        blk = b.get_body_com('obj')
        if b.drawer_opened and blk[2] > 0.1 and np.linalg.norm(blk - b.tcp_center) < 0.03: break
    dr = b.drawer_init_pos.copy(); goto(b, np.array([b.tcp_center[0], b.tcp_center[1], 0.30]), 1.0); goto(b, np.array([dr[0], dr[1] - 0.15, 0.30]), 1.0)
    for _ in range(6): raw_step(b, [0, 0, 0, 1.0])
    s1 = snap(b)
    for q in (0.0, -0.16):
        for rel, nm in (('retreat', 0),):
            rest(b, s1); d.qpos[jq] = q; d.qvel[:] = 0; mujoco.mj_forward(m, d); S = []
            for k in range(30):
                a = [0, 0, 0, 1.0] if k < 2 else [0, 0, 0, -1.0] if k == 2 else ([0, 0, 1, -1.0] if k < 11 else [1, 0, 0, -1.0] if k < 19 else [0, 0, 0, -1.0]); raw_step(b, a)
                s = np.empty(mujoco.mj_stateSize(m, STATE)); mujoco.mj_getState(m, d, s, STATE); S.append(s)
            OUT[(seed, q, rel)] = S
    env.close(); print('rolled', seed, flush=True)
R = {}
for (seed, q, rel), S in OUT.items(): R[(seed, q, rel)] = render_set(seed, S)
pickle.dump(R, open('/private/tmp/claude-501/s/004538793312/scratchpad/r39/p2e_frames.pkl', 'wb')); print('saved')
