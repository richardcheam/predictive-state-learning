"""Static and synthetic fixtures only. No command sent to a study worker."""

from run import *
from planner import predict

x = np.array([50.0, 50.0, 256.0, 256.0, 1.0, 0.0, 0.0])
g = x.copy()
g[:2] += 100
assert encode(json.loads(encode(x))) == encode(x)
for s in (-1, 1):
    w = World(x, g, s)
    assert w.eval_state(g, g)[0] and w.block_goal_reached(g, g)
    assert not w.eval_state(g, x)[0]
    assert next(iter(w.agent.shapes)).radius == 15
    assert np.allclose(predict(x, g, s, [[0.0, 0.0]])[1], x[2:5])
args = x, g, 0.5, False, np.zeros((10, 2)), 0
assert encode(plan(*args)) == encode(plan(*args))
assert update(0, x, np.stack([x[2:5], x[2:5]]))[0] == 0
