"""Record a single upstream CEM call without sampling or scoring extra candidates."""

from unittest.mock import patch

import numpy as np
import torch


def query(planner, current, goal, previous):
    cfg = planner.cfg
    keys = {cfg.vision_key}
    if cfg.use_tactile:
        keys.add(cfg.tactile_key)
    if set(current) != keys or set(goal) != keys:
        raise ValueError("Unexpected planner inputs")
    model = planner.model
    draw, top, score = torch.randn, torch.topk, model.criterion
    records, noise, predictions = [], [], []

    def sample(*args, **kwargs):
        result = draw(*args, **kwargs)
        if tuple(result.shape) == (4, 100, 6, 6):
            noise.append(result)
        return result

    def criterion(**kwargs):
        base = score(**kwargs)
        predictions.append((kwargs["pred_rollout"], kwargs["goal_emb"], base))
        return base

    def choose(cost, *args, **kwargs):
        result = top(cost, *args, **kwargs)
        if tuple(cost.shape) == (4, 100):
            records.append((cost, result.indices))
        return result

    candidates = []
    original = model.get_cost

    def observe(**kwargs):
        candidates.append(kwargs["action_candidates"])
        return original(**kwargs)

    with (
        patch.object(torch, "randn", sample),
        patch.object(torch, "topk", choose),
        patch.object(model, "criterion", criterion),
        patch.object(model, "get_cost", observe),
    ):
        command, sequence, chosen_cost = planner.plan(current, goal, previous)
    if not all(len(items) == 4 for items in (records, predictions, noise, candidates)):
        raise ValueError("CEM trace incomplete")
    samples = torch.stack(candidates)
    costs = torch.stack([x[0] for x in records])
    elites = torch.stack([x[1] for x in records])
    base = torch.stack([x[2] for x in predictions])
    magnitude = cfg.action_magnitude_weight * samples.square().mean((-1, -2))
    smooth = cfg.action_smooth_weight * samples.diff(dim=3).square().mean((-1, -2))
    torch.testing.assert_close(base + magnitude + smooth, costs)
    lanes = torch.arange(4, device=costs.device)
    best = elites[-1, :, 0]
    pred, target, _ = predictions[-1]
    chosen = pred[lanes, best]
    distances = (chosen - target[:, None]).square().sum(-1)
    torch.testing.assert_close(distances[:, -1], base[-1, lanes, best])
    if not (pred[:, 1:] != pred[:, :1]).flatten(1).any(1).all():
        raise ValueError("No distinguishable candidate forecasts")
    np.testing.assert_array_equal(sequence, samples[-1, lanes, best].cpu().numpy())
    np.testing.assert_array_equal(command, sequence[:, 0])
    np.testing.assert_array_equal(chosen_cost, costs[-1, lanes, best].cpu().numpy())
    np.testing.assert_array_equal(chosen_cost, costs[-1].min(1).values.cpu().numpy())
    arrays = dict(
        noise=torch.stack(noise),
        candidates=samples,
        costs=costs,
        elite=elites,
        terminal=base,
        smooth=smooth,
        magnitude=magnitude,
        forecast=chosen,
        goal=target,
        forecast_distance=distances,
    )
    data = {k: v.detach().cpu().numpy() for k, v in arrays.items()}
    if (
        not all(np.isfinite(v).all() for v in data.values())
        or np.max(np.abs(data["candidates"])) > 1
    ):
        raise ValueError("Nonfinite trace or illegal action")
    return command, data
