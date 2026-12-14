"""Frozen same-state and feedback-cadence comparisons for LIBERO-10."""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import time

import numpy as np

from driver import validate_observation, validate_prediction, write_json
from p2_capture import VIEWS, diagnostic, verify_states, verify_terms


from branching_plan import BRANCHES, MANIFEST_SHA256, manifest, sha


def checked_action(action, bounds):
    a = np.asarray(action, dtype=np.float64)
    lo, hi = bounds
    if (a.shape != (7,) or not np.isfinite(a).all() or np.any(a < lo) or np.any(a > hi)
            or a[-1] not in (-1, 1)):
        raise ValueError("Out-of-spec simulator action; clipping would change the experiment")
    return a


def controller_bounds(env):
    controller = env.env.robots[0].controller
    lo, hi = map(np.asarray, env.env.action_spec)
    if (controller.name != "OSC_POSE" or not controller.use_delta or not controller.use_ori
            or controller.impedance_mode != "fixed" or controller.control_dim != 6
            or lo.shape != (7,) or hi.shape != (7,)
            or not np.isfinite([lo, hi]).all() or not np.all(lo < hi)
            or not np.array_equal(lo[:3], -hi[:3])):
        raise ValueError("Unverified OSC pose command layout")
    # Robosuite maps input midpoint to output midpoint per axis before adding the delta.
    for low, high in ((controller.input_min, controller.input_max),
                      (controller.output_min, controller.output_max)):
        low, high = map(np.asarray, (low, high))
        if (low.shape != (6,) or high.shape != (6,) or not np.isfinite([low, high]).all()
                or not np.all(low < high) or not np.array_equal(low[:3], -high[:3])):
            raise ValueError("Controller does not have a verified zero translation delta")
    if not (np.array_equal(controller.input_min, lo[:6])
            and np.array_equal(controller.input_max, hi[:6])):
        raise ValueError("Environment and OSC command bounds differ")
    return lo, hi


def attenuate(chunk, gain, bounds):
    result = np.stack([checked_action(a, bounds) for a in chunk])
    result[:, :3] *= gain
    for action in result:
        checked_action(action, bounds)
    return result


class ActionLedger:
    def __init__(self, path, limit, deadline, now=time.time):
        self.path, self.limit, self.deadline, self.now = path, limit, deadline, now
        self.count = 0

    def use(self, stream, phase, action):
        if self.now() >= self.deadline or self.count >= self.limit:
            raise TimeoutError("Branching action or collection deadline reached")
        self.count += 1
        # Reserve and flush before calling env.step, including a failed call.
        stream.write(json.dumps(dict(count=self.count, phase=phase, action=action.tolist())) + "\n")
        stream.flush()


def compare(a, b, tolerance):
    if (a["truth"] != b["truth"] or a["done"] != b["done"]
            or a["camera_sha256"] != b["camera_sha256"]):
        raise ValueError("Replay predicate, terminal or exact-camera mismatch")
    for field, atol in (("state", tolerance["state_atol"]), ("proprio", tolerance["proprio_atol"])):
        x, y = np.asarray(a[field]), np.asarray(b[field])
        if x.shape != y.shape or not np.allclose(x, y, atol=atol, rtol=0):
            raise ValueError(f"Replay {field} mismatch")


def contact(env, robot_geoms, object_geoms):
    sim = env.sim
    for index in range(sim.data.ncon):
        pair = sim.data.contact[index]
        a, b = sim.model.geom_id2name(pair.geom1), sim.model.geom_id2name(pair.geom2)
        if (a in robot_geoms and b in object_geoms) or (b in robot_geoms and a in object_geoms):
            return True
    return False


def run_trial(plan, task, trial, state, make, observe, seed, dummy, policy, output,
              deadline, *, integrity=False):
    terms = None
    limit = (3 + int(integrity)) * (plan["settle"] + plan["anchor_cap"] + plan["horizon"])
    ledger = ActionLedger(output / "actions.jsonl", limit, deadline)
    tolerance = plan["replay"]
    result = dict(task=task, trial=trial, status="interrupted", branches={}, integrity="not_required",
                  state_sha256=sha(np.ascontiguousarray(state).tobytes()))
    snapshots = []
    native_actions = []
    timing = {label: dict(reset_seconds=0.0, settling_seconds=0.0, prefix_replay_seconds=0.0,
                          execution_seconds=0.0, execution_overhead_seconds=0.0,
                          integrity_suffix_seconds=0.0,
                          inference_seconds=0.0, model_calls=0, cached_anchor_uses=0)
              for label in ("discovery", *BRANCHES, "integrity")}
    anchor = None
    first = None
    contact_verified = False

    @contextmanager
    def fresh(label):
        nonlocal terms, robot_geoms, object_geoms
        reset_started = time.monotonic()
        seed(plan["seed"])
        env, instruction = make()
        try:
            terms = verify_terms(task, env.env.parsed_problem["goal_state"])
            bounds = controller_bounds(env)
            robot = env.env.robots[0]
            robot_geoms = set(robot.robot_model.contact_geoms) | set(robot.gripper.contact_geoms)
            objects = {name for _, *names in terms for name in names}
            # Task objects and articulated fixture geoms inherit these BDDL instance prefixes.
            model = env.sim.model
            candidates = [model.geom_id2name(i) for i in range(model.ngeom)]
            prefixes = set(objects)
            for name in objects:
                if "_region" in name:
                    prefixes.add(name.split("_bottom_region")[0])
            object_geoms = {name for name in candidates if name and
                            any(name.startswith(prefix) for prefix in prefixes)}
            if not robot_geoms or not object_geoms:
                raise ValueError("Cannot identify robot and task-object contact geometry")
            env.reset()
            obs = env.set_init_state(state.copy())
            timing[label]["reset_seconds"] += time.monotonic() - reset_started
            yield env, instruction, bounds, obs
        finally:
            env.close()

    def step(env, bounds, action, phase, *, settling=False, already_seeded=False):
        started = time.monotonic()
        a = checked_action(action, bounds)
        if not already_seeded:
            seed(plan["step_seed"])
        ledger.use(actions_stream, phase, a)
        execution_started = time.monotonic()
        obs, _, done, _ = env.step(a.tolist())
        execution_elapsed = time.monotonic() - execution_started
        if settling:
            return obs, bool(done)
        parsed = observe(obs)
        validate_observation(parsed)
        truth = [bool(env.env._eval_predicate(term)) for term in terms]
        if all(truth) != bool(done):
            raise ValueError("Predicate and benchmark outcomes disagree")
        sim = env.sim
        vector = np.concatenate((sim.get_state().flatten(), sim.data.qacc_warmstart,
                                 sim.data.ctrl, sim.data.act))
        if not np.isfinite(vector).all():
            raise ValueError("Nonfinite simulator replay state")
        record = dict(done=bool(done), truth=truth, state=vector.tolist(),
                      proprio=parsed["proprio"].tolist(),
                      camera_sha256=[sha(np.ascontiguousarray(parsed[v]).tobytes()) for v in VIEWS],
                      contact=contact(env, robot_geoms, object_geoms),
                      diagnostics=[diagnostic(env.env, term) for term in terms])
        trace.write(json.dumps(dict(phase=phase, record=record), allow_nan=False) + "\n")
        trace.flush()
        if phase in timing and phase != "integrity":
            timing[phase]["execution_seconds"] += execution_elapsed
            timing[phase]["execution_overhead_seconds"] += time.monotonic() - started - execution_elapsed
        return obs, record

    def settle(env, bounds, obs, label):
        started = time.monotonic()
        for _ in range(plan["settle"]):
            obs, done = step(env, bounds, dummy(), label + "_settle", settling=True)
            if done:
                raise ValueError("Benchmark completed during settling")
        if env.check_success():
            raise ValueError("Unexpected successful post-settle state")
        timing[label]["settling_seconds"] += time.monotonic() - started
        return obs

    def query(obs, instruction, bounds, label, future=False):
        if time.time() >= deadline:
            raise TimeoutError("Policy query deadline reached")
        seed(plan["step_seed"])
        parsed = observe(obs)
        validate_observation(parsed)
        inference_started = time.monotonic()
        timing[label]["model_calls"] += 1
        try:
            prediction = policy.predict_action(parsed, instruction, return_future=future)
        finally:
            timing[label]["inference_seconds"] += time.monotonic() - inference_started
        actions, forecast = prediction if future else (prediction, None)
        validate_prediction(actions, forecast)
        chunk = np.stack([checked_action(a, bounds) for a in actions])
        return chunk, forecast

    def outcome(records, start):
        end = records[-1]
        return dict(success=end["done"], actions=len(records), truth=end["truth"],
                    terminal_action=start + len(records) if end["done"] else None,
                    decision_end=records[min(plan["chunk"], len(records)) - 1]["diagnostics"],
                    final_diagnostics=end["diagnostics"])

    def replay(env, bounds, obs, through, label, *, start=0):
        started = time.monotonic()
        for i, action in enumerate(native_actions[start:through], start=start):
            obs, record = step(env, bounds, action, label)
            compare(snapshots[i], record, tolerance)
        key = "integrity_suffix_seconds" if start else "prefix_replay_seconds"
        timing[label.removesuffix("_prefix")][key] += time.monotonic() - started
        return obs

    def alternative(name):
        with fresh(name) as (env, instruction, bounds, obs):
            if not all(np.array_equal(a, b) for a, b in zip(anchor_bounds, bounds)):
                raise ValueError("Replay controller bounds changed")
            obs = settle(env, bounds, obs, name)
            obs = replay(env, bounds, obs, anchor, name + "_prefix")
            chunk = attenuate(proposal, plan["gain"], bounds) if name == "attenuated" else proposal
            timing[name]["cached_anchor_uses"] = 1
            records = []
            for offset in range(plan["horizon"]):
                queried = False
                if offset == plan["replan"] and name == "replan":
                    chunk, _ = query(obs, instruction, bounds, name)
                    queried = True
                elif offset >= plan["chunk"] and offset % plan["chunk"] == 0:
                    chunk, _ = query(obs, instruction, bounds, name)
                    queried = True
                index = offset % plan["chunk"]
                if name == "replan" and plan["replan"] <= offset < plan["chunk"]:
                    index -= plan["replan"]
                obs, record = step(env, bounds, chunk[index], name, already_seeded=queried)
                records.append(record)
                if record["done"]:
                    break
            return outcome(records, anchor)

    robot_geoms, object_geoms = set(), set()
    started = time.monotonic()
    try:
        with ledger.path.open("x") as actions_stream, (output / "trace.jsonl").open("x") as trace:
            with fresh("discovery") as (env, instruction, bounds, obs):
                result["action_bounds"] = [axis.tolist() for axis in bounds]
                obs = settle(env, bounds, obs, "discovery")
                term = 1 if task == 3 else 0
                if env.env._eval_predicate(terms[term]):
                    first = 0
                for index in range(plan["anchor_cap"] + plan["horizon"]):
                    if anchor is None and index % plan["chunk"] == 0:
                        if first is not None and index >= first + plan["anchor_delay"]:
                            anchor = index
                        elif index >= plan["anchor_cap"]:
                            break
                    if anchor is not None and index == anchor + plan["horizon"]:
                        break
                    if index % plan["chunk"] == 0:
                        label = "discovery" if anchor is None else "native"
                        chunk, forecast = query(obs, instruction, bounds, label, future=index == anchor)
                        if index == anchor:
                            proposal, anchor_bounds = chunk.copy(), bounds
                            np.savez(output / "native_forecast.npz", actions=proposal,
                                     latents=forecast.detach().cpu().numpy(), anchor=anchor,
                                     **{f"current_{v}": observe(obs)[v] for v in VIEWS})
                    action = chunk[index % plan["chunk"]]
                    phase = "discovery" if anchor is None else "native"
                    obs, record = step(env, bounds, action, phase, already_seeded=index % plan["chunk"] == 0)
                    native_actions.append(action)
                    snapshots.append(record)
                    if first is None and record["truth"][term]:
                        first = index + 1
                    if anchor is not None and index + 1 == anchor + plan["chunk"]:
                        np.savez(output / "native_forecast_endpoint.npz", action=index + 1,
                                 **{v: observe(obs)[v] for v in VIEWS})
                    if record["done"]:
                        break
                result.update(first_attainment=first, anchor=anchor,
                              discovery_actions=len(native_actions) if anchor is None else anchor)
            if anchor is None:
                result["status"] = ("terminal_before_anchor" if snapshots[-1]["done"]
                                    else "anchor_unreached")
                return result
            result["branches"]["native"] = outcome(snapshots[anchor:], anchor)
            result["native_forecast_status"] = ("aligned" if len(snapshots) >= anchor + plan["chunk"]
                                                else "censored")
            if integrity:
                with fresh("integrity") as (env, _, bounds, obs):
                    obs = settle(env, bounds, obs, "integrity")
                    obs = replay(env, bounds, obs, anchor, "integrity")
                    replay(env, bounds, obs, len(native_actions), "integrity", start=anchor)
                contact_verified = any(s["contact"] for s in snapshots[anchor:])
                if not contact_verified:
                    raise ValueError("Integrity replay lacked robot/task-object contact after the anchor")
                result["integrity"] = "passed"
            for name in BRANCHES[1:]:
                result["branches"][name] = alternative(name)
            result["status"] = "completed"
            return result
    finally:
        result.update(actions_attempted=ledger.count, timing=timing,
                      logical_queries={label: values["model_calls"] + values["cached_anchor_uses"]
                                       for label, values in timing.items() if label != "integrity"},
                      integrity_contact=contact_verified, elapsed_seconds=time.monotonic() - started)
        write_json(output / "trial.json", result)


def verified_states(suite, plan, task):
    from libero.libero import get_libero_path

    definition = suite.get_task(task)
    pins = plan["tasks"][str(task)]
    state_file = Path(get_libero_path("init_states")) / definition.problem_folder / definition.init_states_file
    bddl = Path(get_libero_path("bddl_files")) / definition.problem_folder / definition.bddl_file
    if (sha(state_file.read_bytes()) != pins["state_file_sha256"]
            or sha(bddl.read_bytes()) != pins["bddl_sha256"]):
        raise ValueError("Input file differs from frozen manifest")
    states = suite.get_task_init_states(task)
    hashes = verify_states(task, state_file, states)
    selected = pins["selected"]
    if len(set(hashes[:13])) != 13 or any(hashes[int(i)] != h for i, h in selected.items()):
        raise ValueError("Start hashes differ from frozen manifest")
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--task", type=int)
    parser.add_argument("--trial", type=int)
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--integrity", action="store_true")
    args = parser.parse_args()
    plan = manifest()
    from smolwam.envs.libero import (NUM_STEPS_WAIT, benchmark_suite, dummy_action, make_env,
                                    policy_observation, seed_everything)
    from smolwam.eval_libero import SEED

    if SEED != plan["seed"] or NUM_STEPS_WAIT != plan["settle"]:
        raise ValueError("Pinned upstream seed/settling changed")
    suite = benchmark_suite(plan["suite"])
    if args.verify_only:
        for task in (3, 4):
            verified_states(suite, plan, task)
        write_json(args.out / "branching-pins.json", dict(manifest_sha256=MANIFEST_SHA256, cases=plan["cases"]))
        return
    if (dict(task=args.task, trial=args.trial) not in plan["cases"] or args.deadline is None
            or not math.isfinite(args.deadline) or args.deadline <= time.time()):
        parser.error("Expected a frozen case and a live collection deadline")
    states = verified_states(suite, plan, args.task)
    from smolwam import SmolWAM
    from smolwam.hub import TEXT_CACHE_FILE, resolve_model_dir
    from smolwam.text import TextCache

    definition = suite.get_task(args.task)
    if definition.language not in TextCache.load(resolve_model_dir("/inputs/model") / TEXT_CACHE_FILE):
        raise ValueError("Branching case is missing cached text")
    policy = SmolWAM.from_pretrained("/inputs/model", device="cuda", dtype="bf16")
    run_trial(plan, args.task, args.trial, np.asarray(states[args.trial]), lambda: make_env(definition),
              policy_observation, seed_everything, dummy_action, policy, args.out, args.deadline,
              integrity=args.integrity)


if __name__ == "__main__":
    main()
