"""Read-only instrumentation for the approved LIBERO-10 diagnostic sample."""

import hashlib
from pathlib import Path
import time

from driver import Observer, validate_observation, validate_prediction, write_json

TASKS = {
    3: ("e98ded151f64a036c74c872336dd09b968c379f3c9db7bc333aba37e7c235b86",
        (("close", "white_cabinet_1_bottom_region"),
         ("in", "akita_black_bowl_1", "white_cabinet_1_bottom_region"))),
    4: ("b6f20784b381c75d715f4fdaadda1fb460cbe24adcbad76f381a009419b8474e",
        (("on", "porcelain_mug_1", "plate_1"), ("on", "white_yellow_mug_1", "plate_2"))),
    8: ("44f992e911c84a1340589510ecdaf947a4872966f7678c8364d8bb5d13dc4dac",
        (("on", "moka_pot_1", "flat_stove_1_cook_region"),
         ("on", "moka_pot_2", "flat_stove_1_cook_region"), ("turnon", "flat_stove_1"))),
}
CASES = tuple(("libero_10", task, index) for index in range(1, 9) for task in TASKS)
VIEWS = ("wrist_image", "primary_image")


def verify_states(task, state_file, states):
    import numpy as np

    if hashlib.sha256(state_file.read_bytes()).hexdigest() != TASKS[task][0] or len(states) != 50:
        raise ValueError(f"Unexpected initial-state file for task {task}")
    hashes = [hashlib.sha256(np.ascontiguousarray(state).tobytes()).hexdigest() for state in states]
    if len(set(hashes[1:9])) != 8:
        raise ValueError(f"Repeated selected initial condition for task {task}")
    return hashes


def verify_manifest(suite):
    from libero.libero import get_libero_path

    result = []
    anchor = None
    for task in TASKS:
        definition = suite.get_task(task)
        path = Path(get_libero_path("init_states")) / definition.problem_folder / definition.init_states_file
        hashes = verify_states(task, path, suite.get_task_init_states(task))
        from libero.libero.envs import bddl_utils
        bddl = Path(get_libero_path("bddl_files")) / definition.problem_folder / definition.bddl_file
        verify_terms(task, bddl_utils.robosuite_parse_problem(str(bddl))["goal_state"])
        if task == 3:
            anchor = hashes[0]
        result.extend(dict(task=task, trial=i, state_sha256=hashes[i]) for i in range(1, 9))
    return dict(anchor_state_sha256=anchor, cases=sorted(result, key=lambda row: (row["trial"], row["task"])))


def verify_terms(task, goal_state):
    terms = tuple(tuple(term) for term in goal_state)
    # Dispatch in LIBERO uses case-insensitive predicate names.
    normalized = tuple((term[0].lower(), *term[1:]) for term in terms)
    if normalized != TASKS[task][1]:
        raise ValueError(f"Unexpected BDDL goals for task {task}: {terms}")
    return terms


def outcomes(task, truth):
    official = all(truth)
    instructed = all(truth[:2]) if task == 8 else official
    if task != 8 or official:
        disposition = None
    elif instructed:
        disposition = "stove_only"
    else:
        disposition = "placement_only" if truth[2] else "both_unmet"
    return dict(official_success=official, instruction_complete=instructed, task8_failure=disposition)


def diagnostic(env, term):
    import numpy as np

    predicate, name, *objects = term
    state = env.object_states_dict[name]
    if not objects:
        if state.object_state_type == "site":
            joints = env.object_sites_dict[name].joints
            return {"joint_qpos": {j: float(env.sim.data.get_joint_qpos(j)) for j in joints}}
        return {"joint_qpos": [float(q) for q in state.get_joint_state()]}
    target = objects[0]
    other = env.object_states_dict[target]
    pos = np.asarray(state.get_geom_state()["pos"])
    target_pos = np.asarray(other.get_geom_state()["pos"])
    result = dict(position=pos.tolist(), target_position=target_pos.tolist(),
                  displacement=(pos - target_pos).tolist())
    if other.object_state_type == "site":
        matrix = np.asarray(env.sim.data.get_site_xmat(target)).reshape(3, 3)
        size = np.asarray(env.object_sites_dict[target].size)
        result.update(site_matrix=matrix.tolist(), site_size=size.tolist())
        if predicate.lower() == "in":
            half = np.abs(matrix @ size)
            lower = target_pos - half
            lower[2] -= .01
            result["containment_margin"] = np.minimum(pos - lower, target_pos + half - pos).tolist()
    return result


class Capture(Observer):
    def __init__(self, policy, environment, task, settle, *, horizon=16):
        super().__init__(policy, environment, horizon, (), validate=True)
        self.task = task
        self.settle = settle
        self.truth_env = environment.env
        self.terms = verify_terms(task, self.truth_env.parsed_problem["goal_state"])
        self.trace = []
        self.queries = []
        self.clock_origin = time.monotonic()

    def step(self, action):
        transition = super().step(action)
        index = len(self.actions) - self.settle
        if index == 0:
            self.clock_origin = time.monotonic()
        if index >= 0:
            truth = []
            diagnostics = []
            for term in self.terms:
                values = diagnostic(self.truth_env, term)
                diagnostics.append(values)
                if term[0].lower() == "turnon":
                    # LIBERO's turn_on also writes burner visualization state.
                    stove = self.truth_env.get_object(term[1])
                    threshold = min(stove.object_properties["articulation"]["default_turnon_ranges"])
                    truth.append(any(q >= threshold for q in values["joint_qpos"]))
                else:
                    truth.append(bool(self.truth_env._eval_predicate(term)))
            if all(truth) != bool(transition[2]):
                raise ValueError("Individual predicates disagree with official termination")
            self.trace.append(dict(action=index, elapsed_s=time.monotonic() - self.clock_origin, truth=truth,
                                   diagnostics=diagnostics))
        return transition

    def predict_action(self, observation, instruction):
        import numpy as np

        validate_observation(observation)
        self.calls += 1
        query_elapsed = time.monotonic() - self.clock_origin
        actions, forecast = self.policy.predict_action(observation, instruction, return_future=True)
        validate_prediction(actions, forecast)
        self.queries.append(dict(query=self.calls, action=len(self.actions) - self.settle, elapsed_s=query_elapsed,
                                 observation={k: np.asarray(observation[k]).copy()
                                              for k in (*VIEWS, "proprio")},
                                 proposed=np.asarray(actions).tolist(), latent=forecast.detach().cpu()))
        return actions

    def finish(self, out, frames, success):
        import imageio.v2 as imageio
        import numpy as np
        import torch
        from smolwam.preprocessing import preprocess_env_frame

        count = len(self.actions) - self.settle
        if len(frames) != count or len(self.trace) != count + 1 or not self.queries:
            raise ValueError("Trace, query or video indexing mismatch")
        if all(self.trace[-1]["truth"]) != success:
            raise ValueError("Terminal predicate mismatch")
        data = out / "queries"
        data.mkdir()
        rows = []
        for i, row in enumerate(self.queries):
            t = row["action"]
            if t != i * self.horizon:
                raise ValueError("Upstream query schedule changed")
            executed = self.actions[self.settle + t:self.settle + t + self.horizon]
            if executed != row["proposed"][:len(executed)]:
                raise ValueError("Proposed chunk differs from executed actions")
            obs = row["observation"]
            stem = str(row["query"])
            np.savez_compressed(data / f"{stem}-observation.npz", **obs)
            row["proprio"] = obs["proprio"].tolist()
            if row["query"] % 2:
                with torch.inference_mode():
                    forecast = self.policy.decode_future(row["latent"].to("cuda"))
                for view in VIEWS:
                    imageio.imwrite(data / f"{stem}-forecast-{view}.png", forecast[view])
                    imageio.imwrite(data / f"{stem}-current-{view}.png", preprocess_env_frame(obs[view]))
            np.save(data / f"{stem}-latent.npy", row["latent"].numpy(),
                    allow_pickle=False)
            endpoint = t + self.horizon if t + self.horizon <= count else None
            if endpoint is not None:
                imageio.imwrite(data / f"{stem}-actual.png", frames[endpoint - 1])
            rows.append(dict(query=row["query"], action=t, elapsed_s=row["elapsed_s"], endpoint=endpoint,
                             proposed=row["proposed"], proprio=row["proprio"]))
        summary = outcomes(self.task, self.trace[-1]["truth"])
        summary["first_official"] = next((r["action"] for r in self.trace if all(r["truth"])), None)
        summary["first_instruction"] = next((r["action"] for r in self.trace
                                              if outcomes(self.task, r["truth"])["instruction_complete"]), None)
        write_json(out / "trace.json", {"terms": self.terms, "steps": self.trace, "outcomes": summary})
        write_json(out / "queries.json", rows)
