"""Local fixtures only; no simulator, model or cloud execution."""

import json
from pathlib import Path
import time

import numpy as np
import pytest

from driver import write_json
from p2_capture import CASES, TASKS, outcomes
from p2_preflight import parity, projection
from p2_review import export_next, loss_events, score_events, stagnation_candidates
from session import execute, stage


def test_fixed_manifest_and_stove_outcomes():
    assert len(set(CASES)) == 24
    assert CASES[:3] == (("libero_10", 3, 1), ("libero_10", 4, 1), ("libero_10", 8, 1))
    assert tuple(k[2] for k in CASES if k[1] == 3) == tuple(range(1, 9))
    assert outcomes(8, [True, True, False]) == dict(
        official_success=False, instruction_complete=True, task8_failure="stove_only")
    assert outcomes(8, [True, False, True])["task8_failure"] == "placement_only"
    assert outcomes(8, [True, False, False])["task8_failure"] == "both_unmet"
    assert outcomes(8, [True, True, True])["official_success"]


def test_parity_and_fit():
    record = dict(suite="libero_10", task=3, trial=0, seed=195, state_sha256="file",
                  selected_state_sha256="state", success=False, termination="step_limit",
                  steps_including_settle=11, model_calls=1, actions=[[0] * 6 + [1]])
    parity(record, dict(record, actions=[[1e-7] * 6 + [1]]))
    with pytest.raises(ValueError):
        parity(record, dict(record, actions=[[0] * 6 + [-1]]))
    with pytest.raises(ValueError):
        parity(record, dict(record, selected_state_sha256="other"))
    assert projection(520, 20, 2, 1024, 3000)["case_seconds"] == 27
    with pytest.raises(TimeoutError):
        projection(10, 20, 2, 1024, 3000)
    with pytest.raises(TimeoutError):
        projection(520, 20, 2, 100 * 1024**2, 3000)


def test_packet_export_cannot_advance_without_score_or_export_future_state(tmp_path):
    raw = tmp_path / "raw"
    data = raw / "queries"
    data.mkdir(parents=True)
    write_json(raw / "episode.json", dict(instruction="move bowl", actions=[[i] for i in range(40)],
                                          success=False, termination="secret"))
    write_json(raw / "queries.json", [
        dict(query=i + 1, action=i * 16, endpoint=e, proposed=[[i]] * 16, proprio=[i])
        for i, e in enumerate((16, 32, None))
    ])
    for query in (1, 2, 3):
        for view in ("primary_image", "wrist_image"):
            for kind in ("current", "forecast", "actual"):
                (data / f"{query}-{kind}-{view}.png").write_bytes(kind.encode())
        np.savez(data / f"{query}-observation.npz", wrist_image=np.zeros((4, 4, 3), np.uint8),
                 primary_image=np.zeros((4, 4, 3), np.uint8), privileged=np.ones(1))
    ledger = tmp_path / "private"
    first = tmp_path / "first"
    token = export_next(raw, ledger, first, "persistence")
    assert (first / "future-slot-primary_image.png").read_bytes() == b"current"
    assert sorted(p.name for p in first.iterdir()) == [
        "current-primary_image.png", "current-wrist_image.png", "future-slot-primary_image.png",
        "future-slot-wrist_image.png", "packet.json"]
    assert set(json.loads((first / "packet.json").read_text())) == {
        "id", "instruction", "actions", "proposed", "proprio", "history_count"}
    with pytest.raises(ValueError):
        export_next(raw, ledger, tmp_path / "second", "persistence")
    with pytest.raises(ValueError):
        export_next(raw, ledger, tmp_path / "second", "forecast",
                    dict(id=token, predicate_loss=1, stagnation=0))
    second = tmp_path / "second"
    export_next(raw, ledger, second, "persistence", dict(id=token, predicate_loss=1, stagnation=0))
    assert not list(second.glob("*actual*"))
    assert len(json.loads((second / "packet.json").read_text())["actions"]) == 32


def test_censoring_unsampled_and_missed_are_distinct():
    trace = dict(terms=TASKS[3][1], steps=[
        dict(truth=[not (5 <= i <= 8 or 20 <= i <= 24 or i == 38), False]) for i in range(39)])
    events = loss_events(trace)
    assert [(e["onset"], e.get("recovery")) for e in events] == [(5, 9), (20, 25), (38, None)]
    rows = [dict(query=1, action=0, endpoint=16), dict(query=2, action=16, endpoint=32),
            dict(query=3, action=32, endpoint=None)]
    result = score_events(events, rows, {1: dict(predicate_loss=0)}, "predicate_loss")
    assert [r["status"] for r in result["events"]] == ["missed", "unsampled"]
    assert not stagnation_candidates(trace)
    assert stagnation_candidates(dict(steps=[dict(truth=[False, True])] * 33)) == [(0, 32)]


def test_timing_stop_preserves_all_case_dispositions(tmp_path):
    durable = tmp_path / "durable"
    durable.mkdir()
    with pytest.raises(RuntimeError, match="Incomplete"):
        execute("model", tmp_path / "out", str(durable), time.time() + 1500,
                lambda *args: pytest.fail("No case fits the projected window"), stage,
                p2=True, timing={"case_seconds": 50})
    cases = json.loads((tmp_path / "out/metadata/cases.json").read_text())
    assert len(cases) == 24 and {x["status"] for x in cases} == {"unattempted"}
    assert (durable / "final.receipt.json").is_file()


def test_stage_enforces_cap_before_publication(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_json(raw / "test.json", {"record": 1})
    with pytest.raises(RuntimeError, match="budget"):
        stage(raw, str(tmp_path / "unused"), tmp_path, "limit", time.time() + 60, max_bytes=1)
    assert not (tmp_path / "unused").exists()


def test_terminal_index_arithmetic_keeps_exact_endpoint():
    rows = [dict(query=1, action=0, endpoint=16)]
    r = score_events([dict(family="predicate_loss", onset=16)], rows,
                     {1: dict(predicate_loss=2)}, "predicate_loss")
    assert r["events"][0]["lead_actions"] == 16


def test_p2_release_restores_exact_anchor_before_creating_gate(tmp_path, monkeypatch):
    import io
    import hashlib
    import tarfile
    from recovery_gate import publish_release

    target = "gs://bucket/runs/psl-p2a-test"
    run = "psl-p2a-test"
    challenge = dict(run_id=run, nonce="n", expires=int(time.time()) + 600)
    anchor = b"private anchor fixture"
    anchor_receipt = dict(artifact=target + "/p2-anchor.tar.gz", generation="55",
                          sha256=hashlib.sha256(anchor).hexdigest(), bytes=len(anchor))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        files = {
            "challenge.json": json.dumps(challenge).encode(),
            "p2-preflight.json": json.dumps(dict(parity="passed", receipt=anchor_receipt,
                                                case_seconds=20, deadline=time.time() + 2000)).encode(),
            "p2-manifest.json": json.dumps(dict(cases=[dict(task=t, trial=i) for _, t, i in CASES])).encode(),
        }
        files.update({name: b"\x89PNG\r\n\x1a\n" for name in
                      ("primary_image.png", "wrist_image.png", "sample_forecast.png")})
        for name, value in files.items():
            member = tarfile.TarInfo("./" + name)
            member.size = len(value)
            archive.addfile(member, io.BytesIO(value))
    bundle = buf.getvalue()
    order = []

    def cloud(cmd, timeout):
        if cmd[2] == "cat":
            return json.dumps(dict(artifact=target + "/preflight.tar.gz", generation="44",
                                   bytes=len(bundle), sha256=hashlib.sha256(bundle).hexdigest())).encode()
        order.append(cmd[3])
        if cmd[3].endswith("#44"):
            Path(cmd[4]).write_bytes(bundle)
        elif cmd[3].endswith("#55"):
            Path(cmd[4]).write_bytes(anchor)
        return b""

    monkeypatch.setattr("recovery_gate.subprocess.check_output", cloud)
    with pytest.raises(ValueError, match="restore mismatch"):
        previous = anchor
        anchor = b"wrong bytes"
        publish_release(target, run)
    assert "--if-generation-match=0" not in order
    anchor = previous
    publish_release(target, run)
    assert order[-2:] == [target + "/p2-anchor.tar.gz#55", "--if-generation-match=0"]


def test_all_p2_negative_outcomes_still_complete_the_fixed_sample(tmp_path):
    attempted = []

    def run(model, key, location, timeout, forecast):
        attempted.append(key)
        write_json(location / "episode.json", dict(suite=key[0], task=key[1], trial=key[2],
                                                   success=False, forecast_status="not_requested"))
        write_json(location / "trace.json", [])
        write_json(location / "queries.json", [])
        (location / "rollout.mp4").write_bytes(b"fixture")

    out = tmp_path / "out"
    execute("model", out, "unused", time.time() + 3540, run, lambda *args: None,
            p2=True, timing={"case_seconds": 30})
    assert attempted == list(CASES)
    assert all(case["status"] == "completed" for case in
               json.loads((out / "metadata/cases.json").read_text()))


def test_matched_review_drops_unpaired_scores_and_separates_stove_events():
    from p2_review import score_matched

    rows = [dict(query=1, action=0, endpoint=16), dict(query=3, action=32, endpoint=48)]
    events = [dict(family="predicate_loss", onset=8, term=2, recovery=12),
              dict(family="predicate_loss", onset=40, term=0)]
    left = {1: dict(predicate_loss=2), 3: dict(predicate_loss=2)}
    right = {1: dict(predicate_loss=0)}
    result = score_matched(events, rows, left, right, "predicate_loss", task=8)
    assert result["unmatched_queries"] == [3]
    assert result["persistence"]["negatives"] == result["forecast"]["negatives"] == 1
    assert result["persistence"]["events"][0]["status"] == "unscored"
    stove = score_matched(events, rows, left, right, "predicate_loss", task=8, scope="stove")
    assert stove["persistence"]["events"][0]["status"] == "warned"
    assert stove["forecast"]["events"][0]["status"] == "missed"


def test_capture_composed_saves_aligned_terminal_arrays(tmp_path, monkeypatch):
    from contextlib import nullcontext
    import sys
    from types import SimpleNamespace
    from p2_capture import Capture, VIEWS

    class Latent:
        def __init__(self):
            self.values = np.full((2, 16, 28, 28), 0.1234567, dtype=np.float32)
            self.shape = self.values.shape

        def isfinite(self):
            return np.isfinite(self.values)

        def detach(self):
            return self

        cpu = detach

        def to(self, device):
            assert device == "cuda"
            return self

        def numpy(self):
            return self.values

    actions = np.tile([0., 0., 0., 0., 0., 0., -1.], (16, 1))
    latent = Latent()
    observation = {view: np.broadcast_to(np.arange(256, dtype=np.uint8)[None, :, None],
                                         (256, 256, 3)).copy() for view in VIEWS}
    observation["proprio"] = np.zeros(9)

    class Environment:
        index = -1

        def __init__(self):
            self.env = SimpleNamespace(parsed_problem={"goal_state": TASKS[3][1]},
                                       _eval_predicate=lambda term: self.index >= (16 if term[0] == "close" else 8))

        def step(self, action):
            self.index += 1
            return observation, 0, self.index == 16, {}

    policy = SimpleNamespace(predict_action=lambda obs, instruction, return_future: (actions, latent),
                             decode_future=lambda values: {view: observation[view] for view in VIEWS})
    imageio = SimpleNamespace(imwrite=lambda path, value: np.save(str(path) + ".npy", value))
    monkeypatch.setitem(sys.modules, "imageio", SimpleNamespace(v2=imageio))
    monkeypatch.setitem(sys.modules, "imageio.v2", imageio)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setitem(sys.modules, "smolwam.preprocessing",
                        SimpleNamespace(preprocess_env_frame=lambda image: image))
    monkeypatch.setattr("p2_capture.diagnostic", lambda env, term: {"stub": term[0]})
    capture = Capture(policy, Environment(), task=3, settle=1)
    capture.step(actions[0].tolist())
    assert capture.predict_action(observation, "bowl") is actions
    frames = []
    for i, action in enumerate(actions, 1):
        _, _, terminal, _ = capture.step(action.tolist())
        assert terminal == (i == 16)
        frames.append(np.full((1, 1, 3), i, dtype=np.uint8))
    capture.finish(tmp_path, frames, success=True)
    trace = json.loads((tmp_path / "trace.json").read_text())
    assert [row["action"] for row in trace["steps"]] == list(range(17))
    assert trace["steps"][8]["truth"] == [False, True]
    assert trace["steps"][-1]["truth"] == [True, True]
    query, = json.loads((tmp_path / "queries.json").read_text())
    assert query["endpoint"] == 16 and query["proposed"] == actions.tolist()
    arrays = tmp_path / "queries"
    with np.load(arrays / "1-observation.npz", allow_pickle=False) as saved:
        assert np.array_equal(saved["primary_image"], observation["primary_image"])
    saved_latent = np.load(arrays / "1-latent.npy", allow_pickle=False)
    assert saved_latent.dtype == np.float32 and np.array_equal(saved_latent, latent.values)
    assert np.array_equal(np.load(arrays / "1-actual.png.npy"), frames[-1])


def test_oversized_case_preserves_diagnostics_and_stops(tmp_path):
    from session import ArtifactBudgetExceeded

    durable = tmp_path / "durable"
    durable.mkdir()
    attempted = []

    def run(model, key, location, timeout, forecast):
        attempted.append(key)
        write_json(location / "episode.json", dict(suite=key[0], task=key[1], trial=key[2],
                                                   success=False, forecast_status="not_requested"))
        write_json(location / "trace.json", [{"action": 0}])
        write_json(location / "queries.json", [])
        (location / "rollout.mp4").write_bytes(b"fixture")

    def preserve(path, target, scratch, name, deadline):
        cap = 1 if name == "libero_10-3-1" else None
        return stage(path, target, scratch, name, deadline, max_bytes=cap)

    with pytest.raises(ArtifactBudgetExceeded):
        execute("model", tmp_path / "out", str(durable), time.time() + 3540, run, preserve,
                p2=True, timing={"case_seconds": 30})
    assert attempted == [CASES[0]]
    assert (durable / "libero_10-3-1-essential.receipt.json").is_file()
    assert (durable / "final.receipt.json").is_file()
    cases = json.loads((tmp_path / "out/metadata/cases.json").read_text())
    assert cases[0]["artifact_status"] == "budget_exceeded"
    assert all(case["status"] == "unattempted" for case in cases[1:])
