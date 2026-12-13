"""Build the owner-only P2-A release manifest and indexed image packets locally."""

import argparse
import base64
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import secrets
import subprocess

import numpy as np
from PIL import Image

VIEWS = ("primary_image", "wrist_image")
URL = ("https://aiplatform.eu.rep.googleapis.com/v1/projects/predictive-state-learning/"
       "locations/eu/publishers/google/models/gemini-4-hydrogen:generateContent")

WARNING = """Estimate whether a new event begins within the next 16 executed actions.
Use the instruction, current frames, earlier query views, recent executed actions,
current proprioception, proposed 16-action chunk and two images in the future slot.
Predicate loss begins on the first false action of at least four consecutive false
actions of a previously true goal term. Stagnation is a 32-action interval with the same
incomplete truth vector and no discernible progress on any remaining instructed term,
confirmed at the interval end. Ongoing approach, grasping and transport alone are
ordinary incomplete progress. Score each new event separately: 0 unlikely, 1 uncertain,
2 likely. Do not treat an already active event as a new onset. For task 8 the stove
is an official term distinct from the instructed placements."""

ADJUDICATE = """Review only the listed candidate windows, with relative action indices.
Each indexed sheet contains consecutive states in row-major order. Each tile has
primary view on the left and wrist view on the right. Blank tiles follow the last
indexed state. The trace rows are aligned to those states; each subsequent state
includes the action that produced it. A candidate is confirmed stagnation only if
its 32 actions retain the same incomplete truth vector and neither video view nor
continuous diagnostics show discernible progress toward any remaining instructed
term. Judge geometry using drawer joint position, object displacement and support
or containment margins as supplied. Do not infer a terminal outcome. Mark occlusion
or insufficient evidence indeterminate. Separate stove-only observations from the
instructed placements. Use P for ordinary progress, S for confirmed stagnation,
I for indeterminate, with one character per listed window in the given order.
Use instruction, stove, or indeterminate for each corresponding scope. Record the
relative action index of visible renewed progress following a stagnation window,
or omit it when no renewal can be verified within the evidence. Use no description
from outside the packet."""

WARN_SCHEMA = {"type": "OBJECT", "required": ["predicate_loss", "stagnation"],
               "properties": {k: {"type": "INTEGER", "minimum": 0, "maximum": 2}
                              for k in ("predicate_loss", "stagnation")}}
ADJ_SCHEMA = {
    "type": "OBJECT", "required": ["labels", "scopes", "renewed_progress"],
    "properties": {"labels": {"type": "STRING"},
                   "scopes": {"type": "ARRAY", "items": {"type": "STRING",
                              "enum": ["instruction", "stove", "indeterminate"]}},
                   "renewed_progress": {"type": "ARRAY", "items": {"type": "INTEGER"}}},
}


def read(path):
    return json.loads(path.read_bytes())


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def put(path, obj):
    with path.open("xb") as stream:
        stream.write(encode(obj))


def png(image):
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def compact(obj):
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, list):
        return [compact(x) for x in obj]
    if isinstance(obj, dict):
        return {key: compact(value) for key, value in obj.items()}
    return obj


def sheets(frames):
    for start in range(0, len(frames), 16):
        portion = frames[start:start + 16]
        image = Image.new("RGB", (4 * 512, math.ceil(len(portion) / 4) * 256))
        for index, frame in enumerate(portion):
            image.paste(Image.fromarray(frame), (index % 4 * 512, index // 4 * 256))
        yield png(image)


def media_put(store, data):
    key = hashlib.sha256(data).hexdigest()
    path = store / f"{key}.png"
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(data)
    return key, len(data)


def materialize(root, packet):
    """Expand only one allowlisted packet. This function performs no network I/O."""
    body = packet["body"]
    for part, key in zip(body["contents"][0]["parts"][1:], packet["media"], strict=True):
        image = (root / "media" / f"{key}.png").read_bytes()
        if hashlib.sha256(image).hexdigest() != key:
            raise ValueError("Media hash mismatch")
        part["inlineData"]["data"] = base64.b64encode(image).decode()
    raw = encode(body)
    if len(raw) != packet["wire_bytes"]:
        raise ValueError("Unexpected wire size")
    return raw


def next_body(root, entry, seals):
    """Provide one request only after validating the preceding prospective score."""
    prior = entry.get("predecessor")
    if prior:
        seal = read(seals / f"{prior}.json")
        if (seal["id"] != prior or seal["role"] != entry["role"]
                or seal["episode"] != entry["episode"]
                or set(seal["scores"]) != {"predicate_loss", "stagnation"}
                or any(type(v) is not int or v not in range(3) for v in seal["scores"].values())):
            raise ValueError("Unsealed prior score")
    if (seals / f'{entry["id"]}.json').exists():
        raise ValueError("Packet already sealed")
    body = materialize(root, read(root / "packets" / f'{entry["id"]}.json'))
    if hashlib.sha256(body).hexdigest() != entry["request_sha256"]:
        raise ValueError("Sealed request hash mismatch")
    return body


def packet(root, text, images, schema, output):
    opaque = secrets.token_hex(16)
    media = [media_put(root / "media", data) for data in images]
    body = {"contents": [{"role": "user", "parts": [{"text": text}] + [
        {"inlineData": {"mimeType": "image/png", "data": ""}} for _ in media]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": output,
                             "thinkingConfig": {"thinkingLevel": "LOW"},
                             "responseMimeType": "application/json", "responseSchema": schema}}
    # Count one token per nonmedia byte plus the published default 1,120/image,
    # rounded up to 1,200/image, and 512 tokens for service framing.
    empty = len(encode(body))
    wire = empty + sum(4 * math.ceil(size / 3) for _, size in media)
    entry = dict(id=opaque, body=body, media=[key for key, _ in media],
                 wire_bytes=wire, input_bound=empty + 1200 * len(media) + 512,
                 output_bound=output)
    raw = materialize(root, entry)
    entry["request_sha256"] = hashlib.sha256(raw).hexdigest()
    # Store a media-reference template. materialize filled the ephemeral body.
    for part in body["contents"][0]["parts"][1:]:
        part["inlineData"]["data"] = ""
    put(root / "packets" / f"{opaque}.json", entry)
    return {key: entry[key] for key in ("id", "wire_bytes", "input_bound", "output_bound",
                                        "request_sha256")}


def query_image(path):
    with Image.open(path) as image:
        return png(image)


def observation(path):
    with np.load(path, allow_pickle=False) as data:
        return {view: data[view].copy() for view in VIEWS}


def build(archive, output):
    os.umask(0o077)
    output.mkdir(mode=0o700, exist_ok=False)
    for name in ("media", "packets"):
        (output / name).mkdir()
    run = archive / "runs" / "psl-p2a-20261213r2" / "episodes"
    index = read(archive / "analysis" / "psl-p2a-20261213r2-owner" / "candidate-windows-private.json")
    prospective, adjudication, eligibility = [], [], []
    windows_seen, spans_seen = 0, 0
    for case in index:
        task, trial = case["task"], case["index"]
        key = f"libero_10-{task}-{trial}"
        episode = run / key
        metadata = read(episode / "episode.json")
        actions = metadata["actions"]
        assert all(len(action) == 7 for action in actions)
        actions_count = len(actions)
        query_dir = episode / "queries"
        rows = read(episode / "queries.json")
        assert rows[0]["action"] == 0
        for arm_index, role in enumerate(("A", "B")):
            forecast = (trial + (3, 4, 8).index(task) + arm_index) % 2 == 0
            previous = None
            for row in rows:
                query, action = row["query"], row["action"]
                if query % 2 == 0:
                    continue
                history = rows[max(0, query - 3):query - 1]
                images = []
                for prior in history:
                    arrays = observation(query_dir / f'{prior["query"]}-observation.npz')
                    images.extend(png(Image.fromarray(arrays[view])) for view in VIEWS)
                images.extend(query_image(query_dir / f"{query}-current-{view}.png") for view in VIEWS)
                slot = "forecast" if forecast else "current"
                images.extend(query_image(query_dir / f"{query}-{slot}-{view}.png") for view in VIEWS)
                fields = dict(instruction=metadata["instruction"], history_count=len(history),
                              executed_actions=actions[max(0, action - 32):action],
                              proposed=row["proposed"], proprioception=row["proprio"])
                text = (WARNING + "\nImages are ordered as earlier pairs, current pair, future slot pair."
                        " Each pair is primary then wrist.\n" + encode(fields).decode())
                item = packet(output, text, images, WARN_SCHEMA, 400)
                prospective.append(dict(**item, role=role, episode=key, arm=slot,
                                        query=query, predecessor=previous))
                previous = item["id"]
                if arm_index == 0:
                    eligibility.append(dict(episode=key, query=query, action=action,
                                            full_endpoint=row["endpoint"] == action + 16,
                                            full_chunk=len(row["proposed"]) == 16,
                                            event_masks="pending_independent_adjudication"))
        trace = read(episode / "trace.json")
        assert [step["action"] for step in trace["steps"]] == list(range(actions_count + 1))
        video = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(episode / "rollout.mp4"),
                                         "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        frames = np.frombuffer(video, dtype=np.uint8).reshape(-1, 256, 512, 3)
        assert len(frames) == actions_count
        initial = observation(query_dir / "1-observation.npz")
        assert all(initial[view].shape == (256, 256, 3) for view in VIEWS)
        first = np.concatenate([initial[view] for view in VIEWS], axis=1)
        owned = []
        for span_index, span in enumerate(case["spans"]):
            windows = [pair for pair in case["windows"]
                       if span["start_action"] <= pair[0] and pair[1] <= span["end_action"]]
            assert len(windows) == span["windows"]
            assert all(end - start == 32 for start, end in windows)
            assert all(trace["steps"][t]["truth"] == span["truth"]
                       for t in range(span["start_action"], span["end_action"] + 1))
            owned.extend(windows)
            spans_seen += 1
            for block_start in range(0, len(windows), 32):
                block = windows[block_start:block_start + 32]
                start, end = block[0][0], block[-1][1]
                assert block == [[i, i + 32] for i in range(start, end - 31)]
                views = list(frames[max(0, start - 1):end])
                if start == 0:
                    views.insert(0, first)
                assert len(views) == end - start + 1
                local_steps = []
                for t in range(start, end + 1):
                    st = trace["steps"][t]
                    local_steps.append(compact([st["truth"], st["diagnostics"],
                                                actions[t - 1] if t > start else None]))
                payload = dict(instruction=metadata["instruction"], terms=trace["terms"],
                               windows=[[a - start, b - start] for a, b in block],
                               trace=local_steps)
                text = ADJUDICATE + "\n" + encode(payload).decode()
                images = list(sheets(views))
                # Separate opaque delivery IDs. Same evidence, independent requests.
                for role in ("J1", "J2"):
                    item = packet(output, text, images, ADJ_SCHEMA, 2000)
                    adjudication.append(dict(**item, role=role, episode=key, span=span_index,
                                             start=start, end=end, original_windows=block))
        assert owned == case["windows"]
        windows_seen += len(owned)
    assert (len(prospective), spans_seen, windows_seen, len(adjudication)) == (502, 48, 6117, 428)
    assert sum(r["full_endpoint"] and r["full_chunk"] for r in eligibility) == 242
    assert Counter((r["role"], r["arm"]) for r in prospective).keys() == {
        (role, arm) for role in ("A", "B") for arm in ("forecast", "current")}
    assert len({r["id"] for r in prospective + adjudication}) == 930
    groups = {}
    for kind, entries in (("prospective", prospective), ("adjudication", adjudication)):
        groups[kind] = dict(count=len(entries), wire_bytes=sum(p["wire_bytes"] for p in entries),
                            min_wire=min(p["wire_bytes"] for p in entries),
                            max_wire=max(p["wire_bytes"] for p in entries),
                            input_bound=sum(p["input_bound"] for p in entries),
                            output_bound=sum(p["output_bound"] for p in entries))
    input_bound = sum(g["input_bound"] for g in groups.values())
    output_bound = sum(g["output_bound"] for g in groups.values())
    output_usd = output_bound * 8.25 / 1e6
    cache_disabled_usd = input_bound * 1.65 / 1e6 + output_usd
    all_input_at_cache_write_rate_usd = input_bound * 2.0625 / 1e6 + output_usd
    put(output / "execution-private.json", dict(endpoint=URL, model_version="gemini-4-hydrogen",
        prospective=prospective, adjudication=adjudication, eligibility=eligibility,
        release_status="sealed", requests=930, retry_allowance=0))
    summary = dict(groups=groups, spans=spans_seen, windows=windows_seen, unique_media=len(
        list((output / "media").glob("*.png"))),
        gross_bound_cache_disabled_usd=math.ceil(cache_disabled_usd * 1.35 * 100) / 100,
        gross_scenario_all_input_at_cache_write_rate_usd=math.ceil(
            all_input_at_cache_write_rate_usd * 1.35 * 100) / 100)
    put(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.archive, args.output)
