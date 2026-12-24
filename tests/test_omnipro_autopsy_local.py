"""Local CPU unit & integration tests for omnipro_autopsy ($0 spend)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from omnipro_autopsy.constants import LOCAL_EXACT_TASKS
from omnipro_autopsy.metrics_and_traces import (
    causal_running_zscore,
    evaluate_sample_exact,
    exact_auprc,
    exact_auroc,
    parse_streaming_output_local,
    run_scoring_and_export,
    video_bootstrap_ci,
)
from omnipro_autopsy.microscope import compute_pix_diff_from_2fps, compute_trivial_audio_signals
from omnipro_autopsy.onestreamer_adapter import compute_phcm_keyword_recall, parse_proactive_tag
from omnipro_autopsy.slice_select import select_stratified_slice


def _make_synthetic_benchmark() -> list[dict]:
    records = []
    # Include an LLM-judge task sample that MUST be excluded
    records.append(
        {
            "id": "en_excluded_0",
            "task": "event_narration",
            "video_id": "vid_excluded",
            "video_path": "raw_videos/vid_excluded.mp4",
            "duration": 220.0,
            "audio_dependency": "none",
            "ground_truth": [{"trigger_time_sec": 190.0, "trigger_type": "visual", "response": "narrate"}],
        }
    )
    vid_counter = 0
    # 35 visual-only none, 30 long>=180s none, 30 visual+sound
    for group_i in range(35):
        for t in LOCAL_EXACT_TASKS:
            vid_counter += 1
            is_long = group_i < 8
            t_gt = 195.0 if is_long else 45.0
            records.append(
                {
                    "id": f"s_none_{vid_counter}",
                    "task": t,
                    "video_id": f"v_none_{vid_counter}",
                    "video_path": f"raw_videos/v_none_{vid_counter}.mp4",
                    "duration": 240.0 if is_long else 90.0,
                    "audio_dependency": "none",
                    "ground_truth": [
                        {
                            "trigger_time_sec": t_gt,
                            "trigger_type": "visual",
                            "response": "3",
                            "count": 3,
                            "position": "center",
                            "state_to": "open",
                            "event_description": "kettle lid opens quickly",
                        }
                    ],
                }
            )
    for group_i in range(6):
        for t in LOCAL_EXACT_TASKS:
            vid_counter += 1
            records.append(
                {
                    "id": f"s_snd_{vid_counter}",
                    "task": t,
                    "video_id": f"v_snd_{vid_counter}",
                    "video_path": f"raw_videos/v_snd_{vid_counter}.mp4",
                    "duration": 120.0,
                    "audio_dependency": "required",
                    "ground_truth": [
                        {
                            "trigger_time_sec": 55.0,
                            "trigger_type": "visual+sound",
                            "response": "alarm rings",
                            "count": 1,
                            "position": "top-left",
                            "state_to": "ringing",
                            "event_description": "smoke alarm rings loudly",
                        }
                    ],
                }
            )
    return records


def test_slice_selection_disjoint_and_deterministic() -> None:
    bench = _make_synthetic_benchmark()
    m1 = select_stratified_slice(bench, seed=0)
    m2 = select_stratified_slice(bench, seed=0)
    assert m1 == m2
    assert m1["n_unique_videos"] == 65
    vids = [s["video_id"] for s in m1["samples"]]
    assert len(set(vids)) == 65
    for s in m1["samples"]:
        assert s["task"] in LOCAL_EXACT_TASKS
        assert s["task"] not in ("event_narration", "sequential_step_instruction")
        if s["autopsy_bucket"] == "B1_visual_only":
            assert s["audio_dependency"] == "none"
        elif s["autopsy_bucket"] == "B2_long_180s":
            assert s["audio_dependency"] == "none"
            assert any(float(g["trigger_time_sec"]) >= 180.0 for g in s["ground_truth"])
        elif s["autopsy_bucket"] == "B3_audio_sound":
            assert any(g["trigger_type"] in ("visual+sound", "sound") for g in s["ground_truth"])


def test_strict_causality_signals_and_running_zscore() -> None:
    rng = np.random.default_rng(7)
    max_t = 20
    frames = rng.integers(0, 255, size=(max_t * 2 + 1, 32, 32, 3), dtype=np.uint8)
    frames_fut = frames.copy()
    frames_fut[22:] = rng.integers(0, 255, size=frames_fut[22:].shape, dtype=np.uint8)

    pd1 = compute_pix_diff_from_2fps(frames, max_t)
    pd2 = compute_pix_diff_from_2fps(frames_fut, max_t)
    assert pd1[0] == 0.0
    assert np.allclose(pd1[:11], pd2[:11], atol=0.0)

    z1 = causal_running_zscore(pd1)
    z2 = causal_running_zscore(pd2)
    assert z1[0] == 0.0
    assert np.allclose(z1[:11], z2[:11], atol=0.0)

    wav = rng.normal(0.0, 0.1, size=21 * 32000).astype(np.float32)
    wav_fut = wav.copy()
    wav_fut[11 * 32000 :] = rng.normal(0.0, 0.5, size=wav_fut[11 * 32000 :].shape).astype(np.float32)
    r1, f1, _ = compute_trivial_audio_signals(wav, max_t)
    r2, f2, _ = compute_trivial_audio_signals(wav_fut, max_t)
    assert r1[0] == 0.0 and f1[0] == 0.0
    assert np.allclose(r1[:12], r2[:12], atol=0.0)
    assert np.allclose(f1[:12], f2[:12], atol=0.0)


def test_parsers_failure_taxonomy_and_bootstrap_auroc() -> None:
    assert parse_proactive_tag("</Silence>") == ("silence", "")
    assert parse_proactive_tag("</Standby>") == ("standby", "")
    assert parse_proactive_tag("</Response> 4") == ("response", "4")

    p_etg = parse_streaming_output_local("cup moved. Position: top-right", "explicit_target_grounding")
    assert p_etg["position"] == "top-right" and p_etg["valid"]
    p_cnt = parse_streaming_output_local("5", "dedup_counting")
    assert p_cnt["count"] == 5 and p_cnt["valid"]

    sample_pred = {
        "id": "ex1",
        "video_id": "v1",
        "task": "dedup_counting",
        "autopsy_bucket": "B1_visual_only",
        "predictions": [
            {"t_sec": 10.0, "raw": "1"},  # TP_joint
            {"t_sec": 21.0, "raw": "9"},  # right_time_wrong_content
            {"t_sec": 48.0, "raw": "3"},  # late/early for GT @ 40s (dt=8s <= 15s)
            {"t_sec": 95.0, "raw": "4"},  # false alarm (25s away from GT @ 70s)
        ],
        "ground_truth": [
            {"trigger_time_sec": 10.0, "count": 1},
            {"trigger_time_sec": 20.0, "count": 2},
            {"trigger_time_sec": 40.0, "count": 3},
            {"trigger_time_sec": 70.0, "count": 4},  # missed_trigger
        ],
    }
    ev = evaluate_sample_exact(sample_pred, tolerance=3.0)
    assert ev["tp_time"] == 2
    assert ev["tp_content"] == 1
    assert ev["fp"] == 2
    assert ev["fn"] == 2
    statuses = [d["status"] for d in ev["gt_failure_details"]]
    assert statuses == ["TP_joint", "right_time_wrong_content", "late_or_early_timing", "missed_trigger"]

    y = np.array([0, 0, 1, 1, 0, 1], dtype=np.int8)
    s = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.95], dtype=np.float32)
    assert exact_auroc(y, s) == 1.0
    assert exact_auprc(y, s) == 1.0
    ci = video_bootstrap_ci([(y, {"sig": s, "base": 1.0 - s})], "sig", exact_auroc, n_boot=50, delta_baseline="base")
    assert ci["value"] == 1.0 and ci["delta_vs_base"] == 1.0


def test_end_to_end_scoring_and_plots(tmp_path: Path) -> None:
    bench = _make_synthetic_benchmark()
    manifest = select_stratified_slice(bench, seed=0)
    samples = manifest["samples"]
    rng = np.random.default_rng(123)

    raw_predictions = {}
    phcm_traces = {}
    signals = {}
    for idx, s in enumerate(samples):
        dur = int(s["duration"])
        vid = s["video_id"]
        sid = s["id"]
        t_gt = float(s["ground_truth"][0]["trigger_time_sec"])
        emits = []
        if idx % 3 == 0:
            emits.append({"t_sec": t_gt + 1.0, "raw": s["ground_truth"][0]["response"]})
        elif idx % 3 == 1:
            emits.append({"t_sec": t_gt + 8.0, "raw": "99"})
        if idx % 2 == 0:
            emits.append({"t_sec": max(5.0, t_gt - 25.0), "raw": "false"})

        raw_predictions[sid] = {
            "id": sid,
            "video_id": vid,
            "task": s["task"],
            "autopsy_bucket": s["autopsy_bucket"],
            "duration": float(dur),
            "question": "Track event",
            "ground_truth": s["ground_truth"],
            "predictions": emits,
        }
        phcm_events = [{"kind": "response", "start": t_gt - 4.0, "end": t_gt - 1.0, "text": "kettle smoke alarm opens"}]
        phcm_traces[vid] = {
            "video_id": vid,
            "sample_id": sid,
            "duration": float(dur),
            "observe_per_min": 2.0,
            "summary_per_min": 0.5,
            "silence_per_min": 25.0,
            "final_tokens": 120,
            "token_curve": {"30": 30, "60": 60, "180": 110},
            "gt_keyword_recall": compute_phcm_keyword_recall(phcm_events, s["ground_truth"]),
            "events": phcm_events,
        }
        n_t = dur + 1
        sig_gt = np.zeros(n_t, dtype=np.float32)
        lo, hi = max(1, int(t_gt) - 3), min(n_t, int(t_gt) + 4)
        sig_gt[lo:hi] = 3.0
        signals[vid] = {
            "pix_diff": rng.uniform(0.0, 0.2, size=n_t).astype(np.float32),
            "aud_rms": rng.uniform(0.0, 0.2, size=n_t).astype(np.float32),
            "aud_flux": rng.uniform(0.0, 0.2, size=n_t).astype(np.float32),
            "vjepa_shift": (rng.uniform(0.0, 0.3, size=n_t) + 0.5 * sig_gt).astype(np.float32),
            "vjepa_surprise": (rng.uniform(0.0, 0.3, size=n_t) + sig_gt).astype(np.float32),
            "vjepa_surprise_l2": (rng.uniform(0.0, 0.3, size=n_t) + sig_gt).astype(np.float32),
            "audio_jepa_shift": (rng.uniform(0.0, 0.3, size=n_t) + sig_gt).astype(np.float32),
        }

    metrics = run_scoring_and_export(samples, raw_predictions, phcm_traces, signals, tmp_path, n_boot=30)
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "failure_cases_20.json").exists()
    assert (tmp_path / "failure_cases_20.md").exists()
    for pf in ("plot_onestreamer_f1.png", "plot_microscope_auroc.png", "plot_timeline_traces.png"):
        assert (tmp_path / pf).exists()
    cases = json.loads((tmp_path / "failure_cases_20.json").read_text())
    assert len(cases) == 20
    assert metrics["microscope_auroc"]["B1_visual_only"]["vjepa_surprise"]["value"] > 0.85


def test_two_stage_control_gate_skips_silent_items() -> None:
    import torch
    from omnipro_autopsy.onestreamer_adapter import _two_stage_control_generate

    tok_map = {"</Silence>": 100, "</Standby>": 101, "</Response>": 102}

    class FakeTok:
        padding_side = "left"
        eos_token_id = 99
        pad_token_id = 99

        def convert_tokens_to_ids(self, s):
            return tok_map[s]

        def batch_decode(self, ids, skip_special_tokens=False):
            return ["</Response> active event" for _ in range(ids.shape[0])]

    class FakeProc:
        tokenizer = FakeTok()

    calls = []

    class FakeModel:
        def generate(self, input_ids, max_new_tokens, **_kw):
            calls.append((int(input_ids.shape[0]), int(max_new_tokens)))
            if max_new_tokens == 1:
                # Item 0 -> </Silence>, Item 1 -> </Response> (active!), Item 2 -> </Standby>
                next_tok = torch.tensor([[100], [102], [101]], dtype=torch.long)
                return torch.cat([input_ids, next_tok], dim=1)
            extra = torch.tensor([[102, 5, 6]], dtype=torch.long).expand(input_ids.shape[0], -1)
            return torch.cat([input_ids, extra], dim=1)

    items = ["v0", "v1", "v2"]

    def build_fn(sub):
        return {"input_ids": torch.ones((len(sub), 4), dtype=torch.long)}

    res = _two_stage_control_generate(FakeModel(), FakeProc(), items, build_fn, max_new_tokens=32)
    assert res == ["</Silence>", "</Response> active event", "</Standby>"]
    assert calls == [(3, 1), (1, 32)]




def test_offline_pregate_filters_are_strictly_causal():
    from omnipro_autopsy.offline_pregate import (
        filter_f1_cooldown,
        filter_f2_monotonic_count,
        filter_f3_phcm_keyword_support,
    )

    emits = [
        {"t_sec": 2.0, "raw": "1"},
        {"t_sec": 4.0, "raw": "1"},
        {"t_sec": 9.0, "raw": "2"},
        {"t_sec": 12.0, "raw": "1"},
        {"t_sec": 20.0, "raw": "3"},
    ]
    cd6 = filter_f1_cooldown(emits, 6.0)
    assert [e["t_sec"] for e in cd6] == [2.0, 9.0, 20.0]

    mono = filter_f2_monotonic_count(emits, "cumulative_counting")
    assert [e["t_sec"] for e in mono] == [2.0, 9.0, 20.0]

    phcm = [{"start": 0.0, "end": 8.0, "text": "A snowboarder jumps on a snowy mountain."}]
    sem_emits = [
        {"t_sec": 5.0, "raw": "Snowboarder on mountain"},
        {"t_sec": 10.0, "raw": "Snowboarder on mountain"},
        {"t_sec": 12.0, "raw": "Car driving on highway"},
    ]
    kept, stats = filter_f3_phcm_keyword_support(
        sem_emits, "semantic_condition_alert", "Alert when mountain appears", phcm, semantic_only=True
    )
    # t=5.0s has end=8.0 > 6.0 (strictly causal -> no_phcm_yet); t=10.0s matches mountain; t=12.0s has mountain in Q
    assert [e["t_sec"] for e in kept] == [10.0, 12.0]
    assert stats["no_phcm_yet"] == 1



def test_stage2_qcpsr_mock_ledger_reindexes_and_dedups_causally():
    from omnipro_autopsy.stage2_qcpsr_mock import filter_qcpsr_mock_ledger

    emits = [
        {"t_sec": 10.0, "raw": "5"},
        {"t_sec": 12.0, "raw": "6"},
        {"t_sec": 20.0, "raw": "11"},
    ]
    out = filter_qcpsr_mock_ledger(emits, "cumulative_counting", cooldown_sec=6.0, confirm_hits=1)
    assert [(e["t_sec"], e["parsed"]["count"]) for e in out] == [(10.0, 1), (20.0, 2)]

    sem = [
        {"t_sec": 57.0, "raw": "Position: bottom-left"},
        {"t_sec": 70.0, "raw": "Position: bottom-left"},
        {"t_sec": 180.0, "raw": "Position: center"},
    ]
    out_sem = filter_qcpsr_mock_ledger(sem, "explicit_target_grounding", cooldown_sec=6.0, confirm_hits=1)
    assert [e["t_sec"] for e in out_sem] == [57.0, 180.0]



def test_stage2_qc_fsv_ledger_parser_and_early_stop():
    from omnipro_autopsy.stage2_qc_fsv import (
        apply_verifier_decision,
        build_verification_prompt,
        check_early_stop_at_16,
        parse_verifier_json,
        serialize_bounded_ledger,
    )

    state = {
        "task_mode": "cumulative_counting",
        "t_ext_sec": 188,
        "current_value": 2,
        "last_confirmed_t": 121,
        "evidence_ledger": [{"t_ext": i * 10, "event": f"throw number {i} on red mat"} for i in range(15)],
        "retraction_log": [],
    }
    ser = serialize_bounded_ledger(state, max_tokens=200)
    assert len(ser.split()) <= 200
    prompt = build_verification_prompt("cumulative_counting", "Count judo throws", 188.0, state)
    assert "t=188s" in prompt and "Count judo throws" in prompt

    dec_ok = parse_verifier_json('{"confirmed": true, "event": "third throw lands"}', "cumulative_counting")
    assert dec_ok["confirmed"] is True and dec_ok["parse_ok"] is True
    em = apply_verifier_decision("cumulative_counting", 188.0, {"t_sec": 188.0, "raw": "11"}, dec_ok, state)
    assert em is not None and em["raw"] == "3" and state["current_value"] == 3

    dec_no = parse_verifier_json('{"confirmed": false, "event": "just gripping"}', "cumulative_counting")
    em_no = apply_verifier_decision("cumulative_counting", 195.0, {"t_sec": 195.0, "raw": "12"}, dec_no, state)
    assert em_no is None and state["current_value"] == 3 and len(state["retraction_log"]) == 1

    dec_pos = parse_verifier_json('{"confirmed": true, "position": "center"}', "explicit_target_grounding")
    assert dec_pos["confirmed"] is True and dec_pos["position"] == "center"

    # Early-stop triggers iff Time R drop > 10 pp
    base_ev = [{"tp_time": 6, "tp_content": 3, "fp": 4, "fn": 4, "content_scored": 6, "num_gt": 10, "num_emits": 10}]
    bad_ev = [{"tp_time": 4, "tp_content": 3, "fp": 2, "fn": 6, "content_scored": 4, "num_gt": 10, "num_emits": 6}]
    abort, stats = check_early_stop_at_16(bad_ev, base_ev, max_recall_drop=0.10)
    assert abort is True and stats["time_recall_drop"] > 0.10



def test_stage2_qc_nrg_non_retracting_ledger_and_early_stop():
    from omnipro_autopsy.stage2_qc_nrg import (
        apply_nrg_update,
        check_nrg_early_stop_at_16,
        parse_nrg_json,
    )

    state = {
        "task_mode": "cumulative_counting",
        "t_ext_sec": 0,
        "current_value": 1,
        "last_confirmed_t": 91,
        "evidence_ledger": [{"t_ext": 91, "event": "first throw"}],
        "held_count_log": [],
    }
    # False alarm: does NOT increment current_value, STILL emits (0 retractions)
    dec_false = parse_nrg_json('{"new_event": false, "event": "grip demo"}', "cumulative_counting")
    em_false = apply_nrg_update("cumulative_counting", 137.0, {"t_sec": 137.0, "raw": "7"}, dec_false, state)
    assert em_false["raw"] == "1" and state["current_value"] == 1 and len(state["held_count_log"]) == 1

    # True event: increments current_value cleanly
    dec_true = parse_nrg_json('{"new_event": true, "event": "second throw"}', "cumulative_counting")
    em_true = apply_nrg_update("cumulative_counting", 121.0, {"t_sec": 121.0, "raw": "5"}, dec_true, state)
    assert em_true["raw"] == "2" and state["current_value"] == 2

    # Early-stop at 16 fires iff delta tp_content <= 0
    ev_cd = [{"tp_time": 10, "tp_content": 13, "fp": 5, "fn": 5, "content_scored": 10, "num_gt": 15, "num_emits": 15}]
    ev_nrg_bad = [{"tp_time": 10, "tp_content": 13, "fp": 5, "fn": 5, "content_scored": 10, "num_gt": 15, "num_emits": 15}]
    ev_nrg_ok = [{"tp_time": 10, "tp_content": 16, "fp": 5, "fn": 5, "content_scored": 10, "num_gt": 15, "num_emits": 15}]
    assert check_nrg_early_stop_at_16(ev_nrg_bad, ev_cd)[0] is True
    assert check_nrg_early_stop_at_16(ev_nrg_ok, ev_cd)[0] is False



def test_stage2_qc_nrg_hardened_parser_against_all_24_real_nonstrict_traces():
    import json
    from pathlib import Path
    from omnipro_autopsy.stage2_qc_nrg import parse_nrg_json

    nrg_path = Path("research/experiments/STAGE2_QC_NRG/qc_nrg_results.json")
    data = json.loads(nrg_path.read_text(encoding="utf-8"))
    n_checked = 0
    for rec in data.values():
        task = rec["task"]
        for tr in rec["qc_nrg_trace"]:
            if not tr.get("vlm_called"):
                continue
            rg = tr["regrounder"]
            if rg["parse_ok"]:
                continue
            n_checked += 1
            parsed = parse_nrg_json(rg["raw_regrounder"], task)
            assert parsed["parse_ok"] is False
            if task == "explicit_target_grounding":
                assert parsed["parse_mode"] == "prose_fallback"
                assert parsed["position"] in {
                    "top-left", "top-center", "top-right",
                    "center-left", "center", "center-right",
                    "bottom-left", "bottom-center", "bottom-right",
                }
            elif task == "dedup_counting":
                assert parsed["parse_mode"] == "repaired_json"
                assert parsed["new_event"] is True
                assert "migrants" in parsed["event"]
    assert n_checked == 24

    # Also verify fenced JSON parses strictly
    fenced = parse_nrg_json('```json\n{"position": "center-left"}\n```', "explicit_target_grounding")
    assert fenced["parse_ok"] is True and fenced["parse_mode"] == "strict_json" and fenced["position"] == "center-left"



def test_stage2_rep100_disjoint_manifest_early_stop_and_strict_ablation():
    import json
    from pathlib import Path
    from omnipro_autopsy.stage2_qc_nrg_rep100 import (
        build_strict_json_only_results,
        check_rep100_early_stop_at_50,
    )

    pilot = json.loads(Path("research/experiments/OMNIPRO_AUTOPSY/slice_manifest.json").read_text())
    rep = json.loads(Path("research/experiments/STAGE2_QC_NRG_REPLICATION/slice_manifest_n100.json").read_text())
    pilot_vids = {s["video_id"] for s in pilot["samples"]}
    rep_vids = {s["video_id"] for s in rep["samples"]}
    assert len(rep["samples"]) == 100 and len(rep_vids) == 100
    assert len(pilot_vids & rep_vids) == 0

    cd = [{"tp_time": 20, "tp_content": 10, "fp": 30, "fn": 10, "content_scored": 20, "num_gt": 30, "num_emits": 50}]
    nrg_low = [{"tp_time": 20, "tp_content": 10, "fp": 30, "fn": 10, "content_scored": 20, "num_gt": 30, "num_emits": 50}]
    nrg_hi = [{"tp_time": 20, "tp_content": 15, "fp": 30, "fn": 10, "content_scored": 20, "num_gt": 30, "num_emits": 50}]
    assert check_rep100_early_stop_at_50(nrg_low, cd)[0] is True
    assert check_rep100_early_stop_at_50(nrg_hi, cd)[0] is False

    nrg_res = {
        "s1": {
            "predictions": [{"t_sec": 10.0, "raw": "Position: center"}, {"t_sec": 20.0, "raw": "Position: top-left"}],
            "qc_nrg_trace": [
                {"vlm_called": True, "regrounder": {"parse_mode": "strict_json"}},
                {"vlm_called": True, "regrounder": {"parse_mode": "prose_fallback"}},
            ],
        }
    }
    cd_res = {"s1": {"predictions": [{"t_sec": 10.0, "raw": "Position: bottom-left"}, {"t_sec": 20.0, "raw": "Position: bottom-right"}]}}
    st = build_strict_json_only_results(nrg_res, cd_res)
    assert [e["raw"] for e in st["s1"]["predictions"]] == ["Position: center", "Position: bottom-right"]
