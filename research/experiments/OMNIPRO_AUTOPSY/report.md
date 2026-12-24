# Clean-Room Streaming Proactive Autopsy — OmniPro + OneStreamer-4B + V-JEPA 2.1 + Audio-JEPA

**Status:** Complete (Strict Autopsy Only — zero new method, loss, or training; zero external LLM judge).  
**Branch:** `research/omnipro-streaming-autopsy` (base `c5303a668ebfaef40fc0a40a4a125d265c48c50a`).  
**Headline Finding:**
1. **`OneStreamer-4B` (`PHCM`) achieves only `11.1%` Joint F1 on visual-only/long OmniPro (`B1+B2`, `n=34` videos, `96` GT triggers)**, collapsing from `17.8%` (`0–60s`) to **`4.4%` (`180s+`)**. Its dominant failure mode is **extreme over-triggering (`84.6%` of all emissions are false alarms; `329/389`)**, combined with **`0.000 </Summary>/min`** (PHCM never compresses memory, growing linearly to `639` tokens at `300s`) and **`66.7%` failure (`28/42`) even when the GT keyword is explicitly present in `PHCM` text**.
2. **Negative / Null Result for Unconditioned Continuous Surprise:** Strictly causal frozen **`V-JEPA 2.1` predictive surprise (`12`-layer predictor) and encoder shift are near random chance (`0.50–0.54` AUROC)** for localizing OmniPro proactive triggers (`B1 visual-only`: `0.5394` `[0.4928, 0.5914]`; `B1+B2`: `0.5197` `[0.4658, 0.5724]`; **`OneStreamer-4B` failed triggers: `0.5100` `[0.4401, 0.5762]`**), and **cannot separate true GT triggers from `OneStreamer-4B` false alarms (`AUROC = 0.5126`)**. Frozen **`Audio-JEPA` shift** reaches `0.5645` `[0.4787, 0.6524]` on `B3_audio_sound` (`Δ vs aud_rms = +0.0329`, CI spans `0`) and `0.5762` `[0.5287, 0.6366]` on `B2_long_180s` (`Δ vs aud_rms = +0.1099 [+0.0257, +0.1967]`).
3. **Diagnostic Implication:** Bolting an unconditioned `V-JEPA 2.1` surprise gate onto a streaming VLM will **not** fix proactive over-triggering or long-horizon counting/state-tracking collapse—because OmniPro triggers are **instruction-conditioned semantic predicates**, not generic low-level visual prediction-error spikes.

---

## 1. Governance, Pinned Assets, Cloud Cost & Zero-Leak Verification

### Pinned Revisions & Licenses
| Component | Source & Pinned Revision | License |
|---|---|---|
| OmniPro harness | `RuixiangZhao/OmniPro` @ `7c72e8117f180bf9a22320c1dc2c005bbe4c4a0f` | MIT |
| OmniPro dataset | `RuixiangZhao/OmniPro` (HF) @ `d88234c368d02ef8ceeefd840dca33116b9da7a8` | CC-BY-NC-4.0 (owner-approved internal autopsy only; zero redistribution) |
| OneStreamer code | `MCG-NJU/OneStreamer` @ `9e31b7229999af7c053e8b5c7171203c7421ee6e` | Apache-2.0 |
| OneStreamer-4B weights | `MCG-NJU/OneStreamer-4B` @ `f52a6d017e37d16bd446302069e71114c5be70dc` | Apache-2.0 |
| V-JEPA 2.1 (`ema_encoder` + `predictor`) | `facebookresearch/vjepa2` @ `204698b45b3712590f06245fbfba32d3be539812`, `vjepa2_1_vitl_dist_vitG_384.pt` (`sha256: 7ea9b7cb...`) | MIT |
| Audio-JEPA (encoder-only) | `LudovicTuncay/Audio-JEPA` @ `ddd97ee9b88c00572f59bf2a00eb42120e6a4dea`, `ltuncay/Audio-JEPA` @ `c65d33bf...` (`JEPA.ckpt` `sha256: 1e855065...`) | MIT |

### Compute Accounting & Authoritative GCS Receipts
- **Option 1 Microscope Top-Up (`psl-omnipro-autopsy-07` + `-08`, strictly `us-central1-a`, `SPOT g2-standard-4`, `$0.00` egress):**
  - Actual GPU wall-clock: **`28.3 min = 0.472 GPU-h`** (within `<= 0.50 GPU-h` cap).
  - Computed gross cost (`plan.py cost smolwam-l4 29`, `1.35x` overhead, zero credits): **`$0.4703 USD`** (within `<= $0.80` cap; actual SPOT rate lower).
- **Cumulative Stage 1 Total (`-01..06` in `asia-east1-b` + `-07..08` in `us-central1-a`):**
  - Actual GPU wall-clock: **`177.7 min = 2.96 GPU-h`**; computed gross list-rate estimate (`plan.py cost smolwam-l4 179`): **`$2.9027 USD`** (excludes 1x `~26 GiB` cross-region AR pull on `-01`).
- **Zero-Leak Cleanup Verification:** `0` active GCE instances, `0` active persistent disks, ONLY `psl-p1-iowa` (`us-central1`) in `psl-p1-vpc`. *(Note: `check_readiness.py --strict` reported expired local `rclone` OAuth token on `psl-gdrive:` — `invalid_grant` — unrelated to GCP compute; GCP resources verified empty directly.)*
- **Authoritative GCS Exact-Generation URIs & SHA-256s:** See [gcs_artifacts.json](gcs_artifacts.json) (`phcm_traces.json#1797648145299113`, `onestreamer_results.json#1797648143149084`, `ckpt_audio_48.npz#1798071967057860` `sha256:8ed5916d...`, `ckpt_microscope_32.npz#1798073325113928` `sha256:001e9308...`).
- **Evaluated Coverage:** `48` stratified videos (`24` `B1_visual_only`, `10` `B2_long_180s`, `14` `B3_audio_sound`; `134` GT triggers) for `OneStreamer-4B` + `Audio-JEPA` + `aud_rms` + `aud_flux`; `32` visual videos (`24/24` `B1_visual_only` + `8/10` `B2_long_180s`, `585` GT-window seconds) for `V-JEPA 2.1` + `pix_diff`; `65/65` videos for `PHCM` telemetry.

---

## 2. Measurement 1 — `OneStreamer-4B` Online Baseline & `PHCM` Memory Audit

Exact local `OmniPro` `metrics/online/scorer.py` scoring (`±3s` tolerance, zero LLM judge; `100.0%` valid tag grammar across `8,790` 1-fps ticks: `7,093` silence / `1,124` standby / `573` response):

### By Bucket
| Bucket | Videos | GT | Emits | Time P | Time R | Time F1 | Content Acc | **Joint F1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1_visual_only` | 24 | 61 | 252 | 16.3% | 67.2% | 26.2% | 51.2% | **13.4%** |
| `B2_long_180s` | 10 | 35 | 137 | 13.9% | 54.3% | 22.1% | 31.6% | **7.0%** |
| **`B1+B2` Visual Primary** | **34** | **96** | **389** | **15.4%** | **62.5%** | **24.7%** | **45.0%** | **11.1%** |
| `B3_audio_sound` *(deaf ref)* | 14 | 38 | 184 | 12.0% | 57.9% | 19.8% | 68.2% | **13.5%** |

### By Trigger Horizon (`B1+B2` Visual Primary)
| Horizon | GT | `tp_time` | `tp_content` | Time R | Time F1 | Content Acc | **Joint F1** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0–60s` | 42 | 22 | 12 | 52.4% | 32.6% | 54.5% (12/22) | **17.8%** |
| `60–180s` | 40 | 28 | 13 | 70.0% | 21.5% | 46.4% (13/28) | **10.0%** |
| **`180s+`** | **14** | **10** | **2** | **71.4%** | **22.2%** | **20.0% (2/10)** | **4.4%** |

### By Local Sub-Task (`B1+B2` Visual Primary) & Failure Taxonomy
- **Task Joint F1:** `semantic_condition_alert` **44.4%**, `instant_event_alert` **22.6%**, `realtime_state_monitor` **14.8%**, `explicit_target_grounding` **6.9%**, `snapshot_counting` **6.9%**, `dedup_counting` **4.7%** (`16.7%` content acc), `cumulative_counting` **3.9%** (`13.0%` content acc; `131` emissions for `23` GT triggers).
- **Failure Taxonomy (`B1+B2`):** `329` false alarms (`84.6%` of emissions), `33` right-time + wrong-content, `24` missed (`>15s`), `12` late/early (`3–15s`), `27` `TP_joint`.
- **`PHCM` Memory Telemetry (`65/65` videos):** `3.155 </Observe>/min` vs. **`0.000 </Summary>/min`** (zero compression; linear token growth `72.5 @ 30s -> 160.0 @ 60s -> 310.7 @ 120s -> 440.5 @ 180s -> 535.8 @ 240s -> 639.2 @ 300s`). GT keywords appeared in `PHCM` before `t_GT` for `31.3%` (`42/134`) of triggers, yet **`66.7%` (`28/42`) still failed** even when the keyword was present in caption memory.

![OneStreamer-4B Joint F1 by Task and Horizon](plot_onestreamer_f1.png)

---

## 3. Measurement 2 — Continuous Predictive Microscope vs. Trivial Change Detectors

Strictly causal per-second z-scored signals evaluated on `[t_GT - 3s, t_GT + 3s]` vs. background Wait seconds (`2,000` video-cluster bootstrap replicates for 95% CIs; `Δ` = paired video-bootstrap difference vs. trivial baseline):

| Stratum | Signal | `n_v` | Pos s | **AUROC [95% CI]** | **Δ vs Trivial [95% CI]** | **AUPRC [95% CI]** |
|---|---|---:|---:|---|---|---|
| `B1_visual_only` | `pix_diff` (trivial) | 24 | 402 | `0.4832 [0.4324, 0.5441]` | — | `0.1092 [0.0839, 0.1410]` |
| `B1_visual_only` | `vjepa_shift` | 24 | 402 | `0.5399 [0.4841, 0.5966]` | `+0.0568 [-0.0086, +0.1126]` | `0.1304 [0.0957, 0.1688]` |
| `B1_visual_only` | **`vjepa_surprise`** | 24 | 402 | **`0.5394 [0.4928, 0.5914]`** | `+0.0562 [+0.0068, +0.1037]` | `0.1300 [0.0945, 0.1701]` |
| `B1_B2_visual` | `pix_diff` (trivial) | 32 | 585 | `0.4762 [0.4327, 0.5259]` | — | `0.1085 [0.0859, 0.1318]` |
| `B1_B2_visual` | `vjepa_shift` | 32 | 585 | `0.5293 [0.4781, 0.5815]` | `+0.0531 [+0.0046, +0.1011]` | `0.1269 [0.1013, 0.1609]` |
| `B1_B2_visual` | **`vjepa_surprise`** | 32 | 585 | **`0.5197 [0.4658, 0.5724]`** | `+0.0435 [+0.0020, +0.0865]` | `0.1219 [0.0956, 0.1524]` |
| `B2_long_180s` | `vjepa_surprise` | 8 | 183 | `0.4775 [0.3627, 0.5812]` | `+0.0105 [-0.0588, +0.0837]` | `0.1074 [0.0747, 0.1543]` |
| `B2_long_180s` | `audio_jepa_shift` | 10 | 239 | **`0.5762 [0.5287, 0.6366]`** | `+0.1099 [+0.0257, +0.1967]` | `0.1248 [0.0866, 0.1734]` |
| `B3_audio_sound` | `aud_rms` (trivial) | 14 | 248 | `0.5315 [0.4743, 0.5813]` | — | `0.1281 [0.0862, 0.1881]` |
| `B3_audio_sound` | `aud_flux` (trivial) | 14 | 248 | `0.5274 [0.4631, 0.5896]` | — | `0.1229 [0.0805, 0.1993]` |
| `B3_audio_sound` | **`audio_jepa_shift`** | 14 | 248 | **`0.5645 [0.4787, 0.6524]`** | `+0.0329 [-0.0556, +0.1189]` | `0.1292 [0.0792, 0.2131]` |
| **`OneStreamer` Failed (Visual)** | `pix_diff` | 22 | 419 | `0.4661 [0.4198, 0.5267]` | — | `0.1064 [0.0875, 0.1258]` |
| **`OneStreamer` Failed (Visual)** | `vjepa_shift` | 22 | 419 | `0.4997 [0.4352, 0.5686]` | `+0.0336 [-0.0249, +0.0886]` | `0.1154 [0.0922, 0.1484]` |
| **`OneStreamer` Failed (Visual)** | **`vjepa_surprise`** | 22 | 419 | **`0.5100 [0.4401, 0.5762]`** | `+0.0439 [-0.0097, +0.0978]` | `0.1211 [0.0942, 0.1537]` |
| **`OneStreamer` Failed (All)** | `audio_jepa_shift` | 31 | 607 | `0.5487 [0.5117, 0.5851]` | `+0.0317 [-0.0206, +0.0846]` | `0.1209 [0.0946, 0.1521]` |

**Key Finding:** Every visual signal—including `V-JEPA 2.1` 12-layer predictor surprise—has a 95% CI spanning `0.50` on both `B1_visual_only` (`[0.4928, 0.5914]`) and `OneStreamer-4B` failed triggers (`[0.4401, 0.5762]`). Its small positive `Δ vs pix_diff` (`+0.044` to `+0.056`) is driven partly by `pix_diff` falling slightly *below* `0.50` (`0.476–0.483`).

![Predictive Microscope vs Trivial AUROC with 95% CIs](plot_microscope_auroc.png)

---

## 4. Measurement 3 — False-Alarm vs. True-GT vs. Quiet-Wait Separation

| Signal (Causal z-score) | True GT Mean | `OneStreamer` False-Alarm Mean | Quiet Wait Mean | **AUROC (GT vs FA)** | **AUROC (FA vs Quiet)** |
|---|---:|---:|---:|---:|---:|
| `vjepa_surprise` | `+0.1161` | `+0.0744` | `+0.0178` | **`0.5126`** | `0.5047` |
| `vjepa_shift` | `+0.1672` | `+0.0788` | `+0.0144` | **`0.5217`** | `0.5049` |
| `pix_diff` | `-0.0291` | `-0.1396` | `-0.0332` | `0.5136` | `0.4606` |
| `audio_jepa_shift` | `-0.0700` | `-0.1709` | `-0.1875` | **`0.5365`** | `0.5069` |
| `aud_rms` | `+0.0165` | `+0.0253` | `-0.0267` | `0.4993` | `0.5049` |

Unconditioned predictive surprise cannot separate true proactive triggers from `OneStreamer-4B` false alarms (`AUROC = 0.5126`).

---

## 5. Measurement 4 — 20 Concrete Failure Case Traces & Timeline Diagnostics

All 20 concrete failure traces (`10` `B1/B2`, `5` `B2 >= 180s`, `5` `B3 audio+sound`) are exported in [failure_cases_20.md](failure_cases_20.md) and [failure_cases_20.json](failure_cases_20.json), with 4 example per-second timeline curves in [plot_timeline_traces.png](plot_timeline_traces.png):

- **Qualitative Pattern A (`PHCM` repetition & zero compression):** In `snapshot_counting::-l9fxSCGJ4M::267` (`t_GT = 116s`), `PHCM` emitted the exact same two sentences verbatim 3 consecutive times (`78–108s`) while never compressing history (`0 </Summary>` tags); `OneStreamer` fired on time (`117s`) with the wrong count (`1` vs `2`).
- **Qualitative Pattern B (Small semantic cues invisible to global `V-JEPA 2.1` surprise):** In `cumulative_counting::IquGEf1w-Us::119` (`t_GT = 48s`, "count how many times Joe Hart points at the laptop screen"), `V-JEPA 2.1 Surprise` was `-0.328` (below average) because a finger gesture is tiny in global patch space, while `OneStreamer` hallucinated count `3` instead of `1`.
- **Qualitative Pattern C (True visual scene-cuts vs. semantic predicates):** In `semantic_condition_alert::MnnT5w7Uey8::293` (`t_GT = 76s`, urban snowboarding to mountain terrain), `OneStreamer` missed the transition completely (`PHCM` stopped at `72s` describing a wooden ramp), while `V-JEPA 2.1 Surprise` at `t_GT` was `-0.187` (peak `+0.483`)—far smaller than routine camera cuts earlier in the montage.

![Example Per-Second Signal Timelines](plot_timeline_traces.png)

---

## 6. Scientific Conclusion & Next-Step Implication

1. **Autopsy Verdict on Unconditioned Surprise Gating:** **NEGATIVE / NULL.** Frozen `V-JEPA 2.1` predictive surprise (`0.5100` AUROC on `OneStreamer-4B` misses; `0.5126` GT-vs-FA AUROC) is **not** a viable standalone trigger or false-alarm veto for instruction-conditioned streaming proactive assistants on `OmniPro`.
2. **Observed Bottleneck:** The observed failure of `OneStreamer-4B` (`11.1%` Joint F1, `4.4%` at `180s+`, `84.6%` false-alarm rate, `0.000 </Summary>/min`, `66.7%` error even when `PHCM` contains the GT keyword) is a **query-conditioned persistent state-tracking, counting, and calibrated abstention problem**, not a generic pixel/latent anomaly-detection problem.
3. **Closure:** This clean-room autopsy is complete. No new method, training, or cloud spend is proposed or authorized without explicit owner direction.


---

## 7. Post-Autopsy Triage, Guardrails & Offline Stage 2 Falsification Spec

### 7.1 Concrete Trace Triage (6 Representative Traces from `failure_cases_20.json`)

| `sample_id` | Task | `t_gt` | `emit_count` (GTs) | `phcm_tail_excerpt` | `failure_class` | `vjepa_surprise` z @ `t_gt` (peak `±3s`) | `pix_diff` z @ `t_gt` (peak `±3s`) |
|---|---|---:|---:|---|---|---:|---:|
| `cumulative_counting::IquGEf1w-Us::119` | `cumulative_counting` | `48.0s` | `47` (`5`) | `[42–48s] [36s-48s] A man is shown on a laptop, looking at a YouTube video of Joe Hart dancing.` | `false_alarm_burst` | `-0.328` (`-0.324`) | `-0.327` (`+2.678`) |
| `dedup_counting::0kpiM7TWDZY::6` | `dedup_counting` | `1.0s` | `15` (`4`) | `*(none before 1.0s; emitted "1" late at 6.0s)*` | `false_alarm_burst` | `0.000` (`+1.065`) | `0.000` (`+1.476`) |
| `semantic_condition_alert::MnnT5w7Uey8::293` | `semantic_condition_alert` | `130.0s` | `7` (`6`) | `[102–108s] [0s-108s] ...montage of snowboarders performing various tricks and jumps on a snowy mountain.` *(GT keywords `mountain`/`snowboarder`/`jump` present; missed)* | `read_or_revision_failure` | `+0.699` (`+0.699`) | `+0.381` (`+1.725`) |
| `explicit_target_grounding::PnU1PlgQaUY::75` | `explicit_target_grounding` | `180.0s` | `31` (`1`) | `[174–180s] [8s-18s] The scene transitions to a close-up of a watch dial... 'BAUME & MERCIER'` *(GT keywords `watch`/`hand` present; wrong position `bottom-left` vs `center`)* | `read_or_revision_failure` | `+1.816` (`+1.816`) | `+0.309` (`+0.495`) |
| `cumulative_counting::mKuvkN87Whk::187` | `cumulative_counting` | `188.0s` | `25` (`6`) | `[174–180s] [6s-12s] The instructor demonstrates a grip on the student's arm...` *(emitted count `"11"` vs GT `3` at `188.0s`)* | `horizon_content_decay` | `+0.510` (`+0.510`) | `-0.085` (`+2.040`) |
| `dedup_counting::40by4TniPds::37` | `dedup_counting` | `198.0s` | `2` (`4`) | `[186–192s] [30s-60s] The boy and girl are in the kitchen. The boy is holding a glass bowl...` *(verbatim repetition loop; emitted `"2"` vs GT `4` at `200.0s`)* | `horizon_content_decay` | `+2.755` (`+2.755`) | `+2.068` (`+2.068`) |

*Additional qualitative observation:* Across all three `180s+` traces (`PnU1PlgQaUY`, `mKuvkN87Whk`, `40by4TniPds`), `PHCM` not only failed to emit any `</Summary>` compression (`0.000/min`), its self-generated bracketed timestamps drifted/wrapped back to early-video intervals (`[8s-18s]`, `[6s-12s]`, `[30s-60s]`) while repeating prior captions verbatim.

---

### 7.2 PR #21 Guardrails & Scope Hygiene
- **Explicit Null-Result Lock:** Unconditioned frozen `V-JEPA 2.1` predictive surprise (`0.5197` AUROC on `B1+B2`, `0.5100` on `OneStreamer-4B` misses, `0.5126` GT vs false-alarm), `V-JEPA 2.1` encoder shift (`0.5293`), and `Audio-JEPA` shift (`0.5645` on `B3_audio_sound`, CI spans `0.50` and `0.00` delta vs `aud_rms`) are **explicitly NOT proposed** as a proactive trigger gate, false-alarm veto, or Stage 2 architecture.
- **Small-Sample Caution (`B2_long_180s` Audio Reading):** The `audio_jepa_shift` AUROC of `0.5762 [0.5287, 0.6366]` on `B2_long_180s` (`n_v = 10` videos, `239` positive seconds) is recorded strictly as an **underpowered small-sample anomaly**, not a breakthrough or actionable audio-gating signal.
- **Parked / Out-of-Scope Separation:** Compact edge/sim-to-real control references (e.g., `INTACT-Zero`) and biology-JEPA transfer references remain **parked and strictly out of scope** for this `OmniPro` streaming autopsy branch (`research/omnipro-streaming-autopsy`). They must not be conflated with `OmniPro` proactive VLM findings or used to motivate Stage 2 changes here.

---

### 7.3 Offline Falsification Spec for Any Future Stage 2 Proposal (Zero-GPU Pre-Gate; Text Only)

Before proposing or training any new middle-core objective, memory architecture, or Stage 2 GPU run, any candidate hypothesis **must first clear a zero-GPU ($0.00) offline falsification check on the existing verified `-04` logs** (`onestreamer_results.json#1797648143149084` + `phcm_traces.json#1797648145299113`):

1. **Zero-GPU Trivial Post-Processing Baselines (Computed Directly on `-04` Emissions):**
   - **Temporal Cooldown / Refractory Gating:** Suppress consecutive `OneStreamer-4B` emissions within `Δt ∈ {3s, 5s, 10s}` of a prior emission (or require `≥ 2` consecutive non-silence ticks before emitting) to test how much of the `84.6%` false-alarm rate is trivial burst chatter vs. semantic confusion.
   - **Monotonicity & Deduplication Consistency Filter (Counting Tasks):** On `cumulative_counting` / `dedup_counting`, enforce a strictly causal non-decreasing integer/state filter (suppress duplicate or backward-jumping count emissions) and re-score with exact `OmniPro` `metrics/online/scorer.py`.
   - **Instruction-Conditioned `PHCM` Text-Support Check:** Flag/abstain on emissions whose content contradicts or lacks support in the causal `PHCM` window `[0, t_emit]` (testing whether simple read-time consistency filtering recovers `Joint F1` without changing weights).
2. **Pre-Registered Bar to Justify Any Stage 2 Architecture Proposal:**
   - Report paired `Time F1`, `Content Acc`, and `Joint F1` (overall `B1+B2`, `180s+`, and per-task) with 95% video-bootstrap CIs comparing raw `OneStreamer-4B` (`11.1%` Joint F1, `4.4%` at `180s+`) against the strongest zero-GPU post-processing baseline above.
   - **Falsification / Stop Rule:**
     - If trivial cooldown / monotonicity post-processing already captures the majority of the `Time F1` gain while **`Content Acc` at `180s+` (`15.4%`) remains flat**, then **timing-gate architectures are falsified** and any future Stage 2 proposal must explicitly target **query-conditioned persistent state/count tracking and memory revision** (not trigger gating).
     - No Stage 2 training or GPU spend may be proposed unless the target failure mode remains clearly unclosed **after** subtracting the strongest zero-GPU `-04` post-processing baseline.


### 7.4 Executed Offline Falsification Pre-Gate Results (`-04` Logs, `$0.00` Spend, `2,000` Video-Bootstrap Replicates)

Executed via `python3 -m omnipro_autopsy.offline_pregate` on recovered `-04` logs (`onestreamer_results.json#1797648143149084` + `phcm_traces.json#1797648145299113`; full JSON in [offline_pregate_metrics.json](offline_pregate_metrics.json)):

| Policy | `B1_visual_only` (`n=24`) TimeR / ContAcc / **JointF1 [95% CI]** | `B2_long_180s` (`n=10`) TimeR / ContAcc / **JointF1 [95% CI]** | `B1+B2` (`n=34`) Emits / TimeR / TimeF1 / ContAcc / **JointF1 (Δ vs Raw)** | `B1+B2` `180s+` ContAcc / **JointF1** |
|---|---|---|---|---|
| **Raw `OneStreamer-4B`** | `67.2%` / `51.2%` / **`13.4% [7.4, 23.1]`** | `54.3%` / `31.6%` / **`7.0% [0.0, 21.3]`** | `389` / `62.5%` / `24.7%` / `45.0%` / **`11.1% (+0.0 pp)`** | `20.0%` / **`4.4%`** |
| **`F1` (`cd=3s`)** | `67.2%` / `51.2%` / `13.9% [7.8, 23.7]` | `54.3%` / `31.6%` / `7.7% [0.0, 22.4]` | `362` / `62.5%` / `26.2%` / `45.0%` / `11.8% (+0.7 pp [+0.3, +1.1])` | `20.0%` / `5.3%` |
| **`F1` (`cd=6s`)** *(strongest non-collapsing)* | `62.3%` / `52.6%` / **`18.4% [10.3, 30.2]`** | `54.3%` / `31.6%` / **`10.3% [0.0, 26.5]`** | `238` / `59.4%` (`-3.1 pp`) / **`34.1%`** / `45.6%` / **`15.6% (+4.4 pp [+2.4, +6.6])`** | `20.0% (2/10)` / **`7.4%`** |
| **`F1` (`cd=10s`)** | `49.2%` / `56.7%` / `19.5% [11.8, 30.1]` | `48.6%` / `35.3%` / `12.2% [0.0, 30.4]` | `176` / `49.0%` (`-13.5 pp`) / `34.6%` / `48.9%` / `16.9% (+5.8 pp [+2.5, +9.0])` | `25.0% (2/8)` / `9.3%` |
| **`F1` (`cd=15s`)** | `45.9%` / `57.1%` / `20.9% [12.8, 30.7]` | `37.1%` / `46.2%` / `14.0% [0.0, 33.3]` | `143` / `42.7%` (`-19.8 pp`) / `34.3%` / `53.7%` / `18.4% (+7.3 pp [+3.7, +11.0])` | `28.6% (2/7)` / `11.4%` |
| **`F2` (Causal Counting Monotonicity)** | `67.2%` / `51.2%` / `13.4% [7.4, 23.1]` | `54.3%` / `31.6%` / `7.0% [0.0, 21.3]` | `389` (`0` filtered) / `62.5%` / `24.7%` / `45.0%` / **`11.1% (+0.0 pp)`** | `20.0% (2/10)` / `4.4%` |
| **`F1 + F2`** (`3s/6s/10s/15s`) | Identical to `F1` (`F2` drops `0/154` counting emits) | Identical to `F1` | Identical to `F1` (`OneStreamer-4B` already increments hallucinated counts monotonically) | Identical to `F1` |
| **`F3` (`PHCM` Keyword-Support, All)** | `31.1%` / `36.8%` / **`6.4% [2.9, 11.9]`** | `22.9%` / `50.0%` / **`6.0% [0.0, 22.2]`** | `255` (`181/573` abstained, `73` no-PHCM-yet) / `28.1%` (`-34.4 pp`) / `15.4%` / `40.7%` / **`6.3% (-4.9 pp [-10.4, -0.6])`** | `40.0% (2/5)` / `5.6%` |
| **`F3` (`PHCM` Keyword-Support, Semantic-Only)** | `47.5%` / `34.5%` / **`7.6% [3.6, 13.7]`** | `48.6%` / `23.5%` / **`4.8% [0.0, 17.0]`** | `334` (`70/573` abstained, `38` no-PHCM-yet) / `47.9%` (`-14.6 pp`) / `21.4%` / `30.4%` / **`6.5% (-4.6 pp [-9.4, -1.3])`** | `20.0% (2/10)` / `4.4%` |

- **180s+ Denominator & Receipt Reconciliation:** Both `metrics.json` and `offline_pregate_metrics.json` agree identically on `B1+B2` `180s+` (`num_gt = 14`, `tp_time = 10`, `tp_content = 2`, raw `ContAcc = 2/10 = 20.0%`, `TimeR = 10/14 = 71.4%`, `JointF1 = 4.4%`; an earlier draft of Section 2 mis-transcribed `2/13 = 15.4%` / `20` GTs by conflating `B3_audio_sound` GTs — now corrected above). Crucially, **`tp_content` stays identically `2` across every filter** (`raw: 2/10 = 20.0%`, `cd=3s: 2/10 = 20.0%`, `cd=6s: 2/10 = 20.0%`, `cd=10s: 2/8 = 25.0%`, `cd=15s: 2/7 = 28.6%`, `F3_all: 2/5 = 40.0%`): the apparent `20.0% -> 28.6%` rise at `cd=15s` is **100% denominator shrinkage** from suppressing time-matched wrong-content emits (`tp_time: 10 -> 7`, collapsing `180s+` `TimeR` `71.4% -> 50.0%`), with zero new content answers recovered.

- **6 Triaged Failure Traces Check:** **`0/6`** triaged failures are resolved to `TP_joint` by any filter (`F1`, `F2`, `F1+F2`, `F3`) without collapsing Time Recall:
  - `IquGEf1w-Us` (`false_alarm_burst`): `F1_cd6s..15s` reduces emits `47 -> 22/14/9`, but collapses `TimeR` `100% -> 60%/40%/20%` while `ContAcc` stays `0.0%` (`JointF1 = 0.0%`).
  - `0kpiM7TWDZY` (`false_alarm_burst`), `PnU1PlgQaUY` (`read_or_revision_failure`), `mKuvkN87Whk` (`horizon_content_decay`), `40by4TniPds` (`horizon_content_decay`): all remain at `JointF1 = 0.0%` across every policy (`F1_cd10s/15s` also cuts `mKuvkN87Whk` `TimeR` `100% -> 66.7%/33.3%`).
  - `MnnT5w7Uey8` (`read_or_revision_failure`, `130s`): target GT stays `missed_trigger` under all policies; `F3` collapses sample `TimeR` from `33.3% -> 0.0%`.

#### Stage 2 Middle-Core Pass / Kill Verdict
- **KILL — Timing-Gate / Cooldown-Style / `PHCM`-Keyword-Abstention Middle-Core Proposals:** A trivial zero-GPU `6s` refractory cooldown (`F1_cd6s`) already captures `+9.4 pp` `Time F1` (`24.7% -> 34.1%`) and `+4.4 pp` `Joint F1` (`11.1% -> 15.6%`) on `B1+B2` (`+14.8 pp` `Time F1` at `180s+`) with only `-3.1 pp` `TimeR` cost, whereas `F2` drops `0` emits and `F3` degrades `Joint F1` by `-4.6` to `-4.9 pp`. Do **not** spend GPU compute training a learned timing/abstention gate.
- **CONDITIONAL PASS (Unclosed Bottleneck Only) — Query-Conditioned Persistent State / Count Tracking & Memory Revision:** Even after subtracting `OneStreamer-4B + F1_cd6s`, content accuracy remains flat (`45.6%` overall `B1+B2`, `20.0%` at `180s+`, `15.4%` on counting) and `0/6` triaged failures are fixed. Any future Stage 2 middle-core proposal must (1) target **query-conditioned persistent state/count tracking and memory revision** (not trigger gating), and (2) beat **`OneStreamer-4B + F1_cd6s` (`15.6%` Joint F1, `34.1%` Time F1, `45.6%` ContAcc on `B1+B2`)** rather than raw `OneStreamer-4B` (`11.1%`).


---

## 8. Draft Stage 2 Falsification Specification (Docs Only — No Training or GPU Spend Authorized)

### 8.1 Surviving Target Bottleneck (Exclusive Scope)
Any future Stage 2 proposal on `OmniPro` must target **ONLY** the surviving unclosed bottleneck observed across Sections 2–7:
- **Query-conditioned persistent state / count tracking and causal memory revision** — specifically addressing:
  1. `PHCM` zero compression (`0.000 </Summary>/min`), linear token growth (`639` tokens at `300s`), timestamp wrap-around (`[6s-12s]`, `[8s-18s]`, `[30s-60s]` at `180s+`), and verbatim repetition loops;
  2. Monotonic hallucinated count inflation (`1, 2, 3, ..., 11, ..., 47` on non-events; `15.4%` counting `ContAcc` even after `F1_cd6s`);
  3. Read/revision failures (`66.7%` failure even when the GT keyword is present in `PHCM`).

### 8.2 Explicitly FALSIFIED / CLOSED Mechanisms in PR #21 (Do Not Propose or Re-Run)
The following mechanisms are **permanently FALSIFIED / CLOSED** for `OmniPro` proactive assistance in Draft PR #21:
- **Unconditioned `V-JEPA 2.1` predictive surprise (`12`-layer predictor) & encoder shift** (`0.5197` / `0.5293` AUROC on `B1+B2`; `0.5100` on `OneStreamer` misses; `0.5126` GT vs false-alarm).
- **Unconditioned `Audio-JEPA` shift** (`0.5645` on `B3_audio_sound`, CI spans `0.50` and `0.00` delta vs `aud_rms`; `B2_long_180s` `0.5762` at `n_v=10` logged as underpowered small-sample anomaly).
- **Timing-only / refractory cooldown (`F1`)** as a learned middle-core objective (`F1_cd6s` already captures `+9.4 pp` `Time F1` and `+4.4 pp` `Joint F1` at `$0.00` with zero new parameters).
- **Causal counting monotonicity / deduplication (`F2`)** (`0/154` counting emissions filtered; `+0.0 pp`).
- **Instruction-conditioned `PHCM` keyword-support abstention (`F3`)** (`-4.9 pp` all / `-4.6 pp` semantic-only `Joint F1`; `-34.4 pp` / `-14.6 pp` `Time R`).

### 8.3 Hard Kill Bar vs. `OneStreamer-4B + F1_cd6s` (Mandatory Baseline on `B1+B2`)
Evaluated on the exact same frozen `B1+B2` visual slice (`n=34` videos, `96` GT triggers; `14` GT triggers at `180s+`) using `OmniPro`'s local `metrics/online/scorer.py` (`±3s`, `2,000` paired video-bootstrap replicates, zero external LLM judge):

| Criterion | Mandatory Baseline (`OneStreamer-4B + F1_cd6s`) | Hard Pass Bar (All Required) |
|---|---|---|
| **`B1+B2` Joint F1** | **`15.6%`** (`[8.9%, 24.2%]`) | **Strictly `> 15.6%`** with 95% paired video-bootstrap `Δ Joint F1` CI strictly `> 0` |
| **`B1+B2` `180s+` Content Accuracy** | **`20.0%` (`2/10`)** | **Strictly `> 20.0%`** achieved via **real numerator gain (`tp_content > 2`)**, NOT denominator shrinkage (`tp_time` drop) |
| **`B1+B2` Time Recall Floor** | **`59.4%`** (`180s+`: `71.4%`, `10/14`) | **No recall collapse:** `B1+B2` `Time R >= 59.4%` (must not trade away recall to inflate precision/ContAcc) |
| **Compute & Latency Accounting** | `0` added params, `< 0.1 ms/tick` | Must report exact **added parameter count**, **VRAM delta**, and **per-tick wall-clock latency overhead** vs. `OneStreamer-4B + F1_cd6s` |

- **Hard Kill Rule:** If a candidate Stage 2 middle-core fails **any** row above (or achieves apparent `180s+` `ContAcc` gain solely by dropping `tp_time` below `10` with `tp_content <= 2`), **kill the candidate immediately** without post-hoc threshold tuning.
