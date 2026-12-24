# Stage 2 Hypothesis Memo — Query-Conditioned Persistent State & Causal Memory Revision (`QC-PSR`)

**Status:** Docs-Only Proposal (No Training, No Code Execution, `$0.00` Spend Authorized).  
**Branch:** `research/stage2-state-revision-spec` (branched from merged PR #21 `research/contactworld-system-readiness` @ `e920d45f5c2323a89a00b2493a9d527702987a16`).  
**Scope:** Targets **ONLY** the surviving unclosed bottleneck from [OMNIPRO_AUTOPSY](../OMNIPRO_AUTOPSY/report.md): query-conditioned persistent state/count tracking and causal memory revision on long-horizon streaming video (`180s+`).  
**Explicitly FALSIFIED / CLOSED (Inherited from PR #21 — Do Not Revisit):** Unconditioned `V-JEPA 2.1` surprise/shift, `Audio-JEPA` shift, `F1` cooldown as a learned gate, `F2` counting monotonicity (`0/154` filtered), and `F3` `PHCM`-keyword abstention (`-4.6` to `-4.9 pp`).

---

## 1. Root-Cause Diagnosis: Why `PHCM` Emits `0.000 </Summary>/min` and Inflates Counts at `180s+`

Observed directly in verified `-04` traces (`65/65` `PHCM` logs, `48` scored `OmniPro` videos):
1. **Uncompressed Append-Only Drift (`0.000 </Summary>/min`):** Under `OneStreamer-4B`'s 6s/2-frame captioning loop, `PHCM` emits `3.155 </Observe>/min` and **never** triggers `</Summary>` consolidation. Context grows linearly (`72.5` tokens @ `30s` -> `440.5` @ `180s` -> `639.2` @ `300s`). Beyond `~150s`, the decoder falls into **verbatim repetition loops** (e.g., `dedup_counting::40by4TniPds::37`, `snapshot_counting::-l9fxSCGJ4M::267`) and its self-generated bracketed timestamps **wrap backward** to early-video intervals (`[6s-12s]`, `[8s-18s]`, `[30s-60s]` at `180s+`), destroying temporal grounding.
2. **Monotonic Hallucinated Count Inflation (`0/154` filtered by `F2`):** On `cumulative_counting` and `dedup_counting`, `OneStreamer-4B` never repeats or decrements counts—it strictly increments an implicit counter on every false-alarm emission (`1, 2, 3, ..., 11, ..., 47` on `IquGEf1w-Us` for `5` GTs; `"11"` vs GT `3` at `188s` on `mKuvkN87Whk`). Because the proactive head conditions on its own prior response tokens without an explicit, verifiable event ledger, each spurious emission permanently shifts the running count upward (`15.4%` counting `ContAcc` even after `F1_cd6s`).
3. **Query-Blind Caption Read Failure (`66.7%` failure with keyword present):** `PHCM` captions are generated *without* conditioning on instruction `Q`, yielding `31.3%` (`42/134`) GT keyword recall; even when the GT keyword is present, `28/42` (`66.7%`) still fail (`MnnT5w7Uey8` at `130s`, `PnU1PlgQaUY` at `180s`) because unindexed prose cannot be reliably revised or queried for spatial/state predicates.

---

## 2. Candidate Mechanism: Query-Conditioned Persistent State & Revision (`QC-PSR`)

Replace append-only prose `PHCM` during proactive execution with a bounded, **query-conditioned typed state ledger** updated causally at `1 fps` (or `2–3s` stride) using the frozen VLM backbone + lightweight structured state update/revision pass:

- **Exact Inputs at Tick `t`:** Current visual frame(s) `I_t` (plus short local motion buffer `I_{t-2:t}`), fixed user instruction `Q`, and bounded prior state `S_{t-1}` (no unbounded prose history).
- **Typed State Schema `S_t` (Fixed `O(1)` Token Budget `<= 256` tokens):**
  ```json
  {
    "task_mode": "count_cum | count_dedup | state_monitor | target_ground | event_alert",
    "predicate": "<parsed target condition from Q>",
    "current_value": "<int count | state label | null>",
    "last_confirmed_t": 0,
    "evidence_ledger": [{"t_start": 12, "t_end": 15, "entity_key": "...", "verified": true}],
    "pending_candidate": {"t_first": 48, "hits": 1, "summary": "..."}
  }
  ```
- **Strictly Causal Update & Revision Rule (`S_{t-1}, I_t, Q -> S_t, emit_t`):**
  1. **Query-Conditioned Observation:** Prompt/head evaluates *only* whether `I_t` satisfies `S_{t-1}.predicate` (not open-ended scene captioning).
  2. **Evidence-Gated Confirmation & Dedup/Revision:** A candidate transition or count increment enters `pending_candidate`; it commits to `evidence_ledger` (and increments `current_value` / updates state) **only if** (a) it is not already covered by an overlapping/duplicate `entity_key` or active refractory window (`6s` floor matching `F1_cd6s`), and (b) `I_t` confirms a distinct state transition rather than persistence of a prior state. If a pending candidate is contradicted on `t+1`, **retract** it without incrementing `current_value` (preventing permanent monotonic drift).
  3. **Hard-Bounded Memory Compaction:** `evidence_ledger` is capped at `K <= 16` structured entries with **external system timestamps** (never model-generated `[0s-6s]` strings), eliminating both token blowup and timestamp wrap-around by construction.
- **Expected Failure Modes (Pre-Registered Risks):**
  - *Recall erosion:* Two-step pending confirmation could miss brief `1–2s` instant events and push `B1+B2` `Time R` below the `59.4%` floor.
  - *Entity-key over-merging / under-merging:* Coarse `entity_key` descriptions on `dedup_counting` could collapse distinct characters/rooms (`40by4TniPds`) or split the same entity across camera cuts.
  - *Per-tick latency overhead:* Structured JSON/state decoding at `1 fps` could exceed real-time L4 budget if not gated by a fast standby token or lightweight structured head.

---

## 3. Zero-GPU Offline Pre-Gate (`-04` Logs) & Hard Kill Bar vs. `OneStreamer-4B + F1_cd6s`

### 3.1 Mandatory Zero-GPU Proxy & Ablation Check (Run Before Any GPU Spend)
Before authorizing any Stage 2 GPU inference or fine-tuning, run 3 strictly local (`$0.00`) diagnostics on the verified `-04` logs (`onestreamer_results.json#1797648143149084` + `phcm_traces.json#1797648145299113`):
1. **Oracle Content-Repair Headroom Upper Bound (`-04` Emissions Fixed):** Measure the maximum achievable `B1+B2` `Joint F1` and `180s+` `tp_content` if `OneStreamer-4B + F1_cd6s` timestamps are held fixed and *only* `right_time_wrong_content` emits are corrected (verifying whether fixing content/counting alone—without changing trigger recall—clears the Stage 2 bar with sufficient headroom).
2. **`PHCM` Corruption & Timestamp-Wrap Audit:** Quantify across all `65` videos the exact onset second of (a) non-monotonic/wrapped `[start-end]` timestamps and (b) `>= 0.8` trigram-overlap verbatim repetition loops, verifying correlation with `180s+` `ContAcc` collapse (`2/10 = 20.0%`).
3. **Offline Ledger-vs-Prose Proxy Check:** On the `14` `B1+B2` `180s+` triggers and `6` triaged failure cases, verify how many failures have usable visual/event transitions vs. unrecoverable `PHCM` omissions (confirming whether query-conditioned frame observation is required rather than post-hoc `PHCM` parsing).

### 3.2 Hard Kill Bar vs. `OneStreamer-4B + F1_cd6s` (`B1+B2`, `n=34`, `96` GTs, `±3s` Local `scorer.py`)
| Metric | Mandatory Baseline (`OneStreamer-4B + F1_cd6s`) | Stage 2 Hard Pass Bar (ALL Required) |
|---|---|---|
| **`B1+B2` Joint F1** | **`15.6%`** (`[8.9%, 24.2%]`) | **Strictly `> 15.6%`** with 95% paired video-bootstrap `Δ Joint F1` CI strictly `> 0` |
| **`B1+B2` `180s+` Content Accuracy** | **`20.0%` (`tp_content = 2 / tp_time = 10`)** | **Strictly `tp_content > 2`** (real numerator gain, NOT denominator shrinkage) |
| **`B1+B2` Time Recall Floor** | **`59.4%`** (`180s+`: `71.4%`, `10/14`) | **`Time R >= 59.4%`** (no recall collapse traded for precision/ContAcc) |
| **Overhead Accounting** | `0` added params, `0` VRAM delta, `< 0.1 ms/tick` | Report exact **added parameters**, **peak VRAM delta (GB)**, and **ms/tick latency** vs. `F1_cd6s` |

**Kill Rule:** Fail **any** criterion above -> kill `QC-PSR` immediately without post-hoc threshold tuning.

---

## 4. Parked / Out-of-Scope Notes (Strictly Separated from Stage 2)
- **Compact Edge / Sim-to-Real Control (`INTACT-Zero` and related edge control notes):** Parked outside `OmniPro` / Stage 2; requires separate benchmark/environment scoping and owner authorization.
- **Biology-JEPA / Cross-Domain Transfer References:** Parked outside `OmniPro` / Stage 2; must not be conflated with streaming VLM state-revision hypotheses or used to justify GPU spend on this branch.


---

## 5. Offline `QC-PSR` Schema Examples & Zero-GPU Proxy Dry-Run (`-04` Logs, `$0.00` Spend)

### 5.1 Concrete `<= 256`-Token Typed State Examples (External System Timestamps)

**Example A — `cumulative_counting::mKuvkN87Whk::187` (`t_gt = 188.0s`; Raw emitted `"11"` vs GT `3`):**
```json
{
  "sample_id": "cumulative_counting::mKuvkN87Whk::187",
  "task_mode": "count_cum",
  "predicate": "judo throw lands on red crash mat",
  "t_ext_sec": 188,
  "current_value": 3,
  "last_confirmed_t": 188,
  "evidence_ledger": [
    {"t_ext": 91, "event": "throw_land_red_mat", "status": "confirmed"},
    {"t_ext": 121, "event": "throw_land_red_mat", "status": "confirmed"},
    {"t_ext": 188, "event": "throw_land_red_mat", "status": "confirmed"}
  ],
  "retraction_log": [
    {"t_ext": 81, "raw_emit": "1", "reason": "grip_demo_no_throw_landing"},
    {"t_ext": 137, "raw_emit": "7", "reason": "standing_instruction_retracted"},
    {"t_ext": 178, "raw_emit": "10", "reason": "arm_grip_demo_retracted"}
  ]
}
```
*(148 whitespace/JSON tokens `<= 256`; replaces 10 pre-188s false-positive count increments and corrupted `[6s-12s]` `PHCM` timestamps with external `t_ext`.)*

**Example B — `explicit_target_grounding::PnU1PlgQaUY::75` (`t_gt = 180.0s`; Raw emitted `"bottom-left"` 31x vs GT `"center"`):**
```json
{
  "sample_id": "explicit_target_grounding::PnU1PlgQaUY::75",
  "task_mode": "target_ground",
  "predicate": "watch number in bottom-left changes to '01' -> locate Cobra logo on seconds hand",
  "t_ext_sec": 180,
  "current_value": "center",
  "last_confirmed_t": 180,
  "evidence_ledger": [
    {"t_ext": 180, "trigger": "corner_digit==01", "target_pos": "center", "status": "confirmed"}
  ],
  "retraction_log": [
    {"t_ext": 57, "raw_emit": "bottom-left", "reason": "digit_not_01_and_query_position_echo"},
    {"t_ext": 171, "raw_emit": "bottom-left", "reason": "duplicate_pre_trigger_chatter"}
  ]
}
```
*(126 tokens `<= 256`; separates trigger-region `"bottom-left"` from target-region `"center"`.)*

---

### 5.2 Zero-GPU Replay / Ablation Table (`-04` Logs, `2,000` Paired Video-Bootstrap Replicates vs. `F1_cd6s`)

Executed via `python3 -m omnipro_autopsy.stage2_qcpsr_mock` (full JSON in [qcpsr_mock_metrics.json](qcpsr_mock_metrics.json)):

| Policy (`$0.00` Replay) | `B1+B2` (`n=34`) Emits / TimeR / TimeF1 / ContAcc / **JointF1 (Δ vs `F1_cd6s`)** | `B1+B2` Counting ContAcc / **JointF1** | `B1+B2` `180s+` (`14` GTs) `tp_content / tp_time` / TimeR / **ContAcc** / **JointF1** | Kill Bar Verdict |
|---|---|---|---|---|
| **Raw `OneStreamer-4B`** | `389` / `62.5%` / `24.7%` / `45.0%` / `11.1% (-4.4 pp [-6.6, -2.4])` | `13.8%` / `4.1%` | `2 / 10` / `71.4%` / `20.0%` / `4.4%` | Reference |
| **`F1_cd6s`** *(Mandatory Baseline)* | `238` / **`59.4%`** / **`34.1%`** / **`45.6%`** / **`15.6% (+0.0 pp)`** | `15.4%` / `6.1%` | **`2 / 10`** / **`71.4%`** / **`20.0%`** / **`7.4%`** | **Baseline** |
| **`QC-PSR-Mock` (`cd6s` + Ledger Re-Index + Sem-Dedup)** | `175` / `45.8%` (`-13.5 pp`) / `32.5%` / `40.9%` / `13.3% (-2.3 pp [-8.1, +3.7])` | `26.9%` / `10.6%` (`+4.5 pp`) | **`2 / 8`** / `57.1%` / `25.0%` / `8.9%` | **FAIL** (`JointF1 < 15.6%`, `tp_content == 2`, `TimeR < 59.4%`) |
| **`QC-PSR-Mock-Confirm2`** (`2`-hit `<= 4s` retraction) | `82` / `16.7%` (`-42.7 pp`) / `18.0%` / `62.5%` / `11.2% (-4.3 pp [-17.5, +7.3])` | `54.5%` / `15.0%` | `4 / 5` / `35.7%` / `80.0%` / `25.0%` | **FAIL** (catastrophic `-42.7 pp` `TimeR` collapse) |
| **`Oracle Content-Repair on F1_cd6s`** *(Headroom Upper Bound)* | `238` / `59.4%` / `34.1%` / `100.0%` / **`34.1% (+18.6 pp [+11.2, +26.9])`** | `100.0%` / **`39.4%`** | **`10 / 10`** / `71.4%` / **`100.0%`** / **`37.0%`** | Diagnostic (`+18.6 pp` headroom confirmed) |

---

### 5.3 Falsification Audit: Why a Text-Only / Rule-Based Proxy Cannot Move `180s+` `tp_content` Above `2`

The dry-run **confirms real headroom** (`+18.6 pp` `Joint F1` and `180s+` `tp_content` `2 -> 10` on fixed `F1_cd6s` timestamps), **AND** proves that a stateless/text-only rule-based `QC-PSR` mock **fails the kill bar** (`13.3%` vs `15.6%` `Joint F1`; `180s+` `tp_content` stays at **`2`**, with `25.0% = 2/8` being denominator shrinkage). Inspecting all `8` `right_time_wrong_content` failures at `180s+` identifies the exact **missing information** unavailable to any text-only proxy:
1. **Unverified Pre-180s Visual False Positives (`5/8` failures: `mKuvkN87Whk` x4, `x08xZ_FT_mI` x1):** `OneStreamer-4B` emitted `7–19` non-refractory false counts *before* `180s` (e.g., `81s, 87s, 93s, 122s, 137s, 146s, 178s` on `mKuvkN87Whk`). Once those frames are evicted from the sliding visual window, a text-only ledger cannot distinguish a real judo throw from a standing grip demo—so ledger re-indexing still emits `8` instead of `3` at `188s`.
2. **Unrecorded Missed Visual Events (`1/8`: `40by4TniPds`):** `OneStreamer-4B` under-counted (`2` vs `4` rooms) while `PHCM` looped verbatim on the kitchen; evicted visual frames cannot be recovered from prose.
3. **Query-Conditioned Visual/Spatial Grounding Calibration (`2/8`: `PnU1PlgQaUY`, `TTnnYgoi2FA`):** `OneStreamer-4B` echoed `"bottom-left"` from the query instead of reading `"center"` from the frame (`PnU1PlgQaUY`), and misclassified `"garden path"` as `"boat"` (`TTnnYgoi2FA`). Fixing these requires **query-conditioned visual verification at frame time `I_t`** (before pixel eviction), not post-hoc text filtering.


---

## 6. Falsification Status & Minimal Stage 2 GPU Proposal (NO Launch Authorized)

### 6.1 Formal Falsification Update (Locked)
- **FALSIFIED:** Text-only / rule-based `QC-PSR` mocks (`QC-PSR-Mock`: `13.3%` Joint F1, `45.8%` Time R, `180s+` `tp_content = 2/8`; and `QC-PSR-Mock-Confirm2`: `11.2%` Joint F1, `16.7%` Time R) are **explicitly FALSIFIED** against `OneStreamer-4B + F1_cd6s` (`15.6%` Joint F1, `59.4%` Time R, `180s+` `tp_content = 2/10`).
- **Headroom & Root-Cause Proof:** The **`+18.6 pp` Oracle Content-Repair headroom** (`34.1%` Joint F1, `180s+` `tp_content = 10/10` on fixed `F1_cd6s` timestamps) proves the surviving bottleneck is **query-conditioned frame-time visual verification/grounding (`I_t`) prior to pixel eviction + anti-loop counting state**, not post-hoc text filtering.

### 6.2 Minimal, Bounded Single-Hypothesis Stage 2 GPU Proposal (`QC-FSV`: Query-Conditioned Frame-Time State Verification)
- **Single Hypothesis Tested:** Replacing blind `PHCM` prose at the `238` `F1_cd6s` candidate timestamps across `B1+B2` (`n = 34` visual videos) with a **zero-training, query-conditioned frame-time visual verification pass (`I_{t-2:t}` + `Q` + bounded `<= 256`-token external-timestamp ledger `S_{t-1}`)** using the already-staged frozen `OneStreamer-4B` checkpoint (`0` added parameters, `0` fine-tuning) will:
  1. Reject pre-`180s` false-positive counting events *before* pixel eviction so the causal ledger tracks true counts (anti-loop counting state), and
  2. Re-ground spatial/state predicates directly on `I_{t-2:t}` (eliminating query-position echoing such as `PnU1PlgQaUY`'s `"bottom-left"` vs `"center"`).
- **Cloud Profile & Hard Caps (Strictly `us-central1` ONLY — Zero Cross-Region Pull):**
  - **Compute:** `smolwam-l4` (`1x NVIDIA L4`, `g2-standard-4`, `SPOT` preferred with `STANDARD` fallback **strictly in `us-central1-{a,b,c}` on `psl-p1-iowa`**; **ABORT immediately at `$0.00`** rather than any cross-region AR/GCS pull).
  - **Reused Staged Image & Inputs:** Existing `us-central1` Artifact Registry image `omnipro-autopsy-data@sha256:28d1453e...` (`$0.00` egress, zero rebuild) + recovered `-04` `onestreamer_results.json#1797648143149084`.
  - **Hard Resource Cap:** **`<= 0.50 GPU-h` (`<= 30 min`)** and **`<= $0.80 USD` computed gross** (`plan.py cost smolwam-l4 30` = **`$0.4865` gross**, `1.35x` overhead, zero credits; expected runtime `~15 min` = `6 min` bootstrap + `~8 min` GPU verification across `238` candidate windows).
  - **Auto-Teardown & Checkpointing:** `--termination-time=+35M --instance-termination-action=DELETE`, `--soft-limit-min 22`, flushing & uploading `ckpt_qc_fsv_{08,16,24,34}.json` to GCS every `8` videos, followed by immediate teardown + zero-leak verification (`0` instances, `0` disks, ONLY `psl-p1-iowa`).
  - **Protected Assets Untouched:** ContactWorld (`1 Jan 2027 06:00 UTC`), TaCo (`30 Dec 2026 11:51 UTC`), PR #19, PR #20, PR #21, and sealed splits (`E01`, `P2-A`, `AnyGoal`) remain completely untouched.

### 6.3 Explicit Early-Stop & Hard Kill Rule (Zero Post-Hoc Tuning)
- **Mid-Run Early-Stop Diagnostic (at `16/34` videos checkpoint):** Log interim `Joint F1` and `Time R` vs `F1_cd6s`; abort remaining videos if `Time R` drops `> 10 pp` below `F1_cd6s` on the first `16` videos.
- **Final Hard Kill Bar on `B1+B2` (`n = 34`, `2,000` paired video-bootstrap replicates vs. `OneStreamer-4B + F1_cd6s`):**
  - **MUST** achieve `B1+B2` **`Joint F1 > 15.6%`** (95% paired `Δ` CI strictly `> 0`), **AND**
  - **MUST** achieve `180s+` **`tp_content > 2`** (real numerator gain over `2/10 = 20.0%`, not denominator shrinkage), **AND**
  - **MUST** preserve **`B1+B2` `Time R >= 59.4%`** (no recall collapse), **AND**
  - **MUST** report exact added parameter count (`0`), peak VRAM delta (GB), and per-tick / per-candidate latency overhead (ms).
- **KILL Verdict:** If `QC-FSV` fails **any** criterion above, declare zero-training frame-time verification **FALSIFIED** without post-hoc prompt/threshold tuning, archive exact GCS SHA-256 receipts, and close Stage 2 cleanly.


---

## 7. Executed Stage 2 `QC-FSV` Results & Verdict (`psl-qc-fsv-01`, `0.167 GPU-h`, `$0.1784` Computed Gross)

### 7.1 Execution, Cost & Artifact Receipts
- **Run:** `psl-qc-fsv-01` (`us-central1-a`, `SPOT g2-standard-4`, `1x NVIDIA L4`, `$0.00` egress, reusing `omnipro-autopsy-data@sha256:28d1453e...` and `onestreamer_results.json#1797648143149084`).
- **Compute & Cost:** **`602s = 10.0 min = 0.167 GPU-h`** (`<= 0.50 GPU-h` cap); computed gross list-rate (`plan.py cost smolwam-l4 11`, `1.35x` overhead, zero credits) = **`$0.1784 USD`** (`<= $0.80` cap; actual SPOT rate lower).
- **Zero-Leak Verification:** `psl-qc-fsv-01` deleted immediately; `0` active GCE instances, `0` active disks, `0` Batch jobs (`us-central1`), ONLY `psl-p1-iowa` in `psl-p1-vpc` (`check_readiness.py` blocked only on known expired local `rclone` OAuth token `psl-gdrive: invalid_grant`).
- **Authoritative GCS Exact-Generation URIs & Verified SHA-256s:**
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-qc-fsv-01/receipt.json#1798080336391151` (`1,653 B`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-qc-fsv-01/qc_fsv_metrics.json#1798080337036986` (`sha256: b503f412f08ee1ab1a88d698af4a12b7e0959c0e027dfb66df019a167bf04ac0`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-qc-fsv-01/qc_fsv_results.json#1798080337694638` (`sha256: 0a91c514c51a1bd7cce3560e0b65a12207cba18dbc0fedd1cb0707244dc4f7ef`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-qc-fsv-01/runtime.log#1798080338359004` (`sha256: 26b85f640d262678edef06a0bcc6df64f84c3894af34954df15d01d59aee80dd`)
- **Overhead Accounting:** `0` added parameters, `8.40 GB` peak VRAM, `100.0%` (`116/116`) valid JSON parse rate, `874.0 ms` mean (`1,461.9 ms` p95) latency per candidate window.

### 7.2 Results vs. `OneStreamer-4B + F1_cd6s` (Early-Stopped at `16/34` Videos per Locked Rule)

| Slice (`n` Evaluated Before Early-Stop) | Policy | Emits | `tp_time` / `tp_content` | **Time R (Δ vs `F1_cd6s`)** | Time F1 | **ContAcc (Δ)** | **Joint F1 (Δ [95% CI])** |
|---|---|---:|---|---:|---:|---:|---|
| **`B1_visual_only` (`n=16`, `45` GTs)** | `OneStreamer-4B + F1_cd6s` | `116` | `27` / `13` | **`60.0%`** | `33.5%` | `48.1%` | `16.2%` |
| **`B1_visual_only` (`n=16`, `45` GTs)** | **`QC-FSV` (`confirmed=52`, `retracted=64`)** | `52` | `20` / **`15`** | **`44.4%` (`-15.6 pp [-29.6, -4.3]`)** | `41.2%` | **`75.0%` (`+26.9 pp`)** | **`30.9%` (`+14.8 pp [-4.3, +32.5]`)** |
| **`B1` Counting (`n=4`, `21` GTs)** | `OneStreamer-4B + F1_cd6s` | `44` | `12` / `2` | `57.1%` | `36.9%` | `16.7%` | `6.1%` |
| **`B1` Counting (`n=4`, `21` GTs)** | **`QC-FSV`** | `11` | `7` / **`6`** | `33.3%` (`-23.8 pp [-45.5, -5.3]`) | `43.8%` | **`85.7%` (`+69.1 pp [0.0, +91.7]`)** | **`37.5%` (`+31.4 pp [0.0, +71.1]`)** |

### 7.3 Explicit Verdict: **`KILL`** (No Post-Hoc Tuning)
- **Locked Early-Stop Triggered:** At `16/34` videos, `QC-FSV` dropped `Time R` by **`-15.6 pp`** (`60.0% -> 44.4%`), exceeding the locked `> 10 pp` early-stop threshold (`EARLY_STOP_TIME_R_COLLAPSE`) and failing the `Time R >= 59.4%` floor; `B2_long_180s` (`180s+`) was therefore not evaluated (`tp_content = 0` at `180s+`) and the `16`-video `Δ Joint F1` 95% CI (`[-4.3, +32.5]`) spanned `0`.
- **Faithful Verdict:** Zero-training `QC-FSV` with binary `confirmed: true/false` retraction is declared **FALSIFIED / KILLED** without post-hoc tuning.
- **Diagnostic Note (Observed, Not Tuned):** Even though binary retraction over-pruned `55.2%` (`64/116`) of candidates and collapsed recall, query-conditioned frame-time re-grounding + external-timestamp ledger counting **increased real `tp_content` (`13 -> 15` overall; `2 -> 6` on counting)**, lifting `ContAcc` (`48.1% -> 75.0%`; counting `16.7% -> 85.7%`) and `Joint F1` (`16.2% -> 30.9%`; counting `6.1% -> 37.5%`). No follow-up run is authorized without explicit owner approval.


### 7.4 Zero-GPU Accounting Audit (`qc_fsv_results.json` Only) & PR #22 Closeout Recommendation
Decomposing the `116` `F1_cd6s` candidates across the `16` evaluated `B1_visual_only` videos:
- **Retraction Half (`64` retracted candidates):** **`57/64` (`89.1%`)** removed genuine false alarms (precision gain `+15.2 pp`), while **`7/64` (`10.9%`)** hit true GTs (`6/7` already had wrong content under `F1_cd6s`; only `1/7` was a `TP_joint` lost), causing the `-15.6 pp` `Time R` drop that triggered `EARLY_STOP_TIME_R_COLLAPSE`. On counting (`n=4`): `28/33` (`84.8%`) removed false alarms vs. `5/33` (`15.2%`) true-GT hits.
- **Kept-Candidate Re-Grounding / Ledger Half (`52` kept; `20` true-GT matches):** The `tp_content` lift (`13 -> 15` overall; `2 -> 6` counting) came **directly from frame-time re-grounding & ledger updates on kept candidates**, not retraction:
  - **`wrong -> right` fixes: `+6`** (`cumulative_counting::oBvw8UmeeHs::196` `3,6,7,8 -> 2,3,4,5`; `explicit_target_grounding::PsFHyVssjAc::147` `top-center -> center`; `snapshot_counting::-l9fxSCGJ4M::267` `1 -> 2`).
  - **`right -> wrong` regressions: `-3`** (`0` on counting); `right -> right = 9`; `wrong -> wrong = 2`.
  - Exact net `tp_content` identity: `13 (F1_cd6s) - 1 (retracted TP_joint) - 3 (kept regressions) + 6 (kept fixes) = 15` (`+2` net overall; counting: `2 + 4 - 0 = 6`, `+4` net with `0` regressions).
- **Closeout Recommendation:** **Merge Draft PR #22 as a closed negative / `KILL` record** (preserving `QC-FSV` as `KILLED` with zero post-hoc tuning, keeping compact edge/sim-to-real `INTACT-Zero` and biology-JEPA transfer strictly parked outside PR #22) before any future Stage 2 proposal is drafted on a fresh branch.
