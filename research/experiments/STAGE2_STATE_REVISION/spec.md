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
