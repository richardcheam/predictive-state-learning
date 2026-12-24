# Pre-Registered Powered Replication Spec — Stage 2 `QC-NRG` (`N = 100` Disjoint `B1+B2` Videos)

**Status:** Docs-Only Proposal — **NO Launch or GPU Spend Authorized Yet** (`$0.00` spent).  
**Branch:** `research/stage2-qc-nrg-power-spec` (branched from merged PR #24 `research/contactworld-system-readiness` @ `4c0d0bee70b2f0bb0326cf3a7c32244fe7567a80`).  
**Prior Closed Record:** Pilot `psl-qc-nrg-01` (`n = 34`, `0.192 GPU-h` / `$0.1946` gross) remains strictly **`KILLED`** because its 95% paired `Δ Joint F1` CI (`[-0.63 pp, +11.11 pp]`) crossed `0` by `0.63 pp` despite `+4.8 pp` point gain (`15.6% -> 20.4%`), `Δ Time R == 0.0 pp`, and doubled `180s+` `tp_content` (`2 -> 4`).

---

## 1. Local Power & Bootstrap Sample-Size Analysis (`qc_nrg_results.json`, `n_0 = 34`)

Using the exact empirical variance of paired video-level `Δ Joint F1` (`QC-NRG - F1_cd6s`) from `qc_nrg_results.json`:
- **Pilot (`n_0 = 34`):** `obs_delta = +4.79 pp`, `boot_SE = 2.93 pp`, `z = 1.633`, `95% CI = [-0.56, +11.14] pp` (`4,000` reps).
- **Analytical Normal Approximation (two-sided `α = 0.05`):** `50%` power -> `N = 49`; **`80%` power -> `N = 101`**; **`90%` power -> `N = 134`**.
- **Nested Monte Carlo Paired Bootstrap (`500` outer × `400` inner):**

| Sample Size `N` (Videos) | Empirical Power `P(95% CI_low > 0)` | Median `95% CI_low` |
|---:|---:|---:|
| `34` *(pilot)* | `40.6%` | `+0.00 pp` |
| `50` | `60.2%` | `+0.73 pp` |
| `68` | `73.6%` | `+1.13 pp` |
| `80` | `79.2%` | `+1.39 pp` |
| **`100` *(recommended target)*** | **`89.6%`** | **`+1.65 pp`** |
| `120` | `91.2%` | `+1.94 pp` |
| `150` | `97.0%` | `+2.30 pp` |

**Design Target:** **`N = 100` fresh, strictly disjoint `B1_visual_only + B2_long_180s` videos** (stratified `~70` `B1_visual_only` + `~30` `B2_long_180s`, zero overlap with the `34` pilot videos, deterministic seed, all from the 7 local exact-match `OmniPro` tasks with zero external LLM judge).

---

## 2. Hardened JSON Schema & Parser Audit (`omnipro_autopsy/stage2_qc_nrg.py`)

Inspected all **`24/192` (`12.5%`)** non-strict outputs from `qc_nrg_results.json`:
- **`23/24` (`explicit_target_grounding`):** Unambiguous prose responses of the form `"The given object is located in the <region> (region|area) of the (frame|image)."`
- **`1/24` (`dedup_counting`):** Malformed unquoted value `'{"new_event": true, a group of migrants with luggage}'`.
- **Hardening Applied & Tested (`22/22` local tests passing):**
  1. **Prompt Hardening:** Added explicit strict-JSON one-line examples + `"Output ONLY valid JSON with no prose."` to `build_nrg_prompt` for `MONOTONIC_COUNT_TASKS` and `explicit_target_grounding`.
  2. **Parser Hardening (`parse_nrg_json`):** Strips markdown fences, repairs unquoted-event JSON (`parse_mode = "repaired_json"`), prioritizes explicit spatial-location prose phrasing (`"located in the <region>"`) with word-boundary 9-grid matching (`parse_mode = "prose_fallback"`), and logs explicit `parse_mode` telemetry (`strict_json | repaired_json | prose_fallback | unparsed`).
  3. **Regression Test:** `test_stage2_qc_nrg_hardened_parser_against_all_24_real_nonstrict_traces` replays all `24` real non-strict outputs from `qc_nrg_results.json` and verifies `24/24` extract clean canonical payloads.

---

## 3. Pre-Registered Hypothesis, `us-central1` Budget Cap & Hard Kill Bar (NO Launch Yet)

### 3.1 Single Pre-Registered Hypothesis
On `N = 100` **strictly disjoint** `B1+B2` `OmniPro` videos, zero-training non-retracting frame-time re-grounding + external-timestamp ledger (`QC-NRG`, `0` added params, `0` training, `0` retractions) applied to `OneStreamer-4B + F1_cd6s` candidates will significantly improve `Joint F1` and `180s+` `tp_content` with `Δ Time R == 0.0 pp`.

### 3.2 Cloud Profile & Hard Budget Cap (`us-central1` Only — Zero Cross-Region Pull)
- **Compute:** `smolwam-l4` (`1x NVIDIA L4`, `g2-standard-4`, `SPOT` preferred with `STANDARD` fallback **strictly in `us-central1-{a,b,c}` on `psl-p1-iowa`**; **ABORT immediately** rather than any cross-region AR/GCS pull).
- **Workload Breakdown (`N = 100` fresh videos):** ~`100 min` `OneStreamer-4B` online baseline + ~`13 min` `QC-NRG` re-grounding + ~`12 min` staging/bootstrap = `~125 min` (`2.1 GPU-h` expected).
- **Hard Cap:** **`<= 2.50 GPU-h` (`150 min`)** and **`<= $3.00 USD` computed gross** (`plan.py cost smolwam-l4 150` = **`$2.4324` gross**, `1.35x` overhead, zero credits; actual SPOT rate lower), `--termination-time=+160M --instance-termination-action=DELETE`, GCS checkpoint/upload every `10` videos (`ckpt_nrg_rep_{10..100}.json`).
- **Protected Assets Untouched:** TaCo (`30 Dec`), ContactWorld (`1 Jan 2027`), sealed splits (`E01`, `P2-A`, `AnyGoal`), and parked edge/sim-to-real (`INTACT-Zero`) & biology-JEPA transfer workstreams remain untouched.

### 3.3 Pre-Registered Early-Stop & Hard Kill Bar (Zero Post-Hoc Tuning)
| Criterion | Hard Pass Bar (ALL Required vs. Paired `OneStreamer-4B + F1_cd6s` on `N = 100`) |
|---|---|
| **Mid-Run Early-Stop (`50/100` videos)** | Abort immediately if `Δ Joint F1 <= +1.0 pp` OR `Δ tp_content <= 0` on the first `50` videos |
| **Primary: `B1+B2` `Joint F1` (`N = 100`)** | **`Δ Joint F1 >= +3.0 pp`** AND **95% paired video-bootstrap `Δ Joint F1` CI strictly `> 0.0`** |
| **Long-Horizon: `180s+` `tp_content`** | **Strictly `Δ tp_content > 0`** (real numerator gain with `0` denominator shrinkage) |
| **Recall Invariant (`Δ Time R`)** | **Exact `Δ Time R == 0.0 pp`** (verified by `0` retractions) |
| **Strict-JSON Parse Hygiene** | **`strict_json` rate `>= 90%`** (reporting exact `strict_json` / `repaired_json` / `prose_fallback` split and confirming primary pass holds on `strict_json` alone) |
| **Overhead Accounting** | `0` added params; report peak VRAM (GB) and mean/p95 ms per VLM call |

**KILL Rule:** Fail **any** row above -> declare zero-training `QC-NRG` **permanently FALSIFIED** on `OmniPro` without post-hoc tuning, tear down compute immediately, and archive SHA-256 receipts.
