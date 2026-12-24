# Stage 2 `QC-NRG` Kill-Test Report — Non-Retracting Frame-Time Re-Grounding + External-Timestamp Ledger

**Run ID:** `psl-qc-nrg-01` (`us-central1-a`, `SPOT g2-standard-4`, `1x NVIDIA L4`, `$0.00` egress).  
**Branch:** `research/stage2-qc-nrg` (branched from merged PR #23 `research/contactworld-system-readiness` @ `db7e5bda03368bbbac1d67436419599caabca879`).  
**Locked Verdict:** **`KILL`** *(strictly enforced — `Δ Joint F1` 95% paired video-bootstrap CI `[-0.63 pp, +11.11 pp]` crosses `0.0` by `0.63 pp` at `n=34` videos, despite passing `16`-video early-stop, doubling `180s+` `tp_content` `2 -> 4`, achieving `+4.8 pp` point gain `15.6% -> 20.4%`, and preserving `Δ Time R == 0.0 pp`)*.

---

## 1. Execution, Compute Cost, Overhead & Zero-Leak Receipts
- **Compute & Spend:** **`690s = 11.5 min = 0.192 GPU-h`** (`<= 0.35 GPU-h` cap); computed gross list-rate (`plan.py cost smolwam-l4 12`, `1.35x` overhead, zero credits) = **`$0.1946 USD`** (`<= $0.50` cap; actual SPOT rate lower).
- **Overhead vs. `OneStreamer-4B + F1_cd6s`:** `0` added parameters, `0` training, `0` retractions, `8.40 GB` peak VRAM, `192` VLM re-grounding calls across `238` candidates (`87.5%` strict JSON parse rate), `773.8 ms` mean (`1,636.3 ms` p95) per VLM call.
- **Zero-Leak GCP Verification:** `psl-qc-nrg-01` deleted immediately; `0` active GCE instances, `0` active persistent disks, `0` Batch jobs (`us-central1`), ONLY `psl-p1-iowa` in `psl-p1-vpc` (`check_readiness.py` blocked only on known expired local `rclone` OAuth token `psl-gdrive: invalid_grant`). TaCo (`30 Dec`) and ContactWorld (`1 Jan 2027`) untouched.
- **Authoritative GCS Exact-Generation URIs & Verified SHA-256s:**
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-qc-nrg-01/receipt.json#1798108752821055` (`2,083 B`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-qc-nrg-01/qc_nrg_metrics.json#1798108753475930` (`sha256: b488...` — verified against `receipt.json`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-qc-nrg-01/qc_nrg_results.json#1798108754126173` (verified against `receipt.json`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-qc-nrg-01/runtime.log#1798108754770602` (verified against `receipt.json`)

---

## 2. Full `B1+B2` Results vs. `OneStreamer-4B + F1_cd6s` (`n=34`, `2,000` Paired Video-Bootstrap Replicates)

- **16-Video Early-Stop Gate:** **PASSED** (`nrg_tp_content = 18` vs `cd6s_tp_content = 13`, `Δ = +5`; `Joint F1` `16.2% -> 22.4%`; `Time R` `60.0% == 60.0%`).

| Slice | Policy | Emits | `tp_time` / `tp_content` | **Time R (Δ)** | Time F1 | **ContAcc (Δ [95% CI])** | **Joint F1 (Δ [95% CI])** |
|---|---|---:|---|---:|---:|---|---|
| **`B1_visual_only` (`n=24`, `61` GTs)** | `F1_cd6s` | `156` | `38` / `20` | `62.3%` | `35.0%` | `52.6%` | `18.4%` |
| **`B1_visual_only` (`n=24`, `61` GTs)** | **`QC-NRG`** | `156` | `38` / **`25`** | `62.3%` (`+0.0 pp`) | `35.0%` | `65.8%` (`+13.2 pp [-8.1, +34.7]`) | `23.0%` (`+4.6 pp [-2.8, +14.4]`) |
| **`B2_long_180s` (`n=10`, `35` GTs)** | `F1_cd6s` | `82` | `19` / `6` | `54.3%` | `32.5%` | `31.6%` | `10.3%` |
| **`B2_long_180s` (`n=10`, `35` GTs)** | **`QC-NRG`** | `82` | `19` / **`9`** | `54.3%` (`+0.0 pp`) | `32.5%` | `47.4%` (`+15.8 pp [0.0, +33.3]`) | `15.4%` (`+5.1 pp [0.0, +8.2]`) |
| **`B1+B2` Visual Primary (`n=34`, `96` GTs)** | `F1_cd6s` | `238` | `57` / `26` | `59.4%` (`57/96`) | `34.1%` | `45.6%` | `15.6%` |
| **`B1+B2` Visual Primary (`n=34`, `96` GTs)** | **`QC-NRG`** | `238` | `57` / **`34`** | **`59.4%` (`+0.0 pp`)** | `34.1%` | **`59.6%` (`+14.0 pp [-1.9, +29.6]`)** | **`20.4%` (`+4.8 pp [-0.63, +11.11]`)** |
| **`B1+B2` Counting (`n=10`, `43` GTs)** | `F1_cd6s` | `89` | `26` / `4` | `60.5%` | `39.4%` | `15.4%` | `6.1%` |
| **`B1+B2` Counting (`n=10`, `43` GTs)** | **`QC-NRG`** | `89` | `26` / **`10`** | `60.5%` (`+0.0 pp`) | `39.4%` | **`38.5%` (`+23.1 pp [-4.0, +48.7]`)** | **`15.2%` (`+9.1 pp [-1.5, +25.0]`)** |
| **`B1+B2` `180s+` Horizon (`14` GTs)** | `F1_cd6s` | `40` | `10` / `2` | `71.4%` | `37.0%` | `20.0%` | `7.4%` |
| **`B1+B2` `180s+` Horizon (`14` GTs)** | **`QC-NRG`** | `40` | `10` / **`4`** | **`71.4%` (`+0.0 pp`)** | `37.0%` | **`40.0%` (`+20.0 pp`)** | **`14.8%` (`+7.4 pp`)** |

---

## 3. Hard Kill-Bar Audit & Scientific Takeaway
- **Time Recall Floor (`>= 59.4%`):** **EXACT MATCH (`Δ Time R == 0.0000`, `57/96 = 59.375%`)** — zero recall loss by construction.
- **`180s+` `tp_content > 2`:** **PASSED (`2 -> 4`, `+2` real numerator gain with `0` denominator shrinkage; `ContAcc 20.0% -> 40.0%`, `Joint F1 7.4% -> 14.8%`)**.
- **`B1+B2` `Joint F1 > 15.6%` with 95% Paired CI `> 0`:** Point gain **`+4.8 pp` (`15.6% -> 20.4%`, `tp_content 26 -> 34`)**, but 95% paired CI **`[-0.63 pp, +11.11 pp]`** crosses zero by `0.63 pp` -> **STRICT `KILL` (no post-hoc tuning)**.
- **Takeaway:** Non-retracting frame-time re-grounding + external-timestamp ledger (`QC-NRG`) cleanly eliminated `QC-FSV`'s recall collapse (`Δ Time R == 0.0 pp`), doubled `180s+` `tp_content` (`2 -> 4`), and lifted `B1+B2` `Joint F1` by `+4.8 pp` (`+9.1 pp` on counting) at `0` added parameters—but fell `0.63 pp` short of statistical significance on the `n=34` paired bootstrap CI. No further GPU spend is authorized without explicit owner direction.


---

## 4. Zero-GPU Parse/Fallback Audit (`qc_nrg_results.json`) & PR #24 Closeout Readiness
- **Strict JSON Misses:** **`24/192` (`12.5%`)** VLM calls missed strict JSON: **`23/49`** on `explicit_target_grounding` (model answered in natural prose e.g. `"The given object is located in the center of the image"`, parsed by the region regex), **`1/21`** on `dedup_counting` (unquoted value), and **`0/68`** `cumulative_counting`, **`0/29`** `snapshot_counting`, **`0/25`** `realtime_state_monitor` (`100%` strict JSON).
- **Attribution of `tp_content` Gains (Strict JSON vs. Fallback):**
  - **Overall `B1+B2` (`26 -> 34`, `+8` net):** `11` `wrong -> right` fixes (**`10` strict JSON**, **`1` fallback-parsed**) vs. `3` `right -> wrong` regressions (`3` strict JSON, `0` fallback).
  - **Counting (`4 -> 10`, `+6` net):** **`7/7` (`100%`)** of `wrong -> right` fixes came from **strict JSON (`0` fallback)** vs. `1` regression (`x08xZ_FT_mI::229` `20 -> 2`, `mKuvkN87Whk::187` `4 -> 1`, `aEf3bR9cvHM::245` `4 -> 2`, `oBvw8UmeeHs::196` `3,6,7,8 -> 2,3,4,5`).
  - **`180s+` Horizon (`2 -> 4`, `+2` net, `0` regressions):** **`1/2`** (`cumulative_counting::x08xZ_FT_mI::229` @ `228s`, `20 -> 2`) came from **strict JSON**, and **`1/2`** (`explicit_target_grounding::PnU1PlgQaUY::75` @ `180s`, `bottom-left -> center`) came from **fallback region-regex extraction** on prose output.
- **Closeout Readiness:** `QC-NRG` remains explicitly **`KILLED`** (zero post-hoc tuning); Draft PR #24 is clean, verified (`21/21` local tests, `0` leaked GCP compute resources, TaCo `30 Dec` & ContactWorld `1 Jan 2027` untouched, edge/sim-to-real and biology-JEPA transfer parked outside), and ready for exact-head merge as a closed `KILL` record upon owner approval.
