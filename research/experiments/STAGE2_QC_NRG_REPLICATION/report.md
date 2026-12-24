# Stage 2 Powered Replication Report — `QC-NRG` on Disjoint `B1+B2` (`psl-qc-nrg-rep-01..03`)

**Final Verdict:** **`NO` / `KILL`** *(Early-stopped cleanly at `50/100` disjoint videos per pre-registered rule: `Δ Joint F1 = +0.00 pp [-5.25, +4.66]`, `Δ tp_content = 0`; zero post-hoc tuning)*.  
**Branch:** `research/stage2-qc-nrg-power-spec` (Draft PR #25, base `4c0d0bee70b2f0bb0326cf3a7c32244fe7567a80`).  
**Slice:** First `50/100` videos of strictly disjoint `slice_manifest_n100.json` (`35` `B1_visual_only` + `15` `B2_long_180s`, `0` overlap with Stage 1 pilot, `175` GTs including `27` at `180s+`, `311` `F1_cd6s` candidates, `251` VLM calls).

---

## 1. Compute, Overhead, Receipts & Zero-Leak Verification
- **Runs (`us-central1` ONLY, `$0.00` egress):**
  - `psl-qc-nrg-rep-01` (`us-central1-a` `SPOT`, `8.7m`, arg fix), `psl-qc-nrg-rep-02` (`us-central1-a` `SPOT`, `31.8m`, preempted after saving `ckpt_nrg_rep_010.json#1798113073881098`), `psl-qc-nrg-rep-03` (`us-central1-b` `STANDARD`, `67.6m`, resumed from `ckpt_010` and exited cleanly `rc=0` at `50/100` early-stop).
- **Cumulative Compute & Spend:** **`108.1 min = 1.80 GPU-h`** (`<= 2.50 GPU-h` cap); computed gross list-rate (`plan.py cost smolwam-l4 109`, `1.35x` overhead, zero credits) = **`$1.7676 USD`** (`<= $3.00` cap).
- **Overhead & Parse Hygiene:** `0` added params, `0` training, `0` retractions, `9.34 GB` peak VRAM, **`100.0%` (`251/251`) `strict_json`** (prompt hardening completely eliminated the pilot's `12.5%` non-strict rate!), `845.7 ms` mean (`1,245.1 ms` p95) per VLM call.
- **Zero-Leak Cleanup:** `psl-qc-nrg-rep-03` deleted; `0` active GCE instances, `0` active disks, `0` Batch jobs (`us-central1`), ONLY `psl-p1-iowa` in `psl-p1-vpc`. TaCo (`30 Dec 2026`), ContactWorld (`1 Jan 2027`), OmniPro AR (`7 Jan 2027`), and sealed splits untouched.
- **Authoritative GCS Exact-Generation URIs & Verified SHA-256s:**
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-qc-nrg-rep-03/receipt.json#1798120292397132` (`2,489 B`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-qc-nrg-rep-03/rep100_metrics.json#1798120293068089` (`sha256: 008792e9e6359c010dd531d5712afde4ba1c887c3eb1ca8f6cb73ae2cc4e4417`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-qc-nrg-rep-03/rep100_nrg_results.json#1798120293743449` (`sha256: 42444271fc4b7113a68f3dc5072eceba8f21373588ff0f7a27062917ebdb2998`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-qc-nrg-rep-03/rep100_cd6s_results.json#1798120294407646` (`sha256: 75bfc749819f10549f2b70e04c84486214c3a6c4cf723d7b12a381cc2c3d2ae5`)
  - `gs://predictive-state-learning-p1-artifacts/runs/psl-qc-nrg-rep-03/runtime.log#1798120295075319` (`sha256: 98d4a3ff8d72e6904fefbc02485ab75a6a63d9beaaba46c204894d81152b00a7`)

---

## 2. Disjoint `50`-Video Results vs. `OneStreamer-4B + F1_cd6s` (`2,000` Paired Video-Bootstrap Replicates)

| Slice (`n=50` Disjoint) | Emits | `tp_time` | `tp_content` (`F1_cd6s` -> `QC-NRG`) | **Time R (Δ)** | **ContAcc (Δ)** | **Joint F1 (Δ [95% CI])** |
|---|---:|---:|---|---:|---:|---|
| **`B1_visual_only` (`n=35`)** | `138` | `53` | `39 -> 32` (`-7`) | `47.8%` (`+0.0 pp`) | `73.6% -> 60.4%` (**`-13.2 pp`**) | `31.3% -> 25.7%` (**`-5.62 pp [-13.23, +0.93]`**) |
| **`B2_long_180s` (`n=15`)** | `173` | `35` | `8 -> 15` (**`+7`**) | `54.7%` (`+0.0 pp`) | `22.9% -> 42.9%` (**`+20.0 pp`**) | `6.8% -> 12.7%` (**`+5.91 pp [+0.87, +11.71]`**) |
| **`B1+B2` Primary (`n=50`)** | `311` | `88` | **`47 -> 47` (`0`)** | **`50.3%` (`+0.0 pp`)** | **`53.4% -> 53.4%` (`+0.0 pp`)** | **`19.3% -> 19.3%` (`+0.00 pp [-5.25, +4.66]`)** |
| **`B1+B2` Counting** | `164` | `52` | `14 -> 22` (`+8`) | `52.0%` (`+0.0 pp`) | `26.9% -> 42.3%` (`+15.4 pp`) | `10.6% -> 16.7%` (`+6.06 pp [-0.84, +12.12]`) |
| **`B1+B2` `180s+` (`27` GTs)** | `115` | `20` | **`3 -> 9` (`+6`, 3x!)** | `74.1%` (`+0.0 pp`) | **`15.0% -> 45.0%` (`+30.0 pp`)** | **`4.2% -> 12.7%` (`+8.5 pp`)** |

*(Because `strict_json` rate was `100.0%` [`251/251`], `strict_json`-only metrics are bit-for-bit identical to full `QC-NRG`.)*

---

## 3. Scientific Diagnosis & Final Closure
- **Why Overall `B1+B2` Was Exactly `0.00 pp`:** On short/medium videos (`B1_visual_only`, `n=35`), `OneStreamer-4B + F1_cd6s` had not yet entered `PHCM` drift (`73.6%` `ContAcc`), so stateless 3-frame re-grounding *degraded* content (`-7` net regressions, `-5.62 pp` `Joint F1`). On long-horizon videos (`B2_long_180s`, `n=15`) and `180s+` triggers (`27` GTs), `QC-NRG` replicated strongly (`+5.91 pp [+0.87, +11.71]` `Joint F1` on `B2`; `180s+` `tp_content` **tripled `3/20 -> 9/20`**). The `-7` short-horizon regressions cancelled the `+7` long-horizon gains identically.
- **Final Verdict:** **`NO` / `KILL`** for uniform zero-training `QC-NRG` on `OmniPro` `B1+B2`. Stage 2 `OmniPro` experimentation is **permanently closed** unless the owner explicitly authorizes a fresh hypothesis; zero further GPU spend is authorized.
