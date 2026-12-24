# Post-Kill Takeaways — Stage 2 `QC-FSV` (`psl-qc-fsv-01`)

**Status:** Docs-Only Record (`$0.00` spend, zero GPU launches).  
**Branch:** `research/stage2-post-kill-notes` (branched from merged PR #22 `research/contactworld-system-readiness` @ `34fd925c8cab694fac4650b5d83474c0eb41e4e6`).  
**Closed Record:** `QC-FSV` (`psl-qc-fsv-01`, `0.167 GPU-h` / `$0.1784` computed gross) remains permanently **`KILLED`** (`EARLY_STOP_TIME_R_COLLAPSE` at `16/34` videos; zero post-hoc tuning; PR #22 merged as closed negative/kill record).

---

## 1. Exact Zero-GPU Accounting Split (`qc_fsv_results.json` — Early-Stopped `B1_visual_only` Slice, `n=16`, Not Full `B1+B2`)

*Scope note:* These counts cover **only the early-stopped `16/34` `B1_visual_only` slice** (`45` GTs, `116` `F1_cd6s` candidates; `0` `B2_long_180s` / `180s+` videos evaluated) and do **not** represent full `B1+B2`.

| Component | Exact Breakdown | Observed Metric Effect |
|---|---|---|
| **Retraction Half (`64` retracted of `116`)** | **`57/64` (`89.1%`)** false alarms pruned vs. **`7/64` (`10.9%`)** true-GT hits (`6/7` already wrong-content under `F1_cd6s`; `1/7` `TP_joint` lost). Counting (`n=4`): `28/33` (`84.8%`) FA pruned vs. `5/33` (`15.2%`) GT hits. | Precision rose (`+15.2 pp`, `23.3% -> 38.5%`), but `Time R` dropped **`-15.6 pp`** (`60.0% -> 44.4%`), tripping the locked `> 10 pp` early-stop kill rule. |
| **Kept-Candidate Re-Grounding / Ledger Half (`52` kept; `20` true-GT matches)** | **`+6` real `wrong -> right` fixes** (`oBvw8UmeeHs` `3,6,7,8 -> 2,3,4,5`; `PsFHyVssjAc` `top-center -> center`; `-l9fxSCGJ4M` `1 -> 2`) vs. **`-3` `right -> wrong` regressions** (`0` on counting), `9` `right -> right`, `2` `wrong -> wrong`. | **Exact net `tp_content` identity:** `13 (F1_cd6s) - 1 (retracted TP_joint) - 3 (kept regressions) + 6 (kept fixes) = 15` (`+2` net overall). **Counting exact identity:** `2 + 4 - 0 = 6` (`+4` net, `0` regressions; `ContAcc 16.7% -> 85.7%`, `Joint F1 6.1% -> 37.5%`). |

**Core Diagnostic Takeaway:** Binary retraction was the sole cause of the `KILL` (`Time R` collapse). All genuine content/counting gains (`+6` fixes, `0` counting regressions) came from **query-conditioned frame-time re-grounding and external-timestamp ledger updates on kept candidates**.

---

## 2. Explicit Governance Boundary Before Any Future GPU Spend

1. **Do NOT Re-Launch Binary Retraction:** Zero-training binary `confirmed: true/false` retraction (`QC-FSV`) is permanently closed/falsified alongside unconditioned `V-JEPA 2.1` surprise/shift, `Audio-JEPA` shift, `F1` cooldown as a learned gate, `F2` monotonicity, `F3` `PHCM`-keyword abstention, and text-only `QC-PSR` mocks.
2. **Requirement for Any Future Kept-Candidate Re-Grounding / Ledger Hypothesis:** If the owner later authorizes testing a **non-retracting** frame-time re-grounding / ledger-update pass on `B1+B2` (`n=34`, including `B2_long_180s` `180s+`), the protocol **MUST**:
   - Include a **paired non-retracting control** (guaranteeing `Δ Time R == 0.0 pp` vs. `OneStreamer-4B + F1_cd6s` `59.4%` floor by construction),
   - Beat `OneStreamer-4B + F1_cd6s` on `B1+B2` (`Joint F1 > 15.6%` with 95% paired video-bootstrap `Δ` CI `> 0`) **AND** `180s+` `tp_content > 2` (real numerator gain over `2/10 = 20.0%`),
   - Report exact added parameter count, peak VRAM delta, and per-candidate latency overhead (`ms`).
3. **Minimal Paired-Control Proposal (Docs Only — NO Launch Authorized): "No-Retraction Re-Grounding Check" (`QC-NRG`):**
   - **Mechanism & Candidate Count:** Kept-candidate frame-time re-grounding + external-timestamp ledger **ONLY** (`0` retractions -> `Δ Time R == 0.0 pp` guaranteed by construction) over all **`238` `F1_cd6s` candidates across full `B1+B2` (`n = 34`, including all `14` `180s+` GTs)** vs. `OneStreamer-4B + F1_cd6s` (`0` added params, `0` training).
   - **Cloud & Hard Cap:** Strictly `us-central1-{a,b,c}` on `psl-p1-iowa` (`SPOT g2-standard-4`, reusing `omnipro-autopsy-data@sha256:28d1453e...`, `$0.00` egress; ABORT immediately rather than any cross-region pull), **`<= 0.35 GPU-h` (`<= 21 min`) / `<= $0.50 USD` gross** (expected `~10–12 min` wall-clock; `--termination-time=+25M --instance-termination-action=DELETE`, GCS checkpoints every `8` videos).
   - **Early-Stop & Kill Rule:** Early-stop at `16/34` videos if `Δ tp_content <= 0` vs. `F1_cd6s` (`<= 13`); **KILL** on full `B1+B2` if `Joint F1 <= 15.6%` (95% paired CI must be `> 0`) or `180s+` `tp_content <= 2`.
   - **Closeout Option:** If no further `OmniPro` GPU spend is desired, **merge Draft PR #23 as final Stage 2 closeout documentation** and close the `OmniPro` workstream cleanly.
4. **Parked / Out-of-Scope Separation:** Compact edge/sim-to-real control notes (`INTACT-Zero`) and biology-JEPA transfer references remain **strictly parked outside** this `OmniPro` / Stage 2 workstream.

---

## 3. Verified Closeout Hygiene Receipt
- **Local Tests & Working Tree:** `20/20` local tests passing (`tests/test_omnipro_autopsy_local.py` + `research/platforms/gcp/test_workflow.py`); working tree clean.
- **Zero-Leak GCP Inventory:** `0` active GCE instances, `0` active persistent disks, `0` Batch jobs (`us-central1`), ONLY `psl-p1-iowa` (`us-central1`) in `psl-p1-vpc`.
- **Protected Retention Gates Untouched:** TaCo (**30 December 2026 11:51 UTC**), ContactWorld (**1 January 2027 06:00 UTC**), OmniPro AR images (**7 January 2027 00:00 UTC**), and sealed splits (`E01`, `P2-A`, `AnyGoal`).
