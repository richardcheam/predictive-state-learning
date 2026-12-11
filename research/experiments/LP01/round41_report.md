# LP01 Round 41 — results of the locked comparison (exploratory; nothing tuned, no repair runs)

## Classification (locked rule, primary condition L1): **No meaningful compatibility improvement**

The latent loss made predicted latents look almost identical to encoded ones in every run, but it made them *functionally interchangeable* in only 2 of the 6 primary runs (task A, seeds 0 and 2). The locked rule requires every seed on both tasks, so the primary classification stands. I did not override it.

## What happened, in plain language

1. **Similarity is not interchangeability.** Predicted latents moved from norm ratio 4.1 to 4.8 and cosine 0.2 to 0.3 (pixel baseline) to norm ratio about 1.0 and cosine 0.93 to 1.0 in every L1, L10 and shuffled-control run. The shuffled-target control matches the similarity as well (cosine 0.95 to 0.99) while destroying prediction (horizon-3 error 1.6 to 3.1 times the baseline). Latent similarity alone says nothing about function, as the protocol warned.
2. **When it worked, it worked well.** Task A seeds 0 and 2 (L1): readouts trained on encoded latents transfer to predicted latents with index I = 0.90 and 0.89 (moment-matched pixel baseline: −0.65 and −0.72); encoded-to-encoded and predicted-to-predicted readout R² were at least as high as the baseline (target-average ratios 1.05 and 1.01, and 1.07 and 1.04); horizon-8 error fell by 30% and 38%; branch correlation rose from 0.69 to 0.77 and 0.63 to 0.81; a decoder fitted only on encoded latents decoded predicted latents with about 4 times lower error (0.0045 against 0.019 to 0.024).
3. **It did not work on A seed 1 or on any B seed.** I = −1.00 (clipped) in A seed 1, B seeds 0 and 1, and −0.19 in B seed 2. Horizon-3 error was worse by 37% (A seed 1), 107% (B seed 0) and 36% (B seed 1), which also fails the mandatory non-regression rule.
4. **A post-hoc pattern, not a tested cause.** The loss I pre-registered is relative to the uncentered target norm. In the failing runs the encoder's latents became dominated by a constant offset (encoder norm 10 to 83, variance only 0 to 10% of the squared norm; successful runs: norm 2.2 to 2.4, variance 70 to 80%). There the scale-free loss was small while the informative variation was not matched (error relative to the variance 0.56 to 204 against 0.15 to 0.17 in the successful runs). This is consistent with a loss-design weakness, but it is a correlation across 15 runs and not a tested explanation; fixing it would be a new protocol, not a repair of this one.
5. **Information was preserved everywhere (C2 passed in all 6 primary runs)**: target-averaged readout R² stayed at 0.96 to 1.07 of the baseline for both encoded-to-encoded and predicted-to-predicted in the L1 runs.

## Locked criteria, L1, per task (every seed required)

| Criterion | Task A | Task B |
|---|---|---|
| C1 interchangeability (I ≥ 0.7 and ≥ 0.3 above moment-matched baseline) | seeds 0 and 2 pass, seed 1 fails: **fail** | all three seeds fail: **fail** |
| C2 information preserved (≥ 90% of baseline, both readout kinds) | pass (3/3) | pass (3/3) |
| C3 functional benefit (D1 horizon-8 ≤ 0.95 and lower on ≥ 2 seeds, or D2) | D1 pass (ratios 0.70, 0.86, 0.62) | D1 fail (1.36, 0.94, 0.68; mean 1.00) |
| C4 non-regression (h3 ≤ 1.05, branch ≥ −0.05) | fail (seed 1: h3 1.37) | fail (seeds 0 and 1: h3 2.07, 1.36; branch seed 0: 0.63 against 0.73) |

**D2 (substitution) was unavailable on both tasks.** The baseline substitution penalty (error with a predicted newest context against the observed one) was identifiable only weakly: penalty 6.6%, 5.5%, 4.8% (A) and 5.5%, 6.8%, 4.6% (B); the identifiability rule needs at least 5% on every seed. Absolute errors are in `results/decision.json` (A seed 0: 0.00282 predicted-substitution against 0.00264 encoded; L1: 0.00297 and 0.00288, so the encoded reference also worsened, 1.09 times). Gap reductions of 37% (A) and 8% (B) are therefore reported but not credited, and in several runs they reflect a worse encoded reference.

## Per-seed values (L1 unless stated; full per-target and unclipped values in `results/decision.json`)

| Task, seed | I (L1) | I (moment-matched P) | EE ratio / PP ratio | h3 ratio | h8 ratio | branch L1 / P | encoder norm | variance fraction |
|---|---|---|---|---|---|---|---|---|
| A, 0 | 0.90 | −0.65 | 1.05 / 1.07 | 0.995 | 0.70 | 0.77 / 0.69 | 2.4 | 0.70 |
| A, 1 | −1.00 | −0.79 | 0.98 / 1.01 | 1.365 | 0.86 | 0.68 / 0.63 | 10.0 | 0.11 |
| A, 2 | 0.89 | −0.72 | 1.01 / 1.04 | 0.882 | 0.62 | 0.81 / 0.63 | 2.2 | 0.80 |
| B, 0 | −1.00 | −0.85 | 0.97 / 0.96 | 2.069 | 1.36 | 0.63 / 0.73 | 83.1 | 0.00 |
| B, 1 | −1.00 | −0.59 | 0.97 / 0.98 | 1.359 | 0.94 | 0.74 / 0.45 | 14.8 | 0.04 |
| B, 2 | −0.19 | −0.80 | 0.98 / 1.02 | 1.028 | 0.68 | 0.84 / 0.67 | 2.0 | 0.84 |

Absolute horizon-8 pixel MSE (P against L1): A 0.00604 / 0.00423, 0.00660 / 0.00566, 0.00708 / 0.00439; B 0.00471 / 0.00642, 0.00479 / 0.00451, 0.00486 / 0.00330. Re-anchoring (secondary): predicted error at t+5..t+8 falls to 0.77 to 0.92 of the open-loop error in P and 0.77 to 0.83 in L1, so injecting an observed latent helps both and does not separate them.

## Sensitivity and control

- **L10 (sensitivity only, cannot replace the primary result):** also fails C1 on both tasks (I −1.00, −1.00, 0.58 in A; −1.00, −1.00, 0.63 in B); the encoder norm inflated to 108 and 145 in two A runs; horizon-8 error is lower than the baseline in 4 of 6 runs, but horizon-3 error is higher in all 6 (by 1% to 95%).
- **Shuffled targets (M, task A):** I −1.00 on all seeds, horizon-3 error 1.6 to 3.1 times the baseline, horizon-8 1.15 to 1.92 times. It does not reproduce the benefits seen in A seeds 0 and 2, so those benefits are not attributable to generic regularisation by an added latent term. It does not reproduce a "comparable benefit" (the comparability rule is not triggered). Because M is so destructive it is a weak control for subtler effects.

## Secondary measurements (not decision criteria)

- Post-hoc decoder interface (decoder fitted only on encoded latents; 18 decoders, 36,000 steps): predicted latents at horizon 3 decode with mean error 0.019 to 0.024 (A) and 0.017 to 0.022 (B) for P, against 0.0045 to 0.0099 (A) and 0.0050 to 0.011 (B) for L1, and 0.0046 to 0.010 (A), 0.0036 to 0.0074 (B) for L10. The decoded error of the **encoded** latents (the reference) was 0.0015 to 0.0020 for P, 0.0017 to 0.0042 for L1 and 0.0019 to 0.0061 for L10, so the L models' advantage on predicted latents comes from predicted and encoded latents coinciding, while the encoded reference itself got worse in several runs.
- Privileged probes (hand position, drawer y in A), read-only: the baseline shows the same transfer failure and the P→P control near the ceiling; L1 improves transfer in A on average (for example drawer y R² −177 to −3) but remains far from interchangeable on these means, and in B the transfer is far worse than in the baseline on average (hand x −8,560), driven by the offset-dominated runs. Block position excluded (not measurable at 64 px). No object-level claim.

## What this implies about predictive latent consistency

An added latent consistency loss with a stop-gradient target is a strong lever on latent geometry: it eliminates the 4 to 8-fold norm and direction mismatch in every run. Whether that yields functionally interchangeable latents depends on the encoder's solution: in the 2 runs where the encoder kept its normal scale and informative variance the result was a clear functional benefit (readout transfer, horizon-8 error, action-conditioned branch correlation, decoder transfer) with information preserved; in the others the uncentered scale-free loss was satisfied by offset-dominated latents and nothing functional followed, sometimes with worse short-horizon prediction. So in this formulation it is **not a reliable fix**, and similarity metrics would have misled (they were nearly perfect in all runs, including the control). A design that fixes the latent scale or centres or standardises the target would be the natural next question, but it is a different protocol, I did not run it, and it needs a new amendment and approval. I claim no novel method and no physical understanding or composition.

## Limits

Exploratory: validation data informed the protocol; three seeds; two tasks; one architecture and weight; image-derived features at 64 px (the block and drawer motion are not measurable); fit and scoring episodes disjoint, but the models were trained on the fit episodes; the offset explanation is post hoc and correlational; B's green features excluded; the P checkpoints were trained earlier (Round 36) with the same code and data order, GPU nondeterminism not controlled.

## Execution record

Locked at commit `6d4935b` (owner approved up to $0.75). One supervised A6000 (6 vCPUs, prototyping mode, instance id 0) created 15:14:32 CET, three parallel per-seed runners (about 19.7 steps/s per process, the latent loss did not slow training; the shuffled control ran at about 15 steps/s), instance deleted 15:52:31 CET after downloading all outputs; four `tnr status` calls then returned an empty list. **Billable time 37 min 59 s, about $0.22 (computed, not read from billing), against the $0.75 cap.** Cumulative OC01 and LP01 cloud cost about $0.75 (about $0.53 + $0.22). Training: 90,000 steps (L1 A and B, L10 A and B, M A; three seeds, 6,000 steps each); post-hoc decoders: 36,000 steps; 21 evaluations. No tuning, repair runs, latent-only training, credit purchase or automatic payment. Preserved: 15 new checkpoints (plus the 6 baseline copies; hashes in `results/checkpoint_sha256.txt`, files in `~/oc01_stage1_artifacts/lp01/`), logs, training curves (`results/*.train.json`, `learning_curves.png`), per-seed metrics, qualitative examples (`examples_*.png`, all 15 `.npz` outside the repository). Please read your credit balance; you reported between $1 and $5.8 before the run.
