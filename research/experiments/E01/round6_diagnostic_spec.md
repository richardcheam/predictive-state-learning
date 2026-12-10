# Round 6 finite-state diagnostic — reconstruction specification

Status: specification for M1 implementation and regression tests. Added 2026-12-09 (protocol v0.2.1).

**Provenance.** This is a reconstruction, not recovered original source code. The original Round 6 code and results were not recovered. The owner's second reviewer (ChatGPT) reconstructed and executed the diagnostic and reported that it reproduced the previously reported results exactly. During this amendment the expected values below were independently recomputed with exact rational arithmetic in a throwaway script; that script is not part of the repository. The M1 implementation is the first version under version control.

**Scope of the finding.** The result concerns only this constructed finite-state problem: with a small fixed code budget, weighting queries by training frequency can spend the budget on a nuisance variable, and uniform weighting recovers most of the downstream value. It does not show that the same happens in learned neural representations. Uniform weighting is therefore a mandatory simple baseline (protocol H3(b), B4), not an original contribution.

## Problem

- **Inputs:** three independent, uniformly distributed binary variables x, y, n, giving 8 equally likely input states.
- **Queries, in order:** q₁ = n, q₂ = x, q₃ = y, q₄ = x XOR y.
- **Encoders:** every deterministic function e from the 8 input states to 2^B latent codes, for B = 1 (256 encoders) and B = 2 (65,536 encoders).
- **Decoders:** for each encoder and each query separately, the optimal decoder predicts the majority target value within each latent-code group. The decoder's choice in a tied group does not change accuracy.
- **Query accuracy:** acc_j(e) = (1/8) Σ over codes of the majority count of q_j within that code's group (empty groups contribute 0). This is the exact expected accuracy under uniformly distributed inputs.
- **Optimisation objectives:** J_w(e) = Σ_j w_j · acc_j(e), maximised over all encoders separately for each weight vector:
  1. Training-frequency weights w = (0.70, 0.25, 0.04, 0.01).
  2. Uniform weights w = (1/4, 1/4, 1/4, 1/4).
  3. Task-aware oracle weights w = (0, 1/3, 1/3, 1/3).
- **Downstream evaluation:** D(e) = (acc₂ + acc₃ + acc₄) / 3. It excludes the nuisance query n and weights x, y and x XOR y equally.
- **Report:** for each objective and B, the minimum and maximum of D(e) over **all** encoders that attain the maximum of J_w.

**Arithmetic.** Use integer or rational arithmetic (e.g. Python `fractions.Fraction`, with the weights as exact fractions such as 70/100) for computing and comparing objectives. Floating-point comparisons can split or merge tied optima.

## Expected exact results (regression values)

Downstream accuracy D over the set of optimal encoders:

| Objective | B = 1 | B = 2 |
|---|---:|---:|
| Training-frequency weighting | 1/2 | 2/3 |
| Uniform weighting | 5/8 to 3/4 | 1 |
| Task-aware oracle | 3/4 | 1 |

Additional regression values from the independent recomputation (maximum objective value / number of optimal encoders):

| Objective | B = 1 | B = 2 |
|---|---:|---:|
| Training-frequency weighting | 17/20 / 2 | 39/40 / 24 |
| Uniform weighting | 11/16 / 96 | 7/8 / 24 |
| Task-aware oracle | 3/4 / 8 | 1 / 24 |

Encoder counts: 256 (B = 1) and 65,536 (B = 2).

## M1 tests

- Enumeration produces exactly 256 and 65,536 encoders.
- Every value in both tables above is reproduced exactly.
- A floating-point implementation, if one is kept, agrees with the rational one on the sets of optimal encoders.
