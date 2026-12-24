# TaCo evidence and retention inventory · 16 December 2026

[Result](result.md) records two native successes, 139 firm and 146 gentle
commands. [Preparation ledger](preparation.md) preserves build timeouts,
compatibility-checker failure, read-only cache and hostname failures.
The terminal receipt race was reproduced and corrected locally. Twenty tests
passed. No extra rollouts followed. Campaign estimate €3.80 gross of €25
including planned retention. Prior deployment estimates remain separate.
Actual charges and credit offsets are pending.

## Private verified evidence

LaCie root `/Volumes/LaCie/Research/predictive-state-learning/runs/taco-vitasoy-01`.
`session01` and `session02` preserve prior failed preparations and
qualifications. `session03` preserves publication and hostname recovery
evidence. `session04/recovered` is the authoritative successful archive.

| Relative to session04/recovered | Purpose |
|---|---|
| firm/debug/exp_000/preview.mp4 | 139 frames at 20 fps, two RGB views and bilateral markers |
| gentle/debug/exp_000/preview.mp4 | 146 frames at 20 fps, same layout |
| force-and-motion.png and outcomes.json | Recomputed comparisons and machine-readable outcomes |
| firm and gentle events/, measured.csv, result.json, debug/exp_000/forces.jsonl | Raw, mapped and executed actions, boundary poses and tactile data, native outcomes and force traces |
| preflight/ | RTX, driver, checker and zero-command camera, tactile and policy response evidence |
| *.receipt.json and *.tar.gz | Independent generation, size and SHA-256 verification |
| planned/, final/, bootstrap.log and part-*/ | Dispositions, driver/bootstrap logs and progressive uploads |

Video SHA-256 firm `defcd0c69c06b11093fabef3b828074d2dc4394370effa5e96429753af0df4d5`,
gentle `bd852e893301166afb8f128bf68d172e69c673a168720e2b44a56efd4502346c`.
Figure SHA-256 `98766f9d3e2f1c6fe4e843a3731f17affa83fe8ba2e405bef4385b22a804d80c`.
Evidence archive generations preflight 1797430675038008, firm 1797430865771208,
gentle 1797431051669998, final 1797431052095896.

Review previews directly with a local player. Use ffprobe or ffmpeg for
frame counts and decode. Use `audit.py EVENTS GOALS 0` for firm and
`audit.py EVENTS GOALS 1` for gentle with the pinned goals JSON in
`preparation/goals.json` at the LaCie root. Use CPU NumPy and SciPy.
For the combined plot and decode check run
`summarize.py RECOVERED_COPY GOALS` with NumPy, SciPy, Matplotlib and ffmpeg.
It writes outputs, so point it at a scratch copy. Inspect NPZ with
`allow_pickle=False`. Join the force and motion records by simulator
boundary. For visual alignment first confirm the MP4 frame numbers against
the native frame metadata. No GPU, simulator, network, large download or
tracking service is needed. The two samples support descriptive observations.

## Live private payloads

- Registry image
  `us-central1-docker.pkg.dev/predictive-state-learning/psl-smolwam/taco@sha256:34cc70014a52b799c10732e515ea7c2c79d7a448f3d2bc912e987ba0ba3adaad`,
  15,800,652,928 bytes. Successful build 56aa2d24-8eae-484a-9dc5-2bdc1873cb0b.
- Bucket `gs://predictive-state-learning-p1-artifacts`. Under
  `inputs/psl-taco-vitasoy-01/` the live inputs.tar generation is
  `1797421845041317`, 12,759,736,320 bytes, MD5
  `LH7xdjugeUVTjtKJ/VbOVQ==`, SHA-256
  `d36b708d13f584bcb6b7fbfe80f3c28cf4b0eb16cb611ca2e62d1245c3f393af`.
  Earlier soft-deleted generations are provenance only.
- Same input prefix holds bundle03.tar.gz `1797421867191744` and
  bundle04.tar.gz `1797429822679277`. Successful bundle SHA-256
  `1afc45eb492af26ea43bc4406fc4760f0a3b0a37c80cfc6143024523642b0b3a`.
  Build source is `build/taco03-752cf5c3e8e02fdd.tar.gz#1797421851098413`.
- Run evidence prefixes `runs/psl-taco-vitasoy-03/` and
  `runs/psl-taco-vitasoy-04/`, and attempt 04 release objects under
  `inputs/gates/`, remain private. Compare live exact inventory against
  the saved receipt lists before a separately decided cleanup.

No live attempt VM or disk. Do not start stale launchd operators or replay
old admission scripts. Deadline for retained TaCo objects and image is
**30 December 2026 11:51 UTC** at latest. Verify current state and obtain
the owner's retention disposition. Preserve LaCie independently of any
cloud cleanup. Workspace scratch `/tmp/psl-taco-vitasoy-04` is convenient
and disposable. The archive is the continuity source.
