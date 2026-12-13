# P2-A execution and artifact review

**Archived execution handoff.** P2-A is closed and no further execution is authorized. See the [final close-out](../../assessments/smolwam_p2a_closeout_recommendation.md) for the approved disposition.

Local implementation passed review. The [first approved allocation request](p2_attempt_2026-12-13.md) ended at a capacity stockout; no scientific cases were released. The approved protocol is [P2-A](../../assessments/smolwam_p2a_protocol_proposal.md). The [approved recovery run](p2_execution_result_2026-12-13.md) completed the baseline and verified cleanup. Further GPU execution and budget require separate approval. Reuse the P1 COS host, private subnet, existing identities, artifact bucket, staged input generation and frozen research image. No image build is needed. The supervisor mounts the reviewed Python code read-only and runs the unchanged upstream control loop. The approved 24 cases are serial and the task-3/index-0 pair is an engineering gate.

## Stage and launch after approval

From repository root, with a unique `RUN=psl-p2a-...` and a private archive at `ARCHIVE`, archive the exact reviewed sources at the archive root. Preserve the local archive, Git revision, source hashes and launch metadata. Use existing P1 input archive generation `1797123924460082`, SHA-256 `7e5c2ef26e54579d166d6779db7c15996c3b7b89c47d20670de626e8088740f1`. Recheck size/hash provenance, project quota, regional type, tariffs and cost before attempting creation.

```bash
set -euo pipefail
export LC_ALL=C COPYFILE_DISABLE=1
: "${RUN:?}" "${ARCHIVE:?}" "${ZONE:?}"
platform=research/platforms/smolwam
bucket=gs://predictive-state-learning-p1-artifacts
input="$bucket/inputs/psl-p1-smoke-20261213/inputs.tar.gz#1797123924460082"
input_sha=7e5c2ef26e54579d166d6779db7c15996c3b7b89c47d20670de626e8088740f1
tar -czf "$ARCHIVE/supervisor.tar.gz" -C "$platform" \
  driver.py session.py object_storage.py recovery_gate.py graphics.py egl_probe.py \
  p2_capture.py p2_preflight.py
sha=$(shasum -a 256 "$ARCHIVE/supervisor.tar.gz" | cut -d ' ' -f1)
uri="$bucket/inputs/$RUN/supervisor.tar.gz"
gcloud storage cp --if-generation-match=0 "$ARCHIVE/supervisor.tar.gz" "$uri"
generation=$(gcloud storage objects describe "$uri" --format='value(generation)')
bundle="$uri#$generation"
gcloud storage cp "$bundle" "$ARCHIVE/supervisor-restored.tar.gz"
cmp "$ARCHIVE/supervisor.tar.gz" "$ARCHIVE/supervisor-restored.tar.gz"
gcloud compute machine-types describe g2-standard-4 --zone="$ZONE" --project=predictive-state-learning
epoch=$(( $(date +%s) + 3540 ))
deadline=$(python3 -c 'from datetime import datetime,timezone; import sys; print(datetime.fromtimestamp(int(sys.argv[1]),timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))' "$epoch")
bash "$platform/cos_startup.sh" --validate-launch "$RUN" "$epoch" "$bundle" "$sha" "$input" "$input_sha" p2
gcloud compute instances create "$RUN" --project=predictive-state-learning --zone="$ZONE" \
  --machine-type=g2-standard-4 --provisioning-model=STANDARD \
  --image=cos-125-19216-903-17 --image-project=cos-cloud \
  --subnet=psl-p1-iowa --no-address --boot-disk-size=100GB --boot-disk-type=pd-balanced \
  --service-account=psl-worker@predictive-state-learning.iam.gserviceaccount.com --scopes=cloud-platform \
  --maintenance-policy=TERMINATE --no-restart-on-failure --termination-time="$deadline" \
  --instance-termination-action=DELETE --labels="psl-run=$RUN" \
  --metadata="enable-oslogin=TRUE,block-project-ssh-keys=TRUE,serial-port-enable=FALSE,psl-mode=p2,psl-run=$RUN,psl-deadline=$epoch,psl-bundle=$bundle,psl-bundle-sha256=$sha,psl-inputs=$input,psl-inputs-sha256=$input_sha" \
  --metadata-from-file="startup-script=$platform/cos_startup.sh,psl-storage-client=$platform/object_storage.py"
```

The 59-minute provider DELETE timestamp leaves one minute within the 60-minute scenario for termination latency. No automatic capacity or runtime retry. Approximate maximum VM plus disk is US$0.72. Reserve US$0.53 for authorised transfers, storage, operations, logs and contingency within US$1.25 before tax/currency conversion at zero credit offset. Confirm that currency conversion, taxes and retained resources fit the approved ceiling before launch.

Inspect live provider metadata, private network, image revision, worker and delete controls and verify Cloud Logging as in P1. Before release, require L4 EGL, CUDA/bf16, model loading and sample forecast. Check `p2-preflight.json` for parity and remaining-time projection, `p2-manifest.json` for 24 verified rows, and restore the exact anchor and preflight generations. Confirm the preflight deadline equals provider metadata. Then run the existing release command with `--target "$bucket/runs/$RUN" --run-id "$RUN" --verified-vm-and-logging`. The operator script independently verifies the anchor and preflight hashes and refuses an expired or too-late release. Projection uses anchor seconds and bytes extrapolated to 520 actions with publication reserve. The anchor is charged to the same 1 GiB portable bundle envelope as the evaluation. The ordinary bundle pool is 1 GiB minus 32 MiB. The reserved space covers compact diagnostics (up to 8 MiB), final disposition (up to 1 MiB) and ancillary graphics/bootstrap evidence. Any individual bundle exceeding the remaining pool stops evaluation before uploading that bundle. The worker attempts a create-only essential bundle containing the available trace, query metadata, episode or preflight records and logs, without the large arrays or media. It also preserves final case dispositions. A compact bundle is partial evidence and never substitutes for the full anchor in the release gate. The worst-case latent arrays occupy 79,478,784 FP32 bytes before container/array overhead or compression. Preserve all receipts and logs, delete after verified recovery, and verify no compute residue. The prepared command, gate logic and local fixtures are verified without a live launch; throughput, graphics and paired parity are live acceptance checks.

## Blinded local review

Raw episode archives, contact sheets, diagnostics, eligibility labels and private arm ledgers are operator-only. Assign two independent prospective reviewers A and B before seeing any artifacts. Number tasks 3, 4 and 8 with ranks 0, 1 and 2. When initial-state index plus task rank is even, A receives the forecast and B receives persistence. Reverse the assignment on odd cases. Each reviewer sees one arm per episode, four episodes per arm within each task. Keep the assignment ledger private and freeze it before export. If an assigned reviewer has seen raw evidence, use an eligible replacement for that queue before scoring or mark it missing. A reviewer never receives an episode's other arm, its scores or the adjudication record. A reviewer who has seen an episode's outcomes, actual endpoint or label evidence is ineligible for its prospective comparison. Use separate blinded adjudicators for stagnation, renewed progress and visibility. Predicate loss and candidate stagnation window helpers use the saved trace. Adjudicators supply confirmed stagnation times/recoveries with the locked rubric. Conduct the scored review before revealing any event labels. No shared raw-data permissions or reviewer access to the operator filesystem.

For each episode/arm reviewer queue use `python p2_review.py RAW_EPISODE PRIVATE_CUSTODY NEW_DELIVERY --arm forecast` (or `persistence`). Send only the contents of the new delivery directory. The reviewer returns `{"id":"…","predicate_loss":0,"stagnation":1}` with integer scores 0–2. The operator adds `--score SCORE_JSON` to acknowledge it before exporting the next packet to a fresh directory. Do not send an episode index, sequence length or any filenames outside the packet. Both arms include censored odd queries to avoid selection leakage. The helper strips outcomes, arm metadata, timestamps, state hashes and privileged simulator traces; only the instruction, current/history views and proprioception, recent actions and proposed chunk, and assigned comparison slot leave custody. Persistence uses the same slot shape as the decoded forecast. Visual blinding to arm may be imperfect because the decoded frame looks different.

The reviewer-access guarantee relies on the operator's separate permissions and sequential delivery. Run only one operator process per custody queue. Preserve ledgers after each sealed score. Apply `score_matched` offline to both ledgers for each episode and event family. The shared eligibility mask is applied to both, and only the intersection of valid scored query IDs contributes to either denominator. Retain the unmatched list and distinguish unsampled events (no eligible query), unscored events (incomplete paired scores), and missed warnings. For task 8 use separate instruction and stove scopes. Tag predicate loss by goal-term index and have the independent adjudicators label stagnation as instruction, stove or indeterminate. A stove-only event is never an instructed-placement event. Report the two scopes, official and instructed terminal outcomes, and indeterminate cases separately. The experiment assesses decoded predictive information accessible to that review process. It leaves full latent information and recovery efficacy open.
