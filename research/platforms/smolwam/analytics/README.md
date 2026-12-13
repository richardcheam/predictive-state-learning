# Prepared BigQuery ingestion

The local batch uses recovered P1 artifacts. Run `python3 prepare.py ARCHIVE OUTPUT` to regenerate it. The LaCie batch contains one run and 12 episodes, 7,505 bytes of NDJSON total. A second generation produced identical bytes and hashes. The run uses the actual VM zone and terminal status. The original staging Git revision and the byte-verified execution Git revision are separate fields. The execution supervisor SHA-256 accompanies the latter. Billing pending remains null. Failed, interrupted and unattempted cases use recorded statuses and null metrics when unavailable.

After approval, use the existing project and Iowa location. Check API status and the operator's dataset permissions. Create the proposed `psl_research` dataset and two canonical tables, `runs` and `episodes`, from the explicit JSON schemas. Load the two local files into short-lived same-dataset staging tables with the same schemas. Local batch upload avoids a duplicate GCS staging copy. Use batch SHA-256-derived table names and deterministic load-job IDs, checking an existing job's outcome before reissuing. Set staging expiry to one day. Keep only the two canonical tables beyond that staging interval.

Verify local checksums before submission. Render `merge.sql` by replacing `BATCH` with the first 16 lowercase hex characters of the validated batch ID. Serialize dataset writers, dry-run statements where supported, set a 200 MiB maximum billed per query job, and submit the script. Existing keys with identical hashes remain unchanged and changed hashes stop ingestion. Run it twice and verify the batch still contributes exactly one run and twelve episodes. Preserve the batch manifest, job IDs and bytes billed together on LaCie. Example post-ingestion checks:

```sql
SELECT suite, COUNT(*) AS episodes, COUNTIF(success) AS successes,
       AVG(duration_s) AS mean_duration_s, AVG(mean_inference_ms) AS mean_episode_inference_ms
FROM `predictive-state-learning.psl_research.episodes`
WHERE run_id = 'psl-p1-smoke-20261213r4'
GROUP BY suite ORDER BY suite;
```

Shared-slot local batch load is free. Allow up to 600 MiB of billable query bytes across the merge, repeat and verification. At US$6.25/TiB that is about **US$0.0036**, plus negligible storage for this batch. Plan **under US$0.01** incremental gross for the first month and these queries, assuming zero promotional offset and excluding tax and currency conversion. The free tier could reduce the charge. See the execution record below for actual job results. [BigQuery pricing](https://cloud.google.com/bigquery/pricing) · [Batch load documentation](https://docs.cloud.google.com/bigquery/docs/batch-loading-data)


## Billing reconciliation

The original run row and its hash record `actual_billed_usd = NULL` at ingestion. Leave both immutable. Once the invoice or approved billing export is available, append a dated, hash-addressed reconciliation record on LaCie keyed by run ID and attempt ID, with source invoice or export reference, usage periods, currency, SKU/resource granularity, gross charges, credits and net charges. Keep shared or unattributable costs separate and preserve estimates. Corrections supersede earlier reconciliation entries by hash. A later authorised analysis can join the ledger to the two canonical tables. Billing updates never overwrite the experimental batch or reuse a row key with a different hash.

## Ingestion completed 2026-12-13

Dataset `predictive-state-learning.psl_research` is in `us-central1`. Iowa reservation searches returned no assignments and the two merge jobs reported no reservation or edition. Loads used the free `default-pipeline` pool. The default CLI dataset ACL was rejected by the organisation's sharing policy. Creation via the documented dataset API succeeded with explicit access limited to existing project owners. A separate verification SELECT was also rejected when BigQuery attempted to create its anonymous result dataset. Canonical table reads verified the records directly. No organisation policy or project IAM changes were made. [Dataset access configuration](https://docs.cloud.google.com/bigquery/docs/reference/rest/v2/datasets) · [On-demand assignment](https://docs.cloud.google.com/bigquery/docs/reservations-workload-management)

| Job ID | Result | Reported billed query bytes |
| --- | --- | ---: |
| `psl_load_runs_467216e682c9d6de` | 1 staged row | 0, shared-slot load |
| `psl_load_episodes_467216e682c9d6de` | 12 staged rows | 0, shared-slot load |
| `psl_merge_first_467216e682c9d6de` | Inserted 1 run and 12 episodes | 104,857,600 |
| `psl_verify_first_467216e682c9d6de` | Anonymous dataset policy rejection | No bytes reported |
| `psl_merge_replay_467216e682c9d6de` | Zero rows affected in both tables | 104,857,600 |

Canonical reads before and after the replay returned identical row hashes, exactly **1 run, 12 episodes, 12 distinct episode keys and 11 successes**. The parent script jobs report **209,715,200 billed bytes** in total. At US$6.25/TiB this estimates **US$0.00119 gross** for queries before free-tier offsets. Storage for the two small canonical tables and one-day staging is negligible. The expected incremental gross remains under US$0.01 before tax and currency conversion, within the authorised US$0.05. Actual invoice charges are pending. [BigQuery pricing](https://cloud.google.com/bigquery/pricing)

Batch ID `467216e682c9d6de78a4312fbe9c32611ddc4a3e57335bfb01f8e3c8416c6a74`. Source SHA-256 values are `5fbe7d351dc76f4eeb46b0701b53ee5749b9cc390b070faf25b0c20b07001eab` for `runs.jsonl` and `97518bfeed8485fc1cf1f6f869c3887109de315bcbddca212d1e325691d16152` for `episodes.jsonl`. API job records, before/after table reads and `ingestion-evidence.sha256` are on LaCie under `runs/psl-p1-smoke-20261213r4/analytics/`.
