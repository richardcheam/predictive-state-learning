# Prepared BigQuery ingestion

The local batch uses recovered P1 artifacts. Run `python3 prepare.py ARCHIVE OUTPUT` to regenerate it. The LaCie batch contains one run and 12 episodes, 7,352 bytes of NDJSON total. A second generation produced identical bytes and hashes. The run uses the actual VM zone and terminal status. The original staging Git revision remains separately labeled. Billing pending remains null. Failed, interrupted and unattempted cases use recorded statuses and null metrics when unavailable.

After approval, use the existing project and Iowa location. Check API status and the operator's dataset permissions. Create the proposed `psl_research` dataset and two canonical tables, `runs` and `episodes`, from the explicit JSON schemas. Load the two local files into short-lived same-dataset staging tables with the same schemas. Local batch upload avoids a duplicate GCS staging copy. Use batch SHA-256-derived table names and deterministic load-job IDs, checking an existing job's outcome before reissuing. Set staging expiry to one day. Keep only the two canonical tables beyond that staging interval.

Verify local checksums before submission. Render `merge.sql` by replacing `BATCH` with the first 16 lowercase hex characters of the validated batch ID. Serialize dataset writers, dry-run statements where supported, set a 200 MiB maximum billed per query job, and submit the script. Existing keys with identical hashes remain unchanged and changed hashes stop ingestion. Run it twice and verify the batch still contributes exactly one run and twelve episodes. Preserve the batch manifest, job IDs and bytes billed together on LaCie. Example post-ingestion checks:

```sql
SELECT suite, COUNT(*) AS episodes, COUNTIF(success) AS successes,
       AVG(duration_s) AS mean_duration_s, AVG(mean_inference_ms) AS mean_episode_inference_ms
FROM `predictive-state-learning.psl_research.episodes`
WHERE run_id = 'psl-p1-smoke-20261213r4'
GROUP BY suite ORDER BY suite;
```

Shared-slot local batch load is free. Allow up to 600 MiB of billable query bytes across the merge, repeat and verification. At US$6.25/TiB that is about **US$0.0036**, plus negligible storage for this batch. Plan **under US$0.01** incremental gross for the first month and these queries, assuming zero promotional offset and excluding tax and currency conversion. The free tier could reduce the charge. Dataset creation, API enablement and jobs are pending owner approval. Cloud syntax and billed bytes remain unverified. [BigQuery pricing](https://cloud.google.com/bigquery/pricing) · [Batch load documentation](https://docs.cloud.google.com/bigquery/docs/batch-loading-data)
