-- Replace BATCH with the validated lowercase batch ID prefix. Serialise writers.
ASSERT (SELECT COUNT(*) FROM `predictive-state-learning.psl_research.runs_stage_BATCH`) = 1 AS 'Unexpected batch size';
ASSERT NOT EXISTS (SELECT 1 FROM `predictive-state-learning.psl_research.runs_stage_BATCH` GROUP BY run_id HAVING COUNT(*) > 1) AS 'Duplicate staging key';
ASSERT NOT EXISTS (SELECT 1 FROM `predictive-state-learning.psl_research.runs` t JOIN `predictive-state-learning.psl_research.runs_stage_BATCH` s ON t.run_id = s.run_id WHERE t.row_sha256 != s.row_sha256) AS 'Existing key has different contents';
ASSERT (SELECT COUNT(*) FROM `predictive-state-learning.psl_research.episodes_stage_BATCH`) = 12 AS 'Unexpected batch size';
ASSERT NOT EXISTS (SELECT 1 FROM `predictive-state-learning.psl_research.episodes_stage_BATCH` GROUP BY run_id, episode_id HAVING COUNT(*) > 1) AS 'Duplicate staging key';
ASSERT NOT EXISTS (SELECT 1 FROM `predictive-state-learning.psl_research.episodes` t JOIN `predictive-state-learning.psl_research.episodes_stage_BATCH` s ON t.run_id = s.run_id AND t.episode_id = s.episode_id WHERE t.row_sha256 != s.row_sha256) AS 'Existing key has different contents';
BEGIN TRANSACTION;
MERGE `predictive-state-learning.psl_research.runs` t USING `predictive-state-learning.psl_research.runs_stage_BATCH` s ON t.run_id = s.run_id
WHEN NOT MATCHED THEN INSERT (run_id, attempt_id, protocol, model_revision, staging_git_commit, execution_git_commit, supervisor_sha256, container_digest, seed, provider, zone, start_time, end_time, status, estimated_vm_disk_usd, actual_billed_usd, row_sha256)
VALUES (s.run_id, s.attempt_id, s.protocol, s.model_revision, s.staging_git_commit, s.execution_git_commit, s.supervisor_sha256, s.container_digest, s.seed, s.provider, s.zone, s.start_time, s.end_time, s.status, s.estimated_vm_disk_usd, s.actual_billed_usd, s.row_sha256);
MERGE `predictive-state-learning.psl_research.episodes` t USING `predictive-state-learning.psl_research.episodes_stage_BATCH` s ON t.run_id = s.run_id AND t.episode_id = s.episode_id
WHEN NOT MATCHED THEN INSERT (run_id, attempt_id, episode_id, suite, task, trial, condition_id, split, status, success, termination, duration_s, executed_actions, model_calls, mean_inference_ms, row_sha256)
VALUES (s.run_id, s.attempt_id, s.episode_id, s.suite, s.task, s.trial, s.condition_id, s.split, s.status, s.success, s.termination, s.duration_s, s.executed_actions, s.model_calls, s.mean_inference_ms, s.row_sha256);
COMMIT TRANSACTION;
