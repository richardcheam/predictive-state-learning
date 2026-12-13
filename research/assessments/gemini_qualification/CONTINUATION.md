# Gemini synthetic qualification continuation — pending owner approval

At reviewed commit `6a0cf07`, four text-only judgments were sealed and case 5 returned HTTP 429. The continuation starts at case 5 on the same EU endpoint and model. The first four responses were independently parsed and checked against the manifest, request/response hashes, answer keys, version and token metadata.

The recovery fixture now starts moving at zero-based frame 24. The short-motion fixture retains its single-frame jump at frame 10 and starts sustained movement at frame 16. Only media bodies for cases 19–22 changed. The original manifests, discrepancies, keys and acceptance criteria remain preserved. A local verifier decoded the PNG and MP4 media, recovered positions from image pixels, checked modality alignment and verified all 24 keys. The continuation manifest SHA-256 is `75bd7011e2e38e75d391ba403280f30a0396b1d25e3b379f6d5e08a27c7d2429`.

Mocked runs covered continuation through all 24 judgments after a confirmed 429, the three-retry per-case limit, the six-retry cumulative limit and immediate stop on ambiguous timeout. The runner permits retries only for HTTP 429 with `RESOURCE_EXHAUSTED` and no usage metadata, with 5, 10 and 20 second delays plus 0–3 seconds of jitter. Prior seals count toward the original 24 judgment target. The pre-submission reserve and cumulative checks retain the 120,000 input, 12,000 output and US$0.50 gross ceilings. Prior recorded usage is 808 input and 422 output including reasoning, with zero cache reads and computed gross cost US$0.00650 including the planning uplift.

After explicit owner approval, reproduce the frozen payloads and run from the repository root:

```sh
pilot=research/assessments/gemini_qualification/pilot.py
fixtures=/tmp/psl-hydrogen-eu-continuation
previous=research/assessments/gemini_qualification/attempt_02

# Generate the payloads only if this directory does not already exist.
python3 "$pilot" freeze "$fixtures"
python3 "$pilot" verify "$fixtures" "$previous"
python3 "$pilot" run "$fixtures" 75bd7011e2e38e75d391ba403280f30a0396b1d25e3b379f6d5e08a27c7d2429 "$previous"
```

If capacity remains unavailable or neither modality meets the frozen criteria, return for a research decision. Compare costs using measured prospective and adjudication token usage once available, and distinguish synthetic-fixture extrapolation from actual scientific-review cost. No new inference or scientific disclosure occurred during preparation.
