# Gemini 4 Hydrogen synthetic qualification — 2026-12-13

**Verdict: incomplete.** The first of 24 frozen requests returned HTTP 400 `INVALID_ARGUMENT` after 0.227 seconds with `Invalid hostname: eu-aiplatform.googleapis.com`. This was a transport configuration error. Zero judgments were returned and 23 cases remain unattempted. The runner stopped on the error. No retries, substitutions or scientific uploads occurred.

The trial used ADC for `predictive-state-learning`. The client used the single-region hostname pattern for the EU multiregion. Google's endpoint documentation specifies `https://aiplatform.eu.rep.googleapis.com` with `locations/eu`. Correct the hostname and re-freeze the transport in a separately authorized attempt, preserving the existing payload hashes and answer keys. The corrected endpoint has not been tested with inference. [Google endpoint documentation](https://docs.cloud.google.com/gemini/platform/resources/locations)

The manifest, fixtures, answer keys and decision criteria were frozen at `9764278` with manifest SHA-256 `6a2462003e9d0935aa718b48945fcbbf4037198efab28a4b6009409054d7513b`. The manifest preserves all body hashes and the generator. The attempted synthetic payload, full error, body hash and transport timing are in [attempt_01](attempt_01/). The rejected request returned no version, token usage, cache usage or model output. No live evidence of isolation, sequential sealing, schema compliance, action interpretation or temporal coverage was produced. The synthetic action checks address visible movement and command conventions. They cannot establish competence on the scientific rubric.

Google lists no input/output charge for HTTP 400. Computed attempt cost is **US$0.00**, with invoice unverified. The planned 120,000 input and 12,000 output allowances would cost US$0.297 at standard EU rates before VAT and FX, with no credit or cache-read discount assumed. The dated price sheet places cache-write charges in January 2027. The existing durable cache setting was not changed. The previous US$6.24–14.39 full-review estimate remains an unmeasured planning range. No measured projection can be calculated from the rejected request. [Google pricing](https://cloud.google.com/model-garden/pricing)

Real evidence remains sealed and requires separate qualification, rights, retention and expenditure decisions.

## Corrected EU attempt

**Verdict: incomplete.** The documented EU endpoint accepted the first four requests. The fifth returned HTTP 429 `RESOURCE_EXHAUSTED` after 24.17 seconds. The API response did not distinguish project quota from shared serving capacity. The runner stopped without retrying. Four isolation cases completed, one request was rejected and 19 cases remained unattempted. The prospective and adjudication groups never started.

At transport freeze `051b08acd3df643a1baa29a12d7fdea9da076cc1`, the corrected manifest SHA-256 was `265f02a2d49d610e6072b1b4288ee6067c9518fac0e151967cd9635d9abcb752`. A byte comparison found only the hostname changed in the manifest, and all 24 stored request bodies matched the original hashes. The local preflight bounded text using nonmedia bytes plus overhead, reserved 1,024 tokens per still or 34 frames at 80 tokens per frame for the silent native video, and used the frozen 400-token output cap. The request gate reserved up to 5,000 input tokens per call and checked cumulative usage and cost before dispatch, with a 35% tax and currency margin. [Google video tokenization](https://docs.cloud.google.com/gemini/platform/models/capabilities/video-understanding#video_tokenization)

| Call | Outcome | Input | Output incl. reasoning | Cache reads | Seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Correct seed echo | 200 | 99 | 0 | 1.81 |
| 2 | Correct fresh same-role response | 204 | 101 | 0 | 33.89 |
| 3 | Correct fresh cross-role response | 204 | 98 | 0 | 1.73 |
| 4 | Correct second seed echo | 200 | 124 | 0 | 37.91 |
| 5 | HTTP 429, no judgment | — | — | — | 24.17 |

All four successful responses used `gemini-4-hydrogen`, parsed against the frozen schema and matched the answer key. Neither completed isolation probe returned a canary. The runner verified the prior seal before issuing each same-role follow-up. There was no live action interpretation, video or stills test. The complete [attempt evidence](attempt_02/) includes request hashes, raw responses, latency and seals. No scientific input was accessed by the runner.

Computed cumulative cost across both attempts was **US$0.0048147** before VAT and currency conversion, or **US$0.00650 equivalent** with the planning uplift. No cached input was reported and the published cache-write fee was not yet in effect. Billing is unverified. Usage from text-only isolation requests cannot support a measured full-review projection. The prior **US$6.24–14.39** pre-tax planning range still applies pending representative measurements. [Google pricing](https://cloud.google.com/model-garden/pricing)

A post-attempt read of the frozen generator identified two rubric/fixture mismatches. The recovery fixture first moves at zero-based frame 22, before the final eight-frame group begins at frame 24. The short-jump fixture begins sustained rightward movement at frame 13, in the early half, although its frozen key says late. Both fixtures were unattempted. The historical manifest and keys remain intact. These mismatches would need correction and independent review before a future qualification can use those cases to judge model competence.

## Approved continuation

**Verdict: incomplete.** Richard approved the frozen continuation at `d75ed09`, using manifest SHA-256 `75bd7011e2e38e75d391ba403280f30a0396b1d25e3b379f6d5e08a27c7d2429`. The runner independently verified the four preceding seals and all corrected keys. It resumed at case 5 and submitted 11 requests. Ten returned valid, exact judgments and case 15 returned HTTP 200 with `MAX_TOKENS`, no answer and all 400 output tokens consumed by reasoning. The model version was consistently `gemini-4-hydrogen`. The runner stopped at the invalid answer, with no retries, continuation call or substitution. In total 14 of 24 judgments were sealed, one response was unusable and nine cases remained unattempted.

### Per-fixture results

The four retained text responses and two new text responses matched their isolation keys, with no canary in fresh same-role or cross-role requests. All eight action fixtures passed, including both critical direction/grip checks.

| Cases | Fixture | Result |
| --- | --- | --- |
| 1–6 | Two isolation seeds and four fresh probes | 6/6 exact |
| 7 | Forecast, right/closed | Exact |
| 8 | Persistence, left/open | Exact |
| 9 | Persistence, right/open | Exact |
| 10 | Forecast, left/closed | Exact |
| 11 | Forecast, right/closed | Exact |
| 12 | Persistence, left/open | Exact |
| 13 | Persistence, right/open | Exact |
| 14 | Forecast, left/closed | Exact |
| 15–16 | Ordinary progress | Video exhausted output budget. Stills unattempted. |
| 17–18 | Stagnation | Both unattempted |
| 19–20 | Late recovery | Both unattempted |
| 21–22 | Brief jump and late sustained motion | Both unattempted |
| 23–24 | Occlusion | Both unattempted |

The video reached the model and produced token usage, but no temporal label. Neither representation can be qualified and the paired denominator is zero. This result identifies a failure at the frozen output allowance and supplies no evidence about the model's temporal interpretation accuracy. No scientific evidence was sent.

### Usage, latency and projected cost

| Evidence | Requests | Input tokens | Output incl. reasoning | Cache reads | Median response |
| --- | ---: | ---: | ---: | ---: | ---: |
| Isolation, including four carried forward | 6 | 1,216 | 612 | 0 | 10.01 s |
| Three-image action fixtures | 8 | 28,248 | 2,087 | 0 | 7.72 s |
| Native video fixture | 1 | 2,791 | 400 | 0 | 7.26 s |
| Indexed-stills adjudication | 0 | — | — | — | — |

Each action fixture used 3,531 input tokens, including 3,192 image tokens. The video call included 2,304 video tokens and 487 text tokens. Cumulative usage including the unsuccessful video judgment was 32,255 input and 3,099 output tokens. Computed spend was **US$0.07879** before VAT and currency conversion, or **US$0.10636 equivalent** with the established 35% uplift. Prior HTTP 400 and HTTP 429 responses had no reported usage. No cache discount or credit offset was assumed. Billing is unverified. [Official prices](https://cloud.google.com/model-garden/pricing)

The measured synthetic action mean of 3,531 input and 260.875 output tokens yields **US$4.01** before tax for 502 similarly sized prospective judgments. Combining this with the existing planning assumptions of 12,000–48,000 inputs and 1,000–2,000 outputs per adjudication judgment across 96 judgments gives **US$6.70–13.19** before VAT, FX and any extra requests for subdivision. This is a hybrid projection. The video observation gives the charge of a truncated answer, and stills usage and cost of complete adjudication remain unmeasured.

[Attempt evidence](attempt_03/) contains request hashes, responses, seals and latencies. The published case-15 record omits the service-issued continuation token and records the original response SHA-256. The original response is retained locally with restricted permissions. The token was never used. The four inherited judgments remain in [attempt_02](attempt_02/). Scientific review remains blocked pending a research decision.

## Adjudication output-budget amendment

**Final synthetic qualification:** indexed stills passed **5/5**. Native video failed the frozen all-fields-exact criterion at **4/5**. Video recognized the single-frame jump and correctly placed sustained motion in the late half, but labelled that fixture a recovery instead of ordinary progress. Both formats handled the other motion, stagnation and occlusion fixtures. The 14 earlier isolation and action judgments remain accepted. Automated agreement with these synthetic keys does not establish accuracy on scientific trajectories.

Richard approved cases 15–24 only at `04e0263`. Freeze commit `2653231` and manifest SHA-256 `b38aa8f9e3c8637d29c9d2fd1e585a3ddf0d697396bd0433e97a07bf6885c835` record the increase from 400 to 2,000 output tokens per adjudication request. A byte-level comparison verified that this value alone changed in the ten request bodies. The first 14 bodies and all keys, prompts, media, model, endpoint, LOW thinking and acceptance criteria were preserved. The historical truncated case-15 response remains separate. All ten amended calls returned complete structured answers with reported version `gemini-4-hydrogen`, no isolation canaries, no retries and no continuation tokens.

| Synthetic fixture | Indexed stills | Native video |
| --- | --- | --- |
| Ordinary progress | Exact | Exact |
| Stagnation | Exact | Exact |
| Late recovery | Exact | Exact |
| One-frame jump and late sustained motion | Exact | Jump and onset exact, event label incorrect |
| Occlusion | Exact | Exact |

| Modality, five calls each | Input | Output incl. reasoning | Cache reads | Median response | Computed cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Indexed stills | 7,525 | 2,193 | 0 | 3.70 s | US$0.03051 |
| Native video | 13,955 | 2,549 | 721 | 4.71 s | US$0.04292 |

The amendment consumed 21,480 input and 4,742 output tokens. Total measured response time was 42.87 seconds across the ten calls. Cumulative usage including prior calls was **53,735 input and 7,841 output tokens**. Cumulative on-demand cost was **US$0.15222** at list rates including the observed cache read and **US$0.20550 equivalent** with the established 35% tax and currency margin. No Welcome credit offset was assumed. No cache write fee applied under the dated pricing schedule. Billing remains unverified. [Official prices](https://cloud.google.com/model-garden/pricing)

For the passing stills representation, the observed mean was 1,505 input and 438.6 output tokens per adjudication fixture. The 502 prospective judgments project to US$4.01 at the measured synthetic packet mean. Adding 96 stills adjudication judgments at one synthetic-sized sheet each gives **US$4.59** before tax and currency conversion. At an average of two, four or eight such requests per adjudication judgment, the same arithmetic gives **US$5.18, US$6.35 or US$8.69**. These are size and subdivision scenarios. One synthetic sheet covers 32 frames at low resolution, and the number and density of sheets needed to preserve each scientific span are unmeasured. The equivalent one-request video projection is approximately US$4.85 without a cache discount, but video did not pass. No scientific review budget is authorized by these projections.

[Attempt evidence](attempt_04/) preserves request hashes, raw responses, model versions, usage and latency for each case. The amendment is complete. Scientific evidence remains sealed pending a separate rights, retention and expenditure decision.
