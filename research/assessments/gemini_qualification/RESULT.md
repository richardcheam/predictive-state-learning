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
