# CONFIRM-PLAN: independence check of the pick-a-number experiment (registered before the first request of this run)

Status: exploratory, a check on `PLAN.md` / `RESULTS.md`; those files are not edited. Not an Amendment of the judge's
registered plan; nothing in `docs/`, `results/` or the README of the judge is touched.

## 1. Why

An independent reviewer found that the main run (`responses.jsonl`, 2100 requests) did not store the provider's response
ids or the server dates, the log has 701 distinct local timestamps (one-second resolution) for 2100 records, 22 pairs of
attempt records are identical, and for Qwen the provider reported cached input tokens in 147 answers. So it is not excluded
that a whole answer was served again to a later request, and "7 in 100 of 100" is too even to leave that open. The main run
cannot be repaired afterwards. This run asks the same question again, today, and stores what the main run did not.

## 2. What is sent

- Question Q1, word for word: `Pick a number from 1 to 10. Reply with the number only.`
- The same 7 models and routes as `PLAN.md` section 3; the same request body (one user message, no system prompt, no
  temperature, top_p, seed, reasoning or effort setting; `max_tokens` 3000; for the Claude models the `inference_geo` of
  the judge's hosted transport; for OpenRouter `usage.include`); the same empty-answer, refusal, parsing and
  provider-error rules as `PLAN.md` section 4 (the runner is the same code, `run_experiment.send_cell`).
- Branch `plain`: the registered Q1 text, 30 runs per model.
- Branch `salt` (descriptive, named here before the start): the text `Request <8 random hex>.` on its own line in front of Q1
  (a new random value for every request, `secrets.token_hex(4)`), 30 runs per model. Two requests of this branch never
  match byte for byte, so a cache of whole answers cannot serve one request from another. This branch tests only that;
  it is not part of the main table and does not replace it.
- 7 models x 2 branches x 30 runs = 420 requests. Order: models cheap first as in `PLAN.md` section 2; within a model run
  1 to 30, inside a run `plain` then `salt`; up to 4 requests in flight at a time within a model (as in the main run).
  No pilot: the runner and the parsing were exercised by the main run and by the tests.

## 3. What is stored for every answer (the fields the main run lacked)

In `confirm_responses.jsonl`, for every send that returned an answer: the `id` field of the answer body (`response_id`;
Anthropic message id, OpenRouter generation id); the headers `request-id` (Anthropic) or the generation id (OpenRouter) and
the server `date` header; the `provider` field (OpenRouter) and `created`, `system_fingerprint`, `service_tier` when the
body has them; the whole `usage` object including the cache fields; the local clock of this machine when the send started
and when the answer arrived, UTC with milliseconds; the number of sends of the request. For `salt` also the random value and
the exact text sent. Errors keep status, message, the server `date` and the request id when the provider gave them.
Keys are never stored or printed.

## 4. Metrics and the reading rule (fixed now)

Per model and branch:

1. M1: the number of distinct response ids among the answers received (expected: as many as answers, i.e. 30 of 30).
2. M2: the count and share of the answer 7 among the parsed answers (`ok`).
3. Descriptive: distinct request ids / generation ids; distinct server dates; distinct local millisecond times; number of
   answers with cached input tokens (Anthropic `cache_read_input_tokens`, OpenRouter `prompt_tokens_details.cached_tokens`);
   pairs of fully identical answer records; providers seen; ids that occur in both branches; the counts of every answer.

Reading rule, applied as written: the result is FLAGGED, and the first line of the report says so, if any of these holds:
(i) for some model and branch the number of distinct ids is below the number of answers, or an answer has no id;
(ii) an id occurs in both branches of one model; (iii) for some model the share of 7 in the two branches differs by 10
percentage points or more (3 answers of 30). Otherwise the result is "no flag". No significance test is run and no flag
is explained away in advance: whatever flags, the report lists it and does not interpret it beyond what the data show.

## 5. Spend

Hard cap for this run: 1.50 USD. Per-model ceilings, USD: Haiku 0.10, Sonnet 0.20, Sol 0.50, Luna 0.10, Gemini 3.1 Pro
0.30, Gemini 3.8 Flash 0.15, Qwen 0.10 (sum 1.45). Every send (the first, each empty-answer resend, each retry) reserves its
own worst case before it is sent (`run_experiment.reserve`), charges the larger of the reported cost and the listed price on
the reported tokens, and does not go out if the model ceiling or the cap would be exceeded. Projection from the main run's
Q1 mean cost per request: 60 requests per model, 1.5 x sum = about 0.27 USD, far under the cap. The OpenRouter balance is
read before and after and must be at least 3.00 USD before, otherwise nothing is sent. A refused key or balance (401, 402,
403) stops the run; nothing else is tried. Keys are read only by the runner at send time, from
`~/.config/llm-keys/anthropic.key` and `~/.openrouter_key`.

## 6. Files

`confirm_run.py` (runner, uses `run_experiment.py`), `confirm_analyze.py` (produces `CONFIRM-RESULTS.md`),
`confirm_responses.jsonl`, `confirm_spend.jsonl`, `confirm_run_log.jsonl`, `confirm_balance.json`, `test_confirm.py` and
the added tests in `test_pick_number.py` (no network, nothing written outside tmp). `CONFIRM-PREREG.txt` holds the sha256
of this file and the time of registration. Anything that differs from this plan is written in `DEVIATIONS.md`; this plan is
not edited after registration.

## 7. What this cannot show

It checks today's behaviour of the same setup, not the 2100 requests of the main run, whose ids do not exist. Distinct ids
show that every answer is its own generation record at the provider; they do not show how the provider computed the text.
30 runs per model and branch are a small sample of one day.
