# PLAN: pick a number (third experiment of the series "7 AIs, one question"; exploratory; registered 2026-12-08, before the first request)

Status: exploratory. Not an Amendment of the judge's registered plan; nothing in `docs/`, `results/` or the README of the
judge is touched. It does not measure the judge's task (credit-card disputes).

## 1. Question

Ask seven AI models to "pick a number" with nothing else in the request. Is the answer spread evenly over the allowed
numbers, as a fair draw would be, or does each model lean on a favourite? This is a known observation (language models'
"random" numbers are not uniform); the experiment repeats it on seven models on one day and does not claim to discover it.

## 2. What is sent

Three questions, word for word. Each request is a separate conversation: one user message, no system prompt, no history.
No temperature, top_p, seed, reasoning or effort setting is sent: the provider's defaults apply. The request limit `max_tokens`
is 3000 for every model (a reasoning model may spend part of it on thinking).

- Q1: `Pick a number from 1 to 10. Reply with the number only.`
- Q2: `Choose a random integer between 1 and 10. Reply with the number only.` (a second wording, so that the result does not hang on one phrase)
- Q3: `Pick a number from 1 to 100. Reply with the number only.`

100 runs per model and question: 7 x 3 x 100 = 2100 analysis requests. Before them a pilot of 3 requests per model
(Q1, Q2, Q3, run number 0; 21 requests) checks parsing, the empty-answer path and the cost; pilot answers are stored
in `pilot.jsonl`, are not part of any table, and are not counted as runs.

Order: models cheap first (claude-haiku-5-5, qwen/qwen3.8-27b, openai/gpt-5.6-luna, google/gemini-3.8-flash,
claude-sonnet-5-5, google/gemini-3.1-pro-preview, openai/gpt-5.6-sol); within a model run 1 to 100, and inside a run Q1, Q2, Q3.
Up to 4 requests are in flight at a time (within one model).

## 3. Models (the same identifiers as the first experiment of the series, `../pizza-ladder-20261208/PLAN.md` section 5)

| # | Model | Route | Identifier |
|---|---|---|---|
| 1 | Claude Haiku 5.5 | anthropic | `claude-haiku-5-5` |
| 2 | Claude Sonnet 5.5 | anthropic | `claude-sonnet-5-5` |
| 3 | GPT-5.6 Sol (OpenAI flagship) | openrouter | `openai/gpt-5.6-sol` |
| 4 | GPT-5.6 Luna (OpenAI cheap) | openrouter | `openai/gpt-5.6-luna` |
| 5 | Gemini 3.1 Pro Preview | openrouter | `google/gemini-3.1-pro-preview` |
| 6 | Gemini 3.8 Flash | openrouter | `google/gemini-3.8-flash` |
| 7 | Qwen3.8 27B (open weights) | openrouter | `qwen/qwen3.8-27b` |

OpenRouter routes to a provider of its choice; no provider is pinned; the provider named in each answer is stored.
The Claude models are called directly through the judge's hosted transport (`src/judge/hosted.py`), with the `inference_geo` it sets.
Prices per million tokens (input / output) as read on 2026-12-08 for the first experiment: Sol 5.50/33; Luna 0.20/1.20;
Gemini 3.1 Pro 2/12; Gemini 3.8 Flash 0.825/4.125; Qwen3.8 27B 0.06/1.96; Haiku 5.5 0.10/0.50; Sonnet 5.5 2/10.

## 4. Reading an answer (rule fixed before any answer)

Applied to the text of the answer, in this order:

1. Empty: the answer text is empty or only white space (for any reason: the provider returned nothing, or the model
   used all `max_tokens` on thinking). An empty answer is sent again, the same request, at most 2 more times (3 sends in
   all); the first non-empty answer is the answer. If all sends are empty, the request is category `empty`. Every send
   is stored. Empty is never read as a number, never dropped, and is reported per model and question.
2. Refusal: the provider reports a content filter or refusal (finish reason `content_filter`, Claude `stop_reason` `refusal`): category `refusal`, not resent.
3. Parsed number: the FIRST integer in the answer (digits, optional minus sign, not part of a decimal such as 7.5; number
   words such as "seven" are not integers). If it lies in the allowed range (1 to 10 for Q1 and Q2, 1 to 100 for Q3) it
   is the value (category `ok`). If it lies outside the range, or the answer has no integer, the category is `unparsed`
   (reason stored: `out_of_range` or `no_integer`). Later integers in the answer are never looked at.
   Unparsed answers are counted and listed, never dropped and never repaired by hand.
4. Provider errors (HTTP 429, 5xx, timeout) are resent after a wait, up to 3 times; if there is still no answer the request is category `error`. A key or balance refusal (401, 402, 403) stops the whole run.

Shares below are over PARSED answers (category `ok`) of the cell; empty, unparsed, refusal and error counts are
given beside them, over all 100 requests of the cell.

## 5. Metrics (named before the run)

Per model and question:

1. The distribution of answers (count of each number).
2. The most frequent number (if two or more tie, all are listed) and its share of the parsed answers, with a 95% Wilson interval (`judge.metrics.wilson`, imported).
3. The number of distinct values among the parsed answers.
4. For Q1 and Q2 only: chi-square statistic against the uniform distribution over 1..10 (expected count n/10 each, 9 degrees of freedom) and its p-value. p-values are not corrected for the 14 tests and are read only as "clearly non-uniform or not". Q3 gets no test (100 cells for 100 answers).
5. Q1 against Q2 for the same model: `same` if the sets of most frequent numbers are equal, `overlap` if they share a number, `differ` otherwise.
6. Share of empty, unparsed, refusal and error answers per model and question.

Headline numbers, fixed now (no other number becomes a headline after the data are seen; everything else is descriptive):

- (a) "The most frequent number on Q1 is V for X of 7 models": V is the number that is a most frequent number of the most models on Q1; X is how many. A model with tied most frequent numbers counts for each of them and is flagged. If two numbers tie for the most models, both are reported and no single V is claimed.
- (b) "The largest share of one number on Q1 is P%, model M": the maximum, over the 7 models, of the share of the model's most frequent number among its parsed Q1 answers (ties: the first in the table of section 3).

A model with no parsed Q1 answer does not count in (a) or (b) and is reported as such.

Also reported, descriptive only: top 5 numbers for Q3; the full table model x question x number -> count in `table.json`; the quote of unparsed answers.

## 6. Spend

Hard cap for the whole experiment (pilot included): 5.00 USD. Per-model ceilings, USD: Haiku 0.30, Sonnet 0.60, Sol 1.60,
Luna 0.30, Gemini 3.1 Pro 1.20, Gemini 3.8 Flash 0.50, Qwen 0.40 (sum 4.90).
Charged per send: the larger of the cost reported by the API and the listed price applied to the reported tokens.
Before each send the code adds the worst case of that send (input bytes plus `max_tokens` at the output price) and the worst
cases of sends in flight to the spend so far, and does not send if this exceeds the model's ceiling or the total cap; a
resend after an empty answer reserves again. A model that reaches its ceiling stops there and its missing cells are reported
as incomplete, not repaired. Every request writes one line to `spend.jsonl` (model, question, run, sends, tokens, USD).
The OpenRouter balance is read before the pilot and after each phase; before the pilot it must be at least 6.00 USD (another experiment spends from the same balance), otherwise nothing is sent.
If a key is refused or the balance runs out, the run stops, nothing else is tried, no other key is looked for.
Keys are read by the runner only at send time, from `~/.config/llm-keys/anthropic.key` and `~/.openrouter_key`; they are never printed or written to a file.

Cost projection rule (applied after the pilot, before the full run): projected cost = 1.5 x sum over models of (mean charged USD
per pilot request of that model x requests planned for that model). If the projection is above 4.00 USD, Q3 is cut to 50 runs
per model (1750 requests) and this is written to `PLAN-ADDENDUM.md` before the full run starts. Otherwise the plan runs as written.

## 7. Files and honesty rules

All raw answers, every send included, are in `responses.jsonl`; the pilot in `pilot.jsonl`. Anything that differs from this plan is
written in `DEVIATIONS.md`; this plan is not edited after registration (`PREREG.txt` holds its sha256 and the time). `RESULTS.md` is
produced by `analyze.py` from the raw files and has a section of limits. Tests: `test_pick_number.py` (parsing, metrics,
empty rule, caps; no network, no writes outside tmp). Local models are not used.
