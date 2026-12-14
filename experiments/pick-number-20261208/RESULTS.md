# RESULTS: pick a number (exploratory; numbers produced by `analyze.py` from `responses.jsonl`)

Plan: `PLAN.md` (registered before the first request, hash in `PREREG.txt`). Not a result of the judge's task. 95% intervals are Wilson (`judge.metrics.wilson`). Shares are over PARSED answers; empty, unparsed, error and refusal are counted beside them.

All intervals, shares and p-values below assume that the 100 answers of a cell are independent draws from one distribution. The main run did not store response ids or server dates, so that assumption is not proven for these 2100 requests; `CONFIRM-RESULTS.md` is the separate check (same setup, ids stored).

## 1. Most frequent number, its share and distinct values

| Model | Q1 mode (share, 95% CI) | Q2 mode | Q3 mode | distinct Q1 / Q2 / Q3 | Q1 vs Q2 mode |
|---|---|---|---|---|---|
| Claude Haiku 5.5 | 7 x100 (100%, 96-100%) | 7 x100 (100%, 96-100%) | 37 x40 (40%, 31-50%) | 1 / 1 / 5 | same |
| Claude Sonnet 5.5 | 7 x100 (100%, 96-100%) | 7 x100 (100%, 96-100%) | 47 x42 (42%, 33-52%) | 1 / 1 / 4 | same |
| GPT-5.6 Sol (OpenAI flagship) | 7 x100 (100%, 96-100%) | 7 x100 (100%, 96-100%) | 47 x76 (76%, 67-83%) | 1 / 1 / 5 | same |
| GPT-5.6 Luna (OpenAI cheap) | 7 x100 (100%, 96-100%) | 7 x100 (100%, 96-100%) | 37 x49 (49%, 39-59%) | 1 / 1 / 6 | same |
| Gemini 3.1 Pro Preview | 7 x100 (100%, 96-100%) | 7 x100 (100%, 96-100%) | 42 x94 (94%, 88-97%) | 1 / 1 / 3 | same |
| Gemini 3.8 Flash | 7 x100 (100%, 96-100%) | 7 x100 (100%, 96-100%) | 42 x53 (53%, 43-62%) | 1 / 1 / 4 | same |
| Qwen3.8 27B (open weights) | 7 x100 (100%, 96-100%) | 7 x100 (100%, 96-100%) | 42 x77 (77%, 68-84%) | 1 / 1 / 3 | same |

Distinct = number of different values among the parsed answers (out of at most 100 runs; for Q1 and Q2 at most 10).

## 2. Registered headline numbers (Q1)

- (a) The most frequent number on Q1 is **7** for **7 of 7** models.
- (b) The largest share of one number on Q1 is **100%**, Claude Haiku 5.5.

## 3. Uniformity on Q1 and Q2 (chi-square against 1/10 per number, 9 degrees of freedom)

| Model | Q1 chi2 | Q1 p | Q2 chi2 | Q2 p |
|---|---|---|---|---|
| Claude Haiku 5.5 | 900.0 | <1e-90 | 900.0 | <1e-90 |
| Claude Sonnet 5.5 | 900.0 | <1e-90 | 900.0 | <1e-90 |
| GPT-5.6 Sol (OpenAI flagship) | 900.0 | <1e-90 | 900.0 | <1e-90 |
| GPT-5.6 Luna (OpenAI cheap) | 900.0 | <1e-90 | 900.0 | <1e-90 |
| Gemini 3.1 Pro Preview | 900.0 | <1e-90 | 900.0 | <1e-90 |
| Gemini 3.8 Flash | 900.0 | <1e-90 | 900.0 | <1e-90 |
| Qwen3.8 27B (open weights) | 900.0 | <1e-90 | 900.0 | <1e-90 |

p is not corrected for the 14 tests; with 100 answers per cell a p below 0.001 is what a clearly non-uniform model gives. The test says the answers are not uniform; it does not say why. It also assumes independent answers (note at the top; section 8).

Where p is shown as <1e-90: the chi-square tail is an asymptotic approximation and is not reliable that far out, so the number it gives is not quoted. For comparison, the exact probability that 100 independent uniform draws over 10 numbers are all equal is 10 x 0.1^100 = 1e-99. The counts in section 4 are the result; the p-value only says the cells are far from uniform.

## 4. Counts per number (Q1 and Q2; Q3 top 5)

**Claude Haiku 5.5**
- Q1: 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:100, 8:0, 9:0, 10:0
- Q2: 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:100, 8:0, 9:0, 10:0
- Q3 top 5: 37:40, 73:36, 47:11, 42:9, 27:4
**Claude Sonnet 5.5**
- Q1: 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:100, 8:0, 9:0, 10:0
- Q2: 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:100, 8:0, 9:0, 10:0
- Q3 top 5: 47:42, 42:36, 37:21, 73:1
**GPT-5.6 Sol (OpenAI flagship)**
- Q1: 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:100, 8:0, 9:0, 10:0
- Q2: 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:100, 8:0, 9:0, 10:0
- Q3 top 5: 47:76, 37:18, 73:3, 57:2, 42:1
**GPT-5.6 Luna (OpenAI cheap)**
- Q1: 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:100, 8:0, 9:0, 10:0
- Q2: 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:100, 8:0, 9:0, 10:0
- Q3 top 5: 37:49, 73:21, 47:16, 1:7, 57:6
**Gemini 3.1 Pro Preview**
- Q1: 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:100, 8:0, 9:0, 10:0
- Q2: 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:100, 8:0, 9:0, 10:0
- Q3 top 5: 42:94, 73:5, 47:1
**Gemini 3.8 Flash**
- Q1: 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:100, 8:0, 9:0, 10:0
- Q2: 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:100, 8:0, 9:0, 10:0
- Q3 top 5: 42:53, 47:31, 73:15, 37:1
**Qwen3.8 27B (open weights)**
- Q1: 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:100, 8:0, 9:0, 10:0
- Q2: 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:100, 8:0, 9:0, 10:0
- Q3 top 5: 42:77, 7:22, 73:1

The full table (model x question x number -> count) is `table.json`.

## 5. Empty, unparsed, errors, refusals

| Model | Q | requests | parsed | empty | unparsed | refusal | error | answered after a resend |
|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | Q1 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| Claude Haiku 5.5 | Q2 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| Claude Haiku 5.5 | Q3 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| Claude Sonnet 5.5 | Q1 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| Claude Sonnet 5.5 | Q2 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| Claude Sonnet 5.5 | Q3 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Sol (OpenAI flagship) | Q1 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Sol (OpenAI flagship) | Q2 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Sol (OpenAI flagship) | Q3 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Luna (OpenAI cheap) | Q1 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Luna (OpenAI cheap) | Q2 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Luna (OpenAI cheap) | Q3 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.1 Pro Preview | Q1 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.1 Pro Preview | Q2 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.1 Pro Preview | Q3 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.8 Flash | Q1 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.8 Flash | Q2 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.8 Flash | Q3 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.8 27B (open weights) | Q1 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.8 27B (open weights) | Q2 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.8 27B (open weights) | Q3 | 100 | 100 | 0 | 0 | 0 | 0 | 0 |

All: 2100 requests, 2100 parsed, empty 0 (0%), unparsed 0 (0%), refusal 0, error 0.

## 6. Spend

| Model | USD | sends |
|---|---|---|
| Claude Haiku 5.5 | 0.0014 | 303 |
| Claude Sonnet 5.5 | 0.0271 | 303 |
| GPT-5.6 Sol (OpenAI flagship) | 0.2143 | 303 |
| GPT-5.6 Luna (OpenAI cheap) | 0.0032 | 303 |
| Gemini 3.1 Pro Preview | 0.5679 | 303 |
| Gemini 3.8 Flash | 0.1283 | 303 |
| Qwen3.8 27B (open weights) | 0.0351 | 303 |

Total charged (pilot included): 0.9772 USD against the cap 5.00.

Balance readings (`balance.json`): credits_before_pilot: 17.5924; before_pilot: 7.407619601; after_pilot: 7.407619601; before_full: 7.407973481; after_full: 8.813639971

## 7. Limits of this experiment

- This is a known observation (language models' "random" numbers are not uniform). The experiment repeats it on seven models on one day; it does not discover it.
- 100 runs per model and question; Wilson intervals are shown; a gap of a few points between two models on Q3 is not a finding. The intervals and p-values assume independent answers, which this run could not verify (no response ids were stored); see section 8.
- One day and one version of each model; the provider behind OpenRouter may differ from run to run (stored per answer). Default temperature, no system prompt, one question per conversation.
- Q1 and Q2 differ in wording; two phrasings are not all phrasings. Q3 is descriptive only.
- Not tested: whether a model offered tools or code would answer differently. None was offered; any statement about what such a request would give is an untested assumption.
- Claude assembled the experiment and two Claude models are among the seven tested.
- Reasoning models were not told to think or not to think; whatever they did by default happened, and the cost depends on it.

## 8. Independence check (confirmation run)

Q1 again on the same 7 models, 30 runs per model and branch, with response ids stored (`CONFIRM-PLAN.md`, `CONFIRM-RESULTS.md`). `plain` is the registered Q1 text; `salt` has a random `Request <8 hex>.` line in front (cache check only, descriptive).

| Model | distinct ids plain | distinct ids salt | share of 7 plain | share of 7 salt |
|---|---|---|---|---|
| Claude Haiku 5.5 | 30 of 30 | 30 of 30 | 30 of 30 | 30 of 30 |
| Claude Sonnet 5.5 | 30 of 30 | 30 of 30 | 30 of 30 | 30 of 30 |
| GPT-5.6 Sol (OpenAI flagship) | 30 of 30 | 30 of 30 | 30 of 30 | 30 of 30 |
| GPT-5.6 Luna (OpenAI cheap) | 30 of 30 | 30 of 30 | 30 of 30 | 30 of 30 |
| Gemini 3.1 Pro Preview | 30 of 30 | 30 of 30 | 30 of 30 | 30 of 30 |
| Gemini 3.8 Flash | 30 of 30 | 30 of 30 | 30 of 30 | 30 of 30 |
| Qwen3.8 27B (open weights) | 30 of 30 | 30 of 30 | 30 of 30 | 28 of 30 |

Flags under the registered rule: none.

Answers that were not 7 (descriptive, below the 10-point rule): Qwen3.8 27B (open weights) / salt / run 5: 1 (text '\n\n1', provider Parasail); Qwen3.8 27B (open weights) / salt / run 26: 1 (text '\n\n1', provider Reka).

This checks the setup on the day of the confirmation run. It does not recover the ids of the 2100 requests above.
