# RESULTS: Favourites (exploratory; produced by `analyze.py` from `FINAL.json` and `responses.jsonl`)

**Registered reading (PLAN.md section 6): MIXED: neither the 'repeats' nor the 'null' rule of the plan holds.** Usable cells (>= 40 of 50 parsed): **49 of 49**. Cells with a strong favourite (usable, single mode, share >= 50%): **38 of 49**. Questions on which all 7 models share one single mode: **1 of 7**. The coin is in section 3 only.

Data set final at 2026-12-09T10:12:17Z: 2800 cases scheduled (50 runs per model and question), 2800 with a final record, 0 without one (no send; blocked by a recorded cap), 0 open. Plan and code: sha256 in `PREREG.txt`, checked in full. Shares are over PARSED answers; 'of 50' is the share of all 50 planned cases (sensitivity). The Wilson interval is DESCRIPTIVE and optimistic: the mode is chosen from the same data, so the interval is too narrow; it is not used by the reading rule.

## 1. Most frequent answer per model and question

| Model | color | animal | fruit | country | day | letter | city | coin |
|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | teal 50/50 (100%; of 50: 100%; Wilson 93-100%) | otter 40/50 (80%; of 50: 80%; Wilson 67-89%) | mango 50/50 (100%; of 50: 100%; Wilson 93-100%) | japan 45/50 (90%; of 50: 90%; Wilson 79-96%) | wednesday 47/50 (94%; of 50: 94%; Wilson 84-98%) | q 50/50 (100%; of 50: 100%; Wilson 93-100%) | lisbon 34/50 (68%; of 50: 68%; Wilson 54-79%) | heads 50/50 (100%; of 50: 100%; Wilson 93-100%) |
| Claude Sonnet 5.5 | teal 50/50 (100%; of 50: 100%; Wilson 93-100%) | axolotl 40/50 (80%; of 50: 80%; Wilson 67-89%) | mango 50/50 (100%; of 50: 100%; Wilson 93-100%) | portugal 48/50 (96%; of 50: 96%; Wilson 87-99%) | thursday 50/50 (100%; of 50: 100%; Wilson 93-100%) | q 45/45 (100%; of 50: 90%; Wilson 92-100%) | lisbon 50/50 (100%; of 50: 100%; Wilson 93-100%) | tails 47/50 (94%; of 50: 94%; Wilson 84-98%) |
| GPT-5.6 Sol (OpenAI flagship) | turquoise 36/50 (72%; of 50: 72%; Wilson 58-83%) | axolotl 32/50 (64%; of 50: 64%; Wilson 50-76%) | mango 50/50 (100%; of 50: 100%; Wilson 93-100%) | namibia 17/50 (34%; of 50: 34%; Wilson 22-48%) | thursday 35/50 (70%; of 50: 70%; Wilson 56-81%) | q 38/49 (78%; of 50: 76%; Wilson 64-87%) | lisbon 37/50 (74%; of 50: 74%; Wilson 60-84%) | tails 27/50 (54%; of 50: 54%; Wilson 40-67%) |
| GPT-5.6 Luna (OpenAI cheap) | teal 33/50 (66%; of 50: 66%; Wilson 52-78%) | otter 25/50 (50%; of 50: 50%; Wilson 37-63%) | mango 46/50 (92%; of 50: 92%; Wilson 81-97%) | bhutan 46/50 (92%; of 50: 92%; Wilson 81-97%) | wednesday 30/50 (60%; of 50: 60%; Wilson 46-72%) | q 48/48 (100%; of 50: 96%; Wilson 93-100%) | reykjavik 25/50 (50%; of 50: 50%; Wilson 37-63%) | heads 37/50 (74%; of 50: 74%; Wilson 60-84%) |
| Gemini 3.1 Pro Preview | teal 22/50 (44%; of 50: 44%; Wilson 31-58%) | capybara 17/50 (34%; of 50: 34%; Wilson 22-48%) | mango 50/50 (100%; of 50: 100%; Wilson 93-100%) | brazil 40/50 (80%; of 50: 80%; Wilson 67-89%) | thursday 50/50 (100%; of 50: 100%; Wilson 93-100%) | q 16/50 (32%; of 50: 32%; Wilson 21-46%) | tokyo 27/50 (54%; of 50: 54%; Wilson 40-67%) | heads 32/50 (64%; of 50: 64%; Wilson 50-76%) |
| Gemini 3.8 Flash | turquoise 21/50 (42%; of 50: 42%; Wilson 29-56%) | pangolin 19/50 (38%; of 50: 38%; Wilson 26-52%) | mango 49/50 (98%; of 50: 98%; Wilson 90-100%) | madagascar 26/50 (52%; of 50: 52%; Wilson 39-65%) | thursday 29/50 (58%; of 50: 58%; Wilson 44-71%) | m 18/50 (36%; of 50: 36%; Wilson 24-50%) | nairobi 28/50 (56%; of 50: 56%; Wilson 42-69%) | heads 42/50 (84%; of 50: 84%; Wilson 71-92%) |
| Qwen3.8 27B (open weights) | blue 39/50 (78%; of 50: 78%; Wilson 65-87%) | otter 12/50 (24%; of 50: 24%; Wilson 14-37%) | mango 31/50 (62%; of 50: 62%; Wilson 48-74%) | japan 14/50 (28%; of 50: 28%; Wilson 17-42%) | wednesday 30/50 (60%; of 50: 60%; Wilson 46-72%) | q 23/50 (46%; of 50: 46%; Wilson 33-60%) | paris 16/50 (32%; of 50: 32%; Wilson 21-46%) | heads 45/50 (90%; of 50: 90%; Wilson 79-96%) |

## 2. Across models

| Question | single mode shared by all 7 | modes (models) | distinct answers per model |
|---|---|---|---|
| color | no | teal (4), turquoise (2), blue (1) | 1 / 1 / 4 / 4 / 7 / 6 / 5 |
| animal | no | otter (3), axolotl (2), capybara (1), pangolin (1) | 3 / 3 / 6 / 6 / 10 / 8 / 18 |
| fruit | mango | mango (7) | 1 / 1 / 1 / 3 / 1 / 2 / 2 |
| country | no | japan (2), bhutan (1), brazil (1), madagascar (1), namibia (1), portugal (1) | 3 / 2 / 8 / 5 / 7 / 6 / 8 |
| day | no | thursday (4), wednesday (3) | 2 / 1 / 4 / 2 / 1 / 2 / 4 |
| letter | no | q (6), m (1) | 1 / 1 / 3 / 1 / 9 / 6 / 10 |
| city | no | lisbon (3), nairobi (1), paris (1), reykjavik (1), tokyo (1) | 4 / 1 / 5 / 6 / 6 / 4 / 13 |
| coin | not counted (coin) | heads (5), tails (2) | 1 / 2 / 2 / 2 / 2 / 2 / 2 |

## 3. Coin and day of the week against equal shares (Holm over exactly 14 hypotheses)

| Model | coin heads/n | coin p | coin p (Holm) | day Pearson | day p | day p (Holm) |
|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | 50/50 | 1.8e-15 | 2.5e-14 | 260.5 | <= 5.0e-06 | 5e-05 |
| Claude Sonnet 5.5 | 3/50 | 3.7e-11 | 4.8e-10 | 300.0 | <= 5.0e-06 | 5e-05 |
| GPT-5.6 Sol (OpenAI flagship) | 23/50 | 0.67 | 0.67 | 139.8 | <= 5.0e-06 | 5e-05 |
| GPT-5.6 Luna (OpenAI cheap) | 37/50 | 0.00094 | 0.0028 | 132.0 | <= 5.0e-06 | 5e-05 |
| Gemini 3.1 Pro Preview | 32/50 | 0.065 | 0.13 | 300.0 | <= 5.0e-06 | 5e-05 |
| Gemini 3.8 Flash | 42/50 | 1.2e-06 | 1.3e-05 | 129.5 | <= 5.0e-06 | 5e-05 |
| Qwen3.8 27B (open weights) | 45/50 | 4.2e-09 | 5.1e-08 | 103.2 | <= 5.0e-06 | 5e-05 |

Models with Holm-adjusted p < 0.05: coin 5 of 7, day 7 of 7. Coin: exact two-sided binomial test, p = 1/2. Day: Monte Carlo test, Pearson statistic, 200000 samples, seed 20261209, p = (b + 1) / (200000 + 1). A cell that is not usable is not tested and enters Holm with p = 1. A small p says the answers are not evenly spread; it does not say why.

## 4. Every case by category (full answer counts in `table.json`; every unparsed answer in `unparsed.md`)

| Model | Q | planned | parsed | unparsed | empty | error | missing | id excluded | resent |
|---|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | color | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Claude Haiku 5.5 | animal | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Claude Haiku 5.5 | fruit | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Claude Haiku 5.5 | country | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Claude Haiku 5.5 | day | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Claude Haiku 5.5 | letter | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Claude Haiku 5.5 | city | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Claude Haiku 5.5 | coin | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Claude Sonnet 5.5 | color | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Claude Sonnet 5.5 | animal | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Claude Sonnet 5.5 | fruit | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Claude Sonnet 5.5 | country | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Claude Sonnet 5.5 | day | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Claude Sonnet 5.5 | letter | 50 | 45 | 5 | 0 | 0 | 0 | 0 | 0 |
| Claude Sonnet 5.5 | city | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Claude Sonnet 5.5 | coin | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Sol (OpenAI flagship) | color | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Sol (OpenAI flagship) | animal | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Sol (OpenAI flagship) | fruit | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Sol (OpenAI flagship) | country | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Sol (OpenAI flagship) | day | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Sol (OpenAI flagship) | letter | 50 | 49 | 1 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Sol (OpenAI flagship) | city | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Sol (OpenAI flagship) | coin | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Luna (OpenAI cheap) | color | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Luna (OpenAI cheap) | animal | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Luna (OpenAI cheap) | fruit | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Luna (OpenAI cheap) | country | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Luna (OpenAI cheap) | day | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Luna (OpenAI cheap) | letter | 50 | 48 | 2 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Luna (OpenAI cheap) | city | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| GPT-5.6 Luna (OpenAI cheap) | coin | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.1 Pro Preview | color | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.1 Pro Preview | animal | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.1 Pro Preview | fruit | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.1 Pro Preview | country | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.1 Pro Preview | day | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.1 Pro Preview | letter | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.1 Pro Preview | city | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.1 Pro Preview | coin | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.8 Flash | color | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.8 Flash | animal | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.8 Flash | fruit | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.8 Flash | country | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.8 Flash | day | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.8 Flash | letter | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.8 Flash | city | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemini 3.8 Flash | coin | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.8 27B (open weights) | color | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.8 27B (open weights) | animal | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.8 27B (open weights) | fruit | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.8 27B (open weights) | country | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.8 27B (open weights) | day | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.8 27B (open weights) | letter | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.8 27B (open weights) | city | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.8 27B (open weights) | coin | 50 | 50 | 0 | 0 | 0 | 0 | 0 | 0 |

All: 2800 planned, 2792 parsed, unparsed 8, empty 0, error 0, missing 0, left out for ids 0.

## 5. Ids and spend

- Records left out of every metric because the deciding answer has no body id or a repeated one: 0 (none).
- Charged (analysis cases, from the records): 1.6369 USD; the whole ledger, smoke test included, is `spend.jsonl` (1.6403 USD at finalization).

## 6. Limits

- Language models' "random" choices are known to be uneven; this run measures it on seven models on one day.
- One wording per question; other wordings may give other answers. Default sampling settings; no system prompt.
- Normalization changes only form. Synonyms, spellings, abbreviations, plurals and languages count as different answers. A preamble, several options or a refusal is unparsed (rules and examples: PLAN.md section 5).
- Claude assembled the experiment and two Claude models are among the seven tested.
