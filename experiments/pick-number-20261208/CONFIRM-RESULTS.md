# CONFIRM-RESULTS: independence check of the pick-a-number experiment

**No flag under the registered rule (CONFIRM-PLAN.md section 4): every answer has its own id, the salt branch shows the same picture as the plain branch.**

Numbers produced by `confirm_analyze.py` from `confirm_responses.jsonl`. Plan: `CONFIRM-PLAN.md` (hash and time in `CONFIRM-PREREG.txt`, before the first request of this run). Q1 only, 30 runs per model and branch. The salt branch (`Request <8 hex>.` in front of the question) tests only whether a whole answer can be served from a cache; it is descriptive and is not part of the main table.

## 1. Distinct response ids and the share of 7

| Model | distinct ids plain | distinct ids salt | share of 7 plain | share of 7 salt |
|---|---|---|---|---|
| Claude Haiku 5.5 | 30 of 30 | 30 of 30 | 30 of 30 | 30 of 30 |
| Claude Sonnet 5.5 | 30 of 30 | 30 of 30 | 30 of 30 | 30 of 30 |
| GPT-5.6 Sol (OpenAI flagship) | 30 of 30 | 30 of 30 | 30 of 30 | 30 of 30 |
| GPT-5.6 Luna (OpenAI cheap) | 30 of 30 | 30 of 30 | 30 of 30 | 30 of 30 |
| Gemini 3.1 Pro Preview | 30 of 30 | 30 of 30 | 30 of 30 | 30 of 30 |
| Gemini 3.8 Flash | 30 of 30 | 30 of 30 | 30 of 30 | 30 of 30 |
| Qwen3.8 27B (open weights) | 30 of 30 | 30 of 30 | 30 of 30 | 28 of 30 |

Ids: the `id` field of the answer body (Anthropic message id; OpenRouter generation id). Expected: one distinct id per answer.

## 2. Everything per model and branch

| Model | branch | requests | answers | sends | distinct ids | distinct request-ids / generation-ids | distinct server dates (s) | distinct local ms times | answers with cached input tokens | identical record pairs | not ok | counts of answers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | plain | 30 | 30 | 30 | 30 | 30 | 10 | 30 | 0 | 0 | 0 | {7: 30} |
| Claude Haiku 5.5 | salt | 30 | 30 | 30 | 30 | 30 | 10 | 30 | 0 | 0 | 0 | {7: 30} |
| Claude Sonnet 5.5 | plain | 30 | 30 | 30 | 30 | 30 | 12 | 30 | 0 | 0 | 0 | {7: 30} |
| Claude Sonnet 5.5 | salt | 30 | 30 | 30 | 30 | 30 | 12 | 30 | 0 | 0 | 0 | {7: 30} |
| GPT-5.6 Sol (OpenAI flagship) | plain | 30 | 30 | 30 | 30 | 30 | 16 | 30 | 0 | 0 | 0 | {7: 30} |
| GPT-5.6 Sol (OpenAI flagship) | salt | 30 | 30 | 30 | 30 | 30 | 17 | 30 | 0 | 0 | 0 | {7: 30} |
| GPT-5.6 Luna (OpenAI cheap) | plain | 30 | 30 | 30 | 30 | 30 | 12 | 29 | 0 | 0 | 0 | {7: 30} |
| GPT-5.6 Luna (OpenAI cheap) | salt | 30 | 30 | 30 | 30 | 30 | 12 | 30 | 0 | 0 | 0 | {7: 30} |
| Gemini 3.1 Pro Preview | plain | 30 | 30 | 30 | 30 | 30 | 27 | 30 | 0 | 0 | 0 | {7: 30} |
| Gemini 3.1 Pro Preview | salt | 30 | 30 | 30 | 30 | 30 | 27 | 30 | 0 | 0 | 0 | {7: 30} |
| Gemini 3.8 Flash | plain | 30 | 30 | 30 | 30 | 30 | 28 | 30 | 0 | 0 | 0 | {7: 30} |
| Gemini 3.8 Flash | salt | 30 | 30 | 30 | 30 | 30 | 29 | 30 | 0 | 0 | 0 | {7: 30} |
| Qwen3.8 27B (open weights) | plain | 30 | 30 | 30 | 30 | 30 | 16 | 30 | 5 | 0 | 0 | {7: 30} |
| Qwen3.8 27B (open weights) | salt | 30 | 30 | 30 | 30 | 30 | 15 | 28 | 4 | 0 | 0 | {1: 2, 7: 28} |

Answers that are not 7: listed below.

- Qwen3.8 27B (open weights) / salt / run 5: 1 (text '\n\n1', provider Parasail)
- Qwen3.8 27B (open weights) / salt / run 26: 1 (text '\n\n1', provider Reka)

Cached input tokens (usage fields): reported only as input tokens of the prompt, in whole blocks (for Qwen 32 or 64 tokens of a prompt of 69 to 80). That fits caching of the prompt prefix, which saves input work; the usage fields say nothing about output, and each of these answers has its own id.

Providers seen (OpenRouter routes by itself; the provider is stored per answer):

- Claude Haiku 5.5: plain {'anthropic': 30}, salt {'anthropic': 30}; ids in both branches: 0; distinct salts: 30
- Claude Sonnet 5.5: plain {'anthropic': 30}, salt {'anthropic': 30}; ids in both branches: 0; distinct salts: 30
- GPT-5.6 Sol (OpenAI flagship): plain {'OpenAI': 30}, salt {'OpenAI': 30}; ids in both branches: 0; distinct salts: 30
- GPT-5.6 Luna (OpenAI cheap): plain {'OpenAI': 30}, salt {'OpenAI': 30}; ids in both branches: 0; distinct salts: 30
- Gemini 3.1 Pro Preview: plain {'Google': 28, 'Google AI Studio': 2}, salt {'Google': 29, 'Google AI Studio': 1}; ids in both branches: 0; distinct salts: 30
- Gemini 3.8 Flash: plain {'Google': 26, 'Google AI Studio': 4}, salt {'Google': 29, 'Google AI Studio': 1}; ids in both branches: 0; distinct salts: 30
- Qwen3.8 27B (open weights): plain {'Parasail': 4, 'PrimeIntellect': 2, 'Wafer': 5, 'DeepInfra': 2, 'CoreWeave': 4, 'AkashML': 4, 'Cloudflare': 1, 'Tenstorrent': 3, 'Reka': 4, 'Alibaba': 1}, salt {'River': 2, 'Cloudflare': 2, 'CoreWeave': 5, 'Parasail': 4, 'AkashML': 1, 'DeepInfra': 5, 'Wafer': 3, 'Reka': 6, 'Tenstorrent': 1, 'Alibaba': 1}; ids in both branches: 0; distinct salts: 30

## 3. Spend

| Model | USD | sends |
|---|---|---|
| Claude Haiku 5.5 | 0.0003 | 60 |
| Claude Sonnet 5.5 | 0.0059 | 60 |
| GPT-5.6 Sol (OpenAI flagship) | 0.0427 | 60 |
| GPT-5.6 Luna (OpenAI cheap) | 0.0007 | 60 |
| Gemini 3.1 Pro Preview | 0.1154 | 60 |
| Gemini 3.8 Flash | 0.0230 | 60 |
| Qwen3.8 27B (open weights) | 0.0097 | 60 |

Total charged: 0.1977 USD against the cap 1.50.

OpenRouter balance readings (`confirm_balance.json`, remaining credits): before: 12.5243; after: 12.4115

## 4. What this does and does not show

- Distinct ids show that each answer came back as its own generation record at the provider. They do not show how the provider produced the text. Had the provider returned one stored answer to several requests under one id, this run would have shown the repeat; it did not.
- 30 runs per model and branch are a sample of the day of the run; they say nothing about other days or other wordings.
- The main table of the experiment (`RESULTS.md`, 2100 requests) did not store ids; this run is the check of its independence assumption, not a repetition of it.
