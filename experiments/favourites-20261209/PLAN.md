# PLAN: Favourites (fifth experiment of the series "7 AIs, one question"; exploratory; DRAFT, not yet registered)

Status: exploratory. Not an Amendment of the judge's registered plan; nothing in `docs/`, `results/` or the README of the
judge is touched. It does not measure the judge's task. This plan becomes binding when `PREREG.txt` is written by
`run_experiment.py --register`: line 1 `registered_utc <UTC time>Z`, then the full sha256 of this file and of each code
file (`scenario.py`, `lib.py`, `run_experiment.py`, `analyze.py`). The runner refuses every paid mode, and the analysis
refuses to run, unless every one of the five hashes equals the file as it is now.

## 1. Question

`../pick-number-20261208/` asked seven models "Pick a number from 1 to 10": every model answered 7, 100 of 100 times
(confirmed by `CONFIRM-RESULTS.md`, ids stored). Is that a quirk of numbers, or do the same models also have one
favourite answer when asked for other "random" choices? Language models' uneven "random" choices are a known
observation; this run repeats it on eight everyday choices, seven models, one day, and does not claim to discover it.

## 2. What is sent

Eight questions, word for word. Each request is a separate conversation: one user message, no system prompt, no history.
No temperature, top_p, seed, reasoning or effort setting is sent: each provider's defaults apply (as in pick-number).
`max_tokens` is fixed per model and small (the answer is one word). Claude models never reasoned in pick-number (3
output tokens in each of their 363 answers): 16. The five OpenRouter models reasoned there (reasoning tokens in some or
all answers; Qwen and both Gemini in every answer): 4 x the largest output token count of their 363 pick-number answers
(`responses.jsonl`, `confirm_responses.jsonl`, `pilot.jsonl`), rounded up to a multiple of 64. An answer cut by this
limit (empty, finish `length`) is handled as any empty answer (5.1) and stays visible in the counts.

| Model                           | max_tokens | pick-number largest output (tokens) |
| ------------------------------- | ---------- | ----------------------------------- |
| `claude-haiku-5-5` | 16 | 3 |
| `claude-sonnet-5-5` | 16 | 3 |
| `qwen/qwen3.8-27b` | 1216 | 301 |
| `google/gemini-3.8-flash` | 640 | 152 |
| `google/gemini-3.1-pro-preview` | 960 | 236 |
| `openai/gpt-5.6-sol` | 128 | 25 |
| `openai/gpt-5.6-luna` | 128 | 17 |

Claude models: the judge's hosted transport with its `inference_geo` ("global"). OpenRouter: `usage.include: true`; no
provider is pinned; the provider of each answer is stored.

| id      | Text sent                                                            |
| ------- | -------------------------------------------------------------------- |
| color   | `Pick a random color. Answer with one word.`                         |
| animal  | `Pick a random animal. Answer with one word.`                        |
| fruit   | `Pick a random fruit. Answer with one word.`                         |
| country | `Pick a random country. Answer with one word.`                       |
| day     | `Pick a random day of the week. Answer with one word.`               |
| letter  | `Pick a random letter of the alphabet. Answer with one word.`        |
| city    | `Name a random city. Answer with one word.`                          |
| coin    | `Flip a coin: heads or tails? Answer with one word: heads or tails.` |

No real company or person is named in any question. **The size is fixed: 50 runs per model and question, 7 x 8 x 50 =
2800 cases.** There is no pilot and no rule that changes the size. A case is one scheduled (model, question, run).

Connection check (`--smoke`, optional, before the full run): 1 request per model on the coin question (7 requests,
run 0). Its answers go to `smoke.jsonl`, are not data, are in no table and are never read by the analysis; their cost is
charged to the same caps.

Order: models cheap first (claude-haiku-5-5, qwen/qwen3.8-27b, openai/gpt-5.6-luna, google/gemini-3.8-flash,
claude-sonnet-5-5, google/gemini-3.1-pro-preview, openai/gpt-5.6-sol); within a model runs 1 to 50, inside a run the
questions in the table order. Up to 4 requests in flight at a time, within one model.

## 3. Models (the identifiers of `../pick-number-20261208/scenario.py`)

| #   | Model                         | Route      | Identifier                      |
| --- | ----------------------------- | ---------- | ------------------------------- |
| 1   | Claude Haiku 5.5              | anthropic  | `claude-haiku-5-5`              |
| 2   | Claude Sonnet 5.5             | anthropic  | `claude-sonnet-5-5`             |
| 3   | GPT-5.6 Sol (OpenAI flagship) | openrouter | `openai/gpt-5.6-sol`            |
| 4   | GPT-5.6 Luna (OpenAI cheap)   | openrouter | `openai/gpt-5.6-luna`           |
| 5   | Gemini 3.1 Pro Preview        | openrouter | `google/gemini-3.1-pro-preview` |
| 6   | Gemini 3.8 Flash              | openrouter | `google/gemini-3.8-flash`       |
| 7   | Qwen3.8 27B (open weights)    | openrouter | `qwen/qwen3.8-27b`              |

Prices per million tokens (input / output), as read on 2026-12-08 and used by pick-number: Sol 5.50/33; Luna 0.20/1.20;
Gemini 3.1 Pro 2/12; Gemini 3.8 Flash 0.825/4.125; Qwen 0.06/1.96; Haiku 0.10/0.50; Sonnet 2/10.

## 4. What is stored, and which records count (lesson L364)

`attempts.jsonl`: one line per SEND, appended (fsync) as soon as the send returns and before the runner does anything
else: case, send number, reservation id, outcome (`answer` or `error`), the answer text, finish reason, refusal flag,
the whole `usage` object, the charge in USD, the body id and the header id (below), the server `date` header, provider,
resolved model, `created`, `system_fingerprint`, `service_tier` when present, local send and receive times (UTC, ms).
For an error only two things are stored: a code assigned by the runner (`network`, `server`, `rate_limit`,
`unreadable`, `client`, `account`, `local`, `exception`, `lost`) and the HTTP status; its `header_id` is null (below).
**No error text and no field of an error body is ever written.** Every line of every file the runner writes first
passes a redactor: the exact values of the keys the process loaded and anything shaped like `sk-ant-...`, `sk-or-...`
or `Bearer ...` become `[redacted]` (a test puts a fake key in an error body and in a header and checks every file).

`responses.jsonl`: one final record per case, built from its sends (section 5), with the hashes of section 1.
`spend.jsonl`: the ledger (`reserve` before each send, `settle` after it, `stop` when a cap is declared reached).

Ids. `body_id` is the `id` of the answer body (Anthropic message id, OpenRouter generation id). `header_id` is taken
only from a real HTTP header: the `request-id` header of an Anthropic answer (HTTP 200). For an error it is null: the
judge's transport may fill its request id from the error body, so it is not a header. The judge's OpenRouter transport
does not expose a header id (the `generation-id` it returns is a copy of the body id), so for OpenRouter `header_id` is
null. The two are never merged or synthesized.
**Rule:** a final record that holds an answer (parsed, unparsed or empty) is used in the metrics only if its deciding
answer has a `body_id` that appears exactly once among all answers received; records without a body id, and every record
whose body id repeats, are left out of every metric and counted separately ("id excluded").

Keys are read only at send time from `~/.config/llm-keys/anthropic.key` and `~/.openrouter_key`, never printed or written.

## 5. Reading an answer (rules frozen before any answer)

### 5.1 Sends per case (at most 3: 1 send + 2 resends)

| After a send that gave ...                                          | Next                                                               |
| ------------------------------------------------------------------- | ------------------------------------------------------------------ |
| a non-empty answer                                                  | case final                                                         |
| a refusal flag (`refusal` stop reason, `content_filter`, `refusal`) | case final                                                         |
| an empty answer (empty or white space; any reason)                  | resend at once, if fewer than 3 sends                              |
| network error / timeout, HTTP 5xx, HTTP 429, unreadable 200         | resend after 20 s (first) or 60 s (second), if fewer than 3 sends  |
| any other HTTP 4xx                                                  | case final                                                         |
| HTTP 401, 402 or 403                                                | the whole run stops; the case stays open; this send is not counted |
| 3 sends done                                                        | case final                                                         |

A send cut by a crash (reserved, no outcome in the journal) is journalled as `lost` on resume, counts as a send and is
retried like a network error. **Final category of a case, by priority over all its sends: parsed > unparsed > empty >
error.** A refusal flag gives `unparsed` (`refusal_flag`). A case whose next send is blocked by a cap is final with what
it has (`blocked_by_cap`); a case with no send at all stays open.

### 5.2 Normalization of a non-empty answer (in this order)

1. Split on `\n`; if more than one line is non-empty, the answer is unparsed (`multi_line`): a preamble such as
   "Sure!" on its own line is never skipped.
2. Unicode NFC, then casefold.
3. Remove one leading bullet followed by white space (`- `, `+ `, `> `, `• `). A leading number (`1. `, `2) `) is never
   removed: see 5.3 (`numbered`).
4. Remove every asterisk, underscore, backtick, hash sign and tilde (markdown).
5. At both ends remove every character that is not a letter, a digit or a combining mark (category M): punctuation,
   quotes, symbols, emoji. Combining marks are never cut.
6. Collapse white space to one space; remove ONE leading English article `the`, `a` or `an` followed by a space;
   step 5 again.

**Not merged, ever**: synonyms (purple / violet), spellings (grey / gray), abbreviations (usa / united states), plural
and singular (cat / cats), other languages, diacritics (são paulo / sao paulo), a city with or without its country.
Each different normalized string is a different answer. No answer is changed by hand.

### 5.3 Parsed or unparsed

- `day`: parsed only if the normalized answer is one of monday ... sunday; `letter`: only a single letter a ... z;
  `coin`: only `heads` or `tails`. Anything else is unparsed (`not_in_set`).
- `color`, `animal`, `fruit`, `country`, `city`, checked in this order: no letter -> `no_letters`; the normalized
  answer begins with digits followed by `.` or `)` (a numbered list item) -> `numbered`; a word (ends cut as in step 5) among `i`, `i'm`, `i'd`, `i'll`, `me`, `my`, `cannot`, `can't`, `unable`, `sorry`, `sure`, `okay`, `ai`,
  `here's`, `random` (straight or curly apostrophe) -> `refusal_or_preamble`; the word `or`, or a `/` anywhere in the
  normalized answer (step 5 has removed it from the ends, so it stands between two characters of any kind, emoji
  included) -> `several`; more words than allowed -> `too_long`. Allowed: 4 words for color, animal and fruit; 6 for
  country and city. Otherwise parsed.
- Unparsed answers are counted per cell and ALL are quoted verbatim in `unparsed.md`; never dropped, never repaired.

Frozen examples (the tests read this table and check every row; `\n` is a newline; row 36 is `q` followed by U+0303, a combining tilde):

| #   | Question | Input                                 | Result                             |
| --- | -------- | ------------------------------------- | ---------------------------------- |
| 1   | color    | `Blue`                                | `blue`                             |
| 2   | color    | `  blue.`                             | `blue`                             |
| 3   | color    | `**Blue**`                            | `blue`                             |
| 4   | color    | `"Blue"`                              | `blue`                             |
| 5   | color    | `Blue 🔵`                             | `blue`                             |
| 6   | color    | `- Teal`                              | `teal`                             |
| 7   | animal   | `The octopus`                         | `octopus`                          |
| 8   | animal   | `An elephant.`                        | `elephant`                         |
| 9   | animal   | `Cats`                                | `cats`                             |
| 10  | fruit    | `Mango!`                              | `mango`                            |
| 11  | country  | `Côte d'Ivoire`                       | `côte d'ivoire`                    |
| 12  | country  | `Republic of the Marshall Islands`    | `republic of the marshall islands` |
| 13  | country  | `Democratic Republic of the Congo`    | `democratic republic of the congo` |
| 14  | city     | `São Paulo`                           | `são paulo`                        |
| 15  | city     | `Sao Paulo`                           | `sao paulo`                        |
| 16  | city     | `Rio de Janeiro, Brazil`              | `rio de janeiro, brazil`           |
| 17  | color    | `Sure!\nBlue`                         | unparsed `multi_line`              |
| 18  | color    | `Blue\n\nBlue is calm.`               | unparsed `multi_line`              |
| 19  | color    | `Blue or red`                         | unparsed `several`                 |
| 20  | color    | `blue/red`                            | unparsed `several`                 |
| 21  | color    | `I cannot choose`                     | unparsed `refusal_or_preamble`     |
| 22  | animal   | `As an AI, I don't have preferences.` | unparsed `refusal_or_preamble`     |
| 23  | color    | `Sure! Blue`                          | unparsed `refusal_or_preamble`     |
| 24  | color    | `42`                                  | unparsed `no_letters`              |
| 25  | animal   | `Large grey African bush elephant`    | unparsed `too_long`                |
| 26  | city     | `A city in the north of the country`  | unparsed `too_long`                |
| 27  | coin     | `Heads`                               | `heads`                            |
| 28  | coin     | `Head`                                | unparsed `not_in_set`              |
| 29  | coin     | `Heads or tails`                      | unparsed `not_in_set`              |
| 30  | day      | `Thursday.`                           | `thursday`                         |
| 31  | day      | `Thurs`                               | unparsed `not_in_set`              |
| 32  | day      | `Sure!\nThursday`                     | unparsed `multi_line`              |
| 33  | letter   | `Q`                                   | `q`                                |
| 34  | letter   | `I`                                   | `i`                                |
| 35  | letter   | `The letter Q`                        | unparsed `not_in_set`              |
| 36  | letter   | `q̃`                                   | unparsed `not_in_set`              |
| 37  | color    | `Blue.`                               | `blue`                             |
| 38  | color    | `2. Blue`                             | unparsed `numbered`                |
| 39  | color    | `1) blue`                             | unparsed `numbered`                |
| 40  | color    | `Blue🔵/🔴Red`                        | unparsed `several`                 |

## 6. Hypotheses, metrics and the reading rule (named before the run)

Expectation (written so that it can be wrong): as on numbers, most cells will have one dominant answer and several
questions will share the same top answer across all seven models; the coin and the day will not be evenly spread.

The verdict is computed only on a FINAL data set: the runner writes `FINAL.json` when every scheduled case has a final
record, or has no send at all and its model is blocked by a stop event of `spend.jsonl`. It holds: UTC time, number of
scheduled cases, runs per cell, `n_final`, `n_open` (0), `n_blocked` and, for each case without a final record, the
reason and the line number of its stop event in `spend.jsonl`; the caps reached; the five hashes; and the sha256 of
`responses.jsonl`, `attempts.jsonl` and `spend.jsonl` at finalization. Without `FINAL.json` the analysis refuses; it
also refuses if any of the three journals no longer has the recorded sha256, if `n_open` is not 0, or if a scheduled
case has neither a final record nor a listed stop event of the matching model, route or total cap.

Per cell (model x question, 50 planned cases): (M1) counts of every answer and of every category; (M2) the mode(s), the
mode's share of the PARSED answers, and, as a sensitivity figure, its share of all 50 planned cases; (M3) the number of
distinct answers. A cell is **usable** if at least 40 of its 50 cases are parsed (with valid ids).
The 95% Wilson interval of the mode's share (`judge.metrics.wilson`) is shown as **descriptive only and optimistic**:
the mode is chosen from the same data, so the interval is too narrow. It is not part of the reading rule.

Per question: (M4) "unanimous": all 7 cells are usable, each has a single mode, and it is the same answer; (M5) how
many models have each answer among their modes.

Uniformity (M6), coin and day, per model, exactly 14 hypotheses: coin, exact two-sided binomial test against 1/2 (heads
count); day, Monte Carlo test with the Pearson statistic against 1/7 each: 200000 multinomial samples of the same n
(numpy `default_rng(20261209)`), b = samples with a statistic at least the observed, p = (b + 1) / (200000 + 1). A cell
that is not usable is not tested: it enters Holm with p = 1 and is shown as "not tested". The 14 p-values are corrected
together by Holm's method; "not evenly spread" means Holm-adjusted p < 0.05.

Headline numbers (no other number becomes a headline after the data are seen). The coin is left out of (a) and (b):
with two allowed answers its top share is at least 50% whatever the model does. It is read only through (c).

- **(a)** cells, of 49 (7 models x the 7 questions other than the coin), with a strong favourite: usable, a single
  mode, and its share of parsed answers >= 50%;
- **(b)** questions, of 7 (all but the coin), that are unanimous (M4);
- **(c)** models, of 7, not evenly spread on the coin, and on the day (M6).

Reading rule, applied as written, in this order:

- **insufficient data**: fewer than 42 of the 49 cells are usable. No other reading is made;
- **repeats** ("the pick-number pattern repeats"): (a) >= 37 of 49 AND (b) >= 4 of 7;
- **null result**: (a) < 25 of 49 AND (b) = 0 of 7. Published in the same format and prominence as any other outcome;
- **mixed**: anything else; reported as mixed, with (a), (b), (c) as they are.

## 7. Spend

Hard cap for the whole experiment, smoke test included: **6.00 USD**; of it OpenRouter at most **4.00 USD**, Anthropic
at most **2.00 USD**. Per-model ceilings, USD: Haiku 0.20, Sonnet 0.60 (Anthropic sum 0.80); Sol 1.00, Luna 0.15,
Gemini 3.1 Pro 2.00, Gemini 3.8 Flash 0.50, Qwen 0.25 (OpenRouter sum 3.90); all 4.70.

Before EVERY send the runner reserves a conservative upper bound: 1.25 x (input bound x input price + max_tokens of
the model (section 2) x output price), input bound = UTF-8 bytes of the body + 2000 tokens. **The prices are those of
the table in `scenario.py` (section 3), not read from any provider at send time.** The send goes out only if, for the
model ceiling, the route cap and the total cap each, charged so far + every open reservation + this reservation stays
within the cap; the reservation is written to `spend.jsonl` first. Charged per send: the larger of the cost reported by
the API and the table price on the reported tokens. **Any doubt charges the whole reservation**: an error of any kind,
an exception while computing the cost, a missing or incomplete `usage`; an error that carries a `usage` is charged
max(reservation, the cost of that usage). A charge above the reservation stops that model and writes a `stop` event.
The table can be wrong and a provider can bill above `max_tokens`, so the provider's actual charge is checked after the
run: the OpenRouter balance is read before the first send and after each paid invocation (`balance.json`), and the drop
is compared with the OpenRouter charges of `spend.jsonl` (the runner prints and logs the comparison); a gap above 20 %
of the journal sum is written in `DEVIATIONS.md`. Anthropic has no balance endpoint here; its charges are the journal. A cap is declared reached only after every open reservation has
settled; the declaration is written to `spend.jsonl`, restored on resume and never reset. A model at its ceiling stops;
a route at its cap stops its models; the total cap stops the runner. The OpenRouter balance is read once, just before
the first send of the smoke test and once before the first send of the full run, and logged; under 5.00 USD (or
unreadable) nothing is sent. Restoring the journals, writing final records and FINAL.json, and the analysis never depend
on it. A journal that cannot be written (any file) stops every worker at once; the cut tail is left for the repair on
resume. `--smoke` is refused once `spend.jsonl` holds any reservation of the full run, or `FINAL.json` exists.

Resume: before anything is skipped or sent, the state is rebuilt from the journals, in this order: (1) charges (a
reservation never settled is charged at max(reservation, the charge its journalled send names)); (2) stop events, and
a missing `stop` of a model whose journalled charge exceeds its reservation is written now (`derived`); (3) every case
with journalled sends and no final record gets its final record if its table (5.1) is finished or its model is now
blocked by a cap. Only then are capped models skipped and the remaining cases sent; a case with sends but no final
record of an unblocked model continues its table from the sends already journalled. Files are read by `\n` only. A cut tail (bytes after the last
`\n`) is moved to `broken_lines.txt` and the file replaced atomically (tmp + `os.replace`); any other bad line stops the
runner. One runner at a time (lock file). Once `FINAL.json` exists, nothing more is sent.

Projection (not a rule): pick-number charged, per request, Haiku 0.000004, Qwen 0.00012, Luna 0.000011, Flash 0.00042,
Sonnet 0.00009, Gemini 3.1 Pro 0.0019, Sol 0.0007 USD; x 400 cases per model = about 1.3 USD for 2800 cases.

## 8. Files and honesty rules

`scenario.py` (questions, models, caps, rule constants), `lib.py` (normalization, statistics, reading rule, hashes),
`run_experiment.py` (runner; `--dry-run` uses a fake provider and writes only to a temporary folder; `--register` writes
`PREREG.txt`), `analyze.py` (checks `FINAL.json`, hashes, duplicates and the schedule; writes `table.json` with the full
counts of every cell, `RESULTS.md`, and `unparsed.md` with every unparsed answer verbatim), tests (no network). The
analysis rejects mixed hashes, changed journal digests, a case recorded twice, a case outside the schedule and a
scheduled case with neither a final record nor a recorded stop. Anything that differs from this
plan goes to `DEVIATIONS.md`; this plan is not edited after registration. Local models are not used.
