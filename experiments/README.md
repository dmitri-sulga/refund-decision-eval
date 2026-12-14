# Experiments: seven AI models, two small tests (8–9 December 2026)

I directed these exploratory experiments. An AI coding assistant wrote the plans, code and tests, ran the experiments and generated the reports. The assistant used Claude, and two of the tested models were Claude models. The refund study in the root README is a separate study.

The code and documentation are available under the repository's [MIT License](../LICENSE). The model responses are research records. Provider terms govern their reuse.

## Results

The figures come from the linked reports. Spend uses the runner's accounting and can differ from provider billing.

| Experiment | Main result | Spend |
| --- | --- | --- |
| [Favourites](favourites-20261209/README.md) · [Results](favourites-20261209/RESULTS.md) | Registered reading **MIXED**. One answer accounted for at least half the parsed replies in 38 of 49 usable non-coin cells. The seven models shared a mode on one non-coin question (fruit: mango). There were 2,800 final records, including 8 unparsed. | $1.6403, including smoke |
| [Pick Number](pick-number-20261208/README.md) | All 7 models answered 7 in 100 of 100 requests each on Q1 and again on Q2. On Q3 the most frequent answer was 37, 42 or 47, with a share of 40% to 94%. All 2,100 requests parsed. | $0.9772, including pilot |
| [Pick Number response ID check](pick-number-20261208/README.md#response-id-check) | 420 distinct response-body IDs across the two wordings. With the original wording, all 7 models answered 7 in all 30 requests. With a random line added, 6 models answered 7 in 30 of 30 and Qwen3.8 27B in 28 of 30. | $0.1977 |

## Models and routes

| Model | Requested ID | Route |
| --- | --- | --- |
| Claude Haiku 5.5 | `claude-haiku-5-5` | Anthropic API |
| Claude Sonnet 5.5 | `claude-sonnet-5-5` | Anthropic API |
| GPT-5.6 Sol | `openai/gpt-5.6-sol` | OpenRouter |
| GPT-5.6 Luna | `openai/gpt-5.6-luna` | OpenRouter |
| Gemini 3.1 Pro Preview | `google/gemini-3.1-pro-preview` | OpenRouter |
| Gemini 3.8 Flash | `google/gemini-3.8-flash` | OpenRouter |
| Qwen3.8 27B | `qwen/qwen3.8-27b` | OpenRouter |

OpenRouter selected the upstream provider for its five requested model IDs. The upstream could vary across requests. The generated reports retain the historical model labels used by the analyzers.

## Favourites

On December 9, each model ID received 50 requests for each of eight everyday prompts. The fruit row in the report shows mango as the most frequent reply for every model. The seven fruit counts add up to 326 of 350 replies.

[Plan](favourites-20261209/PLAN.md) · [Local registration](favourites-20261209/PREREG.txt) · [Deviations](favourites-20261209/DEVIATIONS.md) · [Final digests](favourites-20261209/FINAL.json) · [Full counts](favourites-20261209/table.json) · [Unparsed replies](favourites-20261209/unparsed.md)

For Favourites, registration time is self-recorded; the plan hash is stored in every response line. The first smoke send is recorded in the same UTC second as registration. The plan keeps the draft heading from the locally hashed version. The plan and four local code files match the recorded hashes. The local record has no independent timestamp.

This is one sample of seven requested model IDs on December 9, 2026, with the default temperature and one English wording per question. There was no system prompt. The model-specific output limits and variable upstream routing are part of the observed setup. Counts keep distinct spellings and synonyms separate. The findings apply to these requests and support no claim about all AI models. The selected-mode Wilson intervals are descriptive and can be too narrow because selection and estimation use the same replies. The coin and weekday tests compare observed counts with equal shares. Their p-values are calibrated for independent draws under the null. The response IDs identify separate records, and replies may still be dependent. Independence was not assessed. For day of the week, `<= 5.0e-06` marks the Monte Carlo resolution after zero exceedances in 200,000 simulations.

`responses.jsonl` holds the final cases. `attempts.jsonl` records each send and response, including smoke. `spend.jsonl` records reservations and settlements, `run_log.jsonl` records run events, and `smoke.jsonl` gives the connection-check cases. The journals let readers check the response IDs and spend. The runner used a balance guard, and no spend cap was set for this run.

## Pick Number

The December 8 run used three number prompts, each sent 100 times to each of the seven requested model IDs with provider defaults. All seven share the 100% rate for 7 on Q1 and Q2. A separate Q1 run recorded distinct response-body IDs. The IDs identify separate records. Reuse of answer text and dependence between replies remain possible. The original run omitted IDs and server dates. Its intervals and p-values assume independent draws.

[Experiment guide](pick-number-20261208/README.md) · [Plan](pick-number-20261208/PLAN.md) · [Deviations](pick-number-20261208/DEVIATIONS.md)

## Reproduce the archived results

From the repository root, install the pinned dependencies, including pytest, using Python 3.12. Once installed, the tests and analyzers use the archived files and need neither a network connection nor API keys.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

(
  cd experiments/favourites-20261209 &&
  ../../.venv/bin/python -m pytest -q &&
  ../../.venv/bin/python analyze.py &&
  git diff --exit-code -- RESULTS.md table.json unparsed.md
)
```

Run pytest one folder at a time because the experiments share Python module names. Use `analyze.py` in each folder to rebuild `RESULTS.md` and `table.json`. Favourites also rebuilds `unparsed.md`. In Pick Number, `confirm_analyze.py` rebuilds `CONFIRM-RESULTS.md`.

When the release includes the original balance journals, every output should match the archive byte for byte. `balance.json` and `confirm_balance.json` use JSON Lines. In the release without those journals, the generated Pick Number reports omit their balance-reading paragraphs. The released archive still shows the historical readings. The data tables and all other lines in those reports should match.

| Test folder | Expected result |
| --- | --- |
| Favourites | 95 passed, 2 skipped |
| Pick Number | 42 passed |

The two Favourites skips are checks of behavior in an unregistered folder. The archived folder already contains `PREREG.txt`, so those checks do not run there.

A live rerun collects a new sample and incurs API charges. Use a new sibling folder with the Python files and plan files. `--estimate` runs offline and reports the sum of conservative reservations. For Favourites, register the new copy with `--register` before any `--smoke` or `--full` requests. The runners' opening comments give the options for each experiment. Use your own Anthropic key in `~/.config/llm-keys/anthropic.key` and OpenRouter key in `~/.openrouter_key` or the file named by `OPENROUTER_KEY_FILE`.
