# Favourites

On December 9, 2026, I directed an AI coding assistant to send eight short English prompts to seven requested model IDs, 50 times per prompt and model. The registered reading was **MIXED**. One answer accounted for at least half the parsed replies in 38 of 49 usable non-coin cells. Fruit was the only non-coin question on which all seven shared a mode. Mango accounted for 326 of 350 replies to that question.

[Results](RESULTS.md) · [Full counts](table.json) · [Unparsed replies](unparsed.md) · [Plan](PLAN.md) · [Local registration](PREREG.txt) · [Deviations](DEVIATIONS.md) · [Final digests](FINAL.json)

Start with the results, then use the full counts for individual answers and the deviations for changes from the plan. Spelling variants and synonyms count as distinct answers. The selected-mode Wilson intervals are descriptive. Using the same replies to pick the mode and estimate its share can make the intervals too narrow.

The run used the default temperature, one English wording per question, no system prompt and model-specific output limits. Upstream routing could vary. The observations describe these requests on one day and support no claim about all AI models. The coin and weekday p-values are calibrated for independent draws with equal shares under the null. The response IDs identify separate records, and the replies may still be dependent. Independence was not assessed.

The registration time is self-recorded. The first smoke send and registration fall within the same UTC second. The hashed plan retains its draft heading. The runner had a balance guard, and no spend cap was set for this run.

From the repository root, after [installing the pinned dependencies](../README.md#reproduce-the-archived-results):

```sh
cd experiments/favourites-20261209
../../.venv/bin/python -m pytest -q
../../.venv/bin/python analyze.py
git diff --exit-code -- RESULTS.md table.json unparsed.md
```

Expect 95 passing tests, two skips for checks that require an unregistered copy, and an empty diff. The analyzer verifies the recorded digests of `responses.jsonl`, `attempts.jsonl` and `spend.jsonl` before rebuilding the results. The seven connection checks in `smoke.jsonl` are outside the outcome analysis.
