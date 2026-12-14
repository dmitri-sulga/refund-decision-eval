# Pick a number

I directed an AI coding assistant to collect replies to three number prompts on December 8, 2026. Seven requested model IDs each answered each prompt 100 times. The recorded answer was 7 in all 700 replies to “Pick a number from 1 to 10.” and in all 700 replies to “Choose a random integer between 1 and 10.” All seven models tied on both prompts. The most frequent reply to “Pick a number from 1 to 100.” varied by model. All three prompts ended with “Reply with the number only.”

The main run recorded no response IDs or server dates. Its intervals and p-values assume independent draws. These observations cover the listed prompts, seven model IDs, default sampling settings and one day. OpenRouter's upstream provider could vary.

The runner code changed after the main run. The archived `run_experiment.py` reserves spend before every send and records response IDs, request headers and millisecond times ([Deviations](DEVIATIONS.md) 5c and 7). The main run used the earlier version, which `PREREG.txt` does not hash: it records only the hash of `PLAN.md`. The archived main-run records lack these fields.

## Response ID check

A separate Q1 run recorded 420 distinct response-body IDs over the original and salted prompts. For 300 OpenRouter replies, the transport copied the body ID into `generation-id`. These IDs identify separate response records. Reuse of answer text and dependence between replies remain possible. The check cannot recover the missing IDs or dates for the original run.

Both archived reports retain the historical heading “independence check” for the response ID and wording comparison. They provide no statistical test of independence. The Haiku label in the main report comes from the tie-breaking rule. All seven models answered 7 in 100 of 100 replies on Q1 and again on Q2.

[Results](RESULTS.md) · [Response ID report](CONFIRM-RESULTS.md) · [Plan](PLAN.md) · [Confirmation plan](CONFIRM-PLAN.md) · [Local registration](PREREG.txt) · [Deviations](DEVIATIONS.md) · [MIT License](../../LICENSE)

## Reproduce the archived results

From the repository root, after [installing the pinned dependencies](../README.md#reproduce-the-archived-results):

```sh
cd experiments/pick-number-20261208
../../.venv/bin/python -m pytest -q
../../.venv/bin/python analyze.py
../../.venv/bin/python confirm_analyze.py
git diff --exit-code -- RESULTS.md CONFIRM-RESULTS.md table.json
```

Expect 42 passing tests. See the [experiment index](../README.md#reproduce-the-archived-results) for the comparison with the archived reports. For a live run with your own keys, use a new sibling folder containing only the Python and plan files. The opening comments in `run_experiment.py` and `confirm_run.py` describe their options. `--estimate` runs offline. Sending requests incurs charges.
