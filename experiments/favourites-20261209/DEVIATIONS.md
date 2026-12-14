# Deviations from PLAN.md

English summary of the original run note, which was written in Russian. The summary is condensed. The Russian original is not part of this release.

PLAN.md is registered in `PREREG.txt` (sha256 and UTC time) before the first model request and is not edited after that. Every difference between the plan and what was done is listed here, numbered, with the date and whether any number of `RESULTS.md` is affected.

## 1. Balance reconciliation after the smoke test (2026-12-09, 09:54 UTC)

After the smoke test of seven requests, the runner reported a 100% gap between the spend journal and the OpenRouter balance: journal USD 0.00334, balance drop USD 0.0. The note gives the observed cause: the charge was smaller than the step in which OpenRouter updates its usage figure. The readings are in `balance.json`.

After the full run, the journal including the smoke test showed USD 1.5955 against a balance drop of USD 1.5103. The 5.3% gap was below the plan's 20% threshold. The balance check had no effect on the data or analysis. The plan and code were not changed after registration.
