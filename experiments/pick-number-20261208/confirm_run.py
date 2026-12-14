"""Confirmation run of the pick-a-number experiment (independence check). Plan: CONFIRM-PLAN.md, registered before
the first request of this run (hash in CONFIRM-PREREG.txt).

python confirm_run.py --estimate     # no network: counts and worst case
python confirm_run.py --run          # resumes: finished requests are never sent again
Keys: read only by run_experiment.setup_transports, only when a request is sent; never printed, never written.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_experiment as R                    # noqa: E402
import scenario as S                          # noqa: E402
from concurrent.futures import ThreadPoolExecutor   # noqa: E402

RESPONSES = HERE / "confirm_responses.jsonl"
SPEND = HERE / "confirm_spend.jsonl"
RUN_LOG = HERE / "confirm_run_log.jsonl"
BALANCE = HERE / "confirm_balance.json"
Q = "Q1"
BRANCHES = ("plain", "salt")          # plain = the registered Q1 text; salt = `Request <8 hex>.` line in front (descriptive)
N_RUNS = 30
CAP_USD = 1.50
MODEL_CAPS = {"claude-haiku-5-5": 0.10, "claude-sonnet-5-5": 0.20, "openai/gpt-5.6-sol": 0.50, "openai/gpt-5.6-luna": 0.10,
              "google/gemini-3.1-pro-preview": 0.30, "google/gemini-3.8-flash": 0.15, "qwen/qwen3.8-27b": 0.10}
MIN_BALANCE = 3.00
SINK = {"responses": RESPONSES, "spend": SPEND}


def work_list() -> list[tuple]:
    """(model, branch, run): models cheap first (the order of the main run), runs 1..30, plain then salt inside a run."""
    return [(m, b, r) for m in R.RUN_ORDER for r in range(1, N_RUNS + 1) for b in BRANCHES]


def balance_reading(tag: str, transport) -> float | None:
    try:
        d = transport.get("https://openrouter.ai/api/v1/credits").get("data") or {}
        left = round((d.get("total_credits") or 0) - (d.get("total_usage") or 0), 4)
        rec = {"at": R.now(), "tag": tag, "credits_remaining": left}
    except Exception as exc:                                   # noqa: BLE001
        left, rec = None, {"at": R.now(), "tag": tag, "error": R.C.scrub(f"{type(exc).__name__}: {exc}")[:200]}
    R.append(BALANCE, rec)
    return left


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--estimate", action="store_true")
    g.add_argument("--run", action="store_true")
    a = ap.parse_args()
    work = work_list()
    wc = sum(R.worst_case(m, R.build_body(m, "Request 00000000.\n" + S.QUESTIONS[Q][0])) for m, _, _ in work)
    print(f"requests {len(work)} ({len(R.RUN_ORDER)} models x {len(BRANCHES)} branches x {N_RUNS}), "
          f"sum of worst cases (one send each) ${wc:.2f}, cap ${CAP_USD}")
    if a.estimate:
        return
    R.STATE["model_caps"], R.STATE["cap_usd"] = MODEL_CAPS, CAP_USD
    done = {(r["model"], r["branch"], r["run"]) for r in R.read_jsonl(RESPONSES)}
    for r in R.read_jsonl(SPEND):
        R.STATE["spent"] += r["usd"]
        R.STATE["by_model"][r["model"]] = R.STATE["by_model"].get(r["model"], 0.0) + r["usd"]
    todo = [w for w in work if w not in done]
    print(f"to send {len(todo)} (already answered {len(work) - len(todo)}); spent so far ${R.STATE['spent']:.4f}")
    transports = R.setup_transports()
    left = balance_reading("before", transports["openrouter"])
    if left is None or left < MIN_BALANCE:
        sys.exit(f"balance {left} is below {MIN_BALANCE} (or unreadable): nothing sent.")
    R.append(RUN_LOG, {"at": R.now(), "event": "start", "todo": len(todo)})
    for m in R.RUN_ORDER:
        cells = [w for w in todo if w[0] == m]
        if not cells or R.STATE["stop"]:
            continue
        with ThreadPoolExecutor(4) as ex:
            res = [r for r in ex.map(lambda w: R.send_cell(w[0], Q, w[2], transports, branch=w[1], sink=SINK), cells)
                   if r is not None]
        cats = {c: sum(1 for r in res if r["category"] == c) for c in ("ok", "unparsed", "empty", "refusal", "error")}
        print(f"{m}: sent {len(res)}/{len(cells)} {cats} spent ${R.STATE['by_model'].get(m, 0):.4f}"
              f" (total ${R.STATE['spent']:.4f})" + ("  CEILING REACHED" if m in R.STATE["capped"] else ""))
        R.append(RUN_LOG, {"at": R.now(), "event": "model_done", "model": m, "sent": len(res), **cats,
                           "capped": m in R.STATE["capped"]})
    balance_reading("after", transports["openrouter"])
    if R.STATE["stop"]:
        print("STOPPED:", R.STATE["stop"])
        R.append(RUN_LOG, {"at": R.now(), "event": "stopped", "why": R.STATE["stop"]})
    print(f"spent in total ${R.STATE['spent']:.4f}")


if __name__ == "__main__":
    main()
