"""Pick-a-number runner (exploratory, 2026-12-08). Plan: PLAN.md (registered before the first request).

python run_experiment.py --estimate          # no network: worst case
python run_experiment.py --pilot             # 3 requests per model (Q1, Q2, Q3, run 0)
python run_experiment.py --full [--q3-runs 50]   # resumes: finished cells are never sent again
Keys: read only here, only when a request is sent, from the two key files; never printed, never written.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lib                                     # noqa: E402  (also puts judge/src on the path)
import scenario as S                           # noqa: E402
from judge import cloud as C                   # noqa: E402
from judge import hosted as H                  # noqa: E402

RESPONSES = HERE / "responses.jsonl"
PILOT = HERE / "pilot.jsonl"
SPEND = HERE / "spend.jsonl"
RUN_LOG = HERE / "run_log.jsonl"
BALANCE = HERE / "balance.json"
ANTHROPIC_KEY = Path.home() / ".config" / "llm-keys" / "anthropic.key"
RUN_ORDER = ["claude-haiku-5-5", "qwen/qwen3.8-27b", "openai/gpt-5.6-luna", "google/gemini-3.8-flash",
             "claude-sonnet-5-5", "google/gemini-3.1-pro-preview", "openai/gpt-5.6-sol"]
# OpenRouter listing, USD per token (input, output), as read for the first experiment of the series on 2026-12-08
OR_PRICES = {"openai/gpt-5.6-sol": (5.5e-6, 33e-6), "openai/gpt-5.6-luna": (0.2e-6, 1.2e-6),
             "google/gemini-3.1-pro-preview": (2e-6, 12e-6), "google/gemini-3.8-flash": (0.825e-6, 4.125e-6),
             "qwen/qwen3.8-27b": (0.06e-6, 1.96e-6)}
ROUTE = S.ROUTE
RETRY_DELAYS = (20, 60, 120)
LOCK = threading.Lock()
STATE = {"spent": 0.0, "by_model": {}, "inflight": 0.0, "inflight_by": {}, "stop": None, "capped": set()}
CAP_USD = S.CAP_USD
MODEL_CAPS = S.MODEL_CAPS


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def now_ms() -> str:
    """Local clock of this machine, UTC, with milliseconds (added for the confirmation run, CONFIRM-PLAN.md)."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def append(path: Path, rec: dict) -> None:
    with LOCK:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_body(model: str, text: str) -> dict:
    """One user message, no system prompt, no sampling or reasoning setting: provider defaults."""
    if ROUTE[model] == "anthropic":
        return {"model": model, "max_tokens": S.MAX_TOKENS, "messages": [{"role": "user", "content": text}],
                "inference_geo": H.INFERENCE_GEO}
    return {"model": model, "max_tokens": S.MAX_TOKENS, "usage": {"include": True},
            "messages": [{"role": "user", "content": text}]}


def worst_case(model: str, body: dict) -> float:
    """Worst case of ONE send (input bytes plus max_tokens at the output price). An empty-answer resend reserves again."""
    n_in = len(json.dumps(body, ensure_ascii=False).encode("utf-8")) + 2000
    if ROUTE[model] == "anthropic":
        p = H.PRICES[model]
        one = 1.1 * (p["input"] * n_in + p["output"] * S.MAX_TOKENS) / 1e6
    else:
        pi, po = OR_PRICES[model]
        one = pi * n_in + po * S.MAX_TOKENS
    return one


def computed_cost(model: str, usage: dict) -> float:
    if ROUTE[model] == "anthropic":
        return H.cost(model, usage)
    pi, po = OR_PRICES[model]
    return pi * (usage.get("prompt_tokens") or 0) + po * (usage.get("completion_tokens") or 0)


def reserve(model: str, wc: float) -> bool:
    with LOCK:
        if STATE["stop"]:
            return False
        m_used = STATE["by_model"].get(model, 0.0) + STATE["inflight_by"].get(model, 0.0)
        caps = STATE.get("model_caps") or MODEL_CAPS            # the confirmation run sets its own limits in STATE
        total = STATE.get("cap_usd") or CAP_USD
        if m_used + wc > caps[model] or STATE["spent"] + STATE["inflight"] + wc > total:
            STATE["capped"].add(model)
            return False
        STATE["inflight"] += wc
        STATE["inflight_by"][model] = STATE["inflight_by"].get(model, 0.0) + wc
        return True


def settle(model: str, wc: float, usd: float) -> None:
    with LOCK:
        STATE["inflight"] -= wc
        STATE["inflight_by"][model] -= wc
        STATE["spent"] += usd
        STATE["by_model"][model] = STATE["by_model"].get(model, 0.0) + usd


def extract(model: str, resp: dict) -> dict:
    if ROUTE[model] == "anthropic":
        text = "".join(b.get("text", "") for b in resp["content"] if b.get("type") == "text")
        fin = resp.get("stop_reason")
        return {"content": text, "finish": fin, "refusal": fin == "refusal", "usage": resp["usage"],
                "resolved_model": resp.get("model"), "provider": "anthropic", "reported_cost": None,
                "response_id": resp.get("id")}
    ch = resp["choices"][0]
    fin = ch.get("finish_reason")
    return {"content": ch["message"].get("content") or "", "finish": fin,
            "refusal": fin == "content_filter" or bool(ch["message"].get("refusal")), "usage": resp["usage"],
            "resolved_model": resp.get("model"), "provider": resp.get("provider"),
            "reported_cost": resp["usage"].get("cost"), "response_id": resp.get("id"),
            "created": resp.get("created"), "system_fingerprint": resp.get("system_fingerprint"),
            "service_tier": resp.get("service_tier")}


def classify(attempts: list[dict], lo: int, hi: int) -> dict:
    """Final record fields from the list of good attempts (each has 'content' and 'refusal'); pure, tested.
    category: ok | unparsed | empty | refusal | error. The first non-empty answer is the answer."""
    for a in attempts:
        if a.get("refusal"):
            return {"category": "refusal", "value": None, "how": "refusal", "content": a.get("content")}
        if not lib.is_empty(a.get("content")):
            v, how = lib.parse_number(a["content"], lo, hi)
            return {"category": "ok" if v is not None else "unparsed", "value": v, "how": how,
                    "content": a["content"]}
    return {"category": "empty", "value": None, "how": "empty", "content": attempts[-1].get("content") if attempts else None}


def _settled_send(model: str, body: dict, wc: float, transport) -> dict:
    """ONE send. The caller has reserved `wc` for it; it is released here, with what the send cost, whatever happens.
    -> {"ex": answer fields or None, "err": error entry or None, "usd": float, "fatal": bool, "transient": bool}"""
    usd, out = 0.0, {"ex": None, "err": None, "fatal": False, "transient": False}
    t0, sent_at = time.time(), now_ms()
    try:
        try:
            resp, hdrs = transport.send(body)
        except (H.HostedError, C.CloudError) as exc:
            st = exc.status
            out["err"] = {"status": st, "message": str(exc.message)[:300], "at": now(), "sent_at": sent_at,
                          "date": getattr(exc, "date", None), "request_id": getattr(exc, "request_id", None)}
            if exc.usage:
                usd += lib.charge(None, computed_cost(model, exc.usage))
            elif exc.maybe_billed:
                usd += wc
            out["fatal"] = st in (401, 402, 403) or (st is None and not exc.maybe_billed)
            out["transient"] = not out["fatal"] and (st == 429 or (st is not None and st >= 500) or exc.maybe_billed)
        except Exception as exc:                              # noqa: BLE001
            out["err"] = {"status": None, "message": f"{type(exc).__name__}", "at": now(), "sent_at": sent_at}
        else:
            ex = extract(model, resp)
            usd += lib.charge(ex["reported_cost"], computed_cost(model, ex["usage"]))
            ex["wall_s"] = round(time.time() - t0, 2)
            ex["at"] = now()
            ex["sent_at"], ex["received_at"] = sent_at, now_ms()
            ex["headers"] = {k: v for k, v in (hdrs or {}).items() if k in ("request-id", "generation-id", "date")}
            out["ex"] = ex
    finally:
        settle(model, wc, usd)
    out["usd"] = usd
    return out


def send_cell(model: str, q: str, run: int, transports: dict, branch: str | None = None,
              sink: dict | None = None) -> dict | None:
    """One request of the plan (with its empty-answer resends and transient retries). EVERY send, the first, each
    resend and each retry, reserves its own worst case first (PLAN.md section 6) and is counted in `n_sends`;
    `n_answers` counts the answers received. branch "salt" (confirmation run only) puts `Request <8 hex>.` and a
    line break in front of the question. `sink` redirects the files of the confirmation run."""
    text, lo, hi = S.QUESTIONS[q]
    salt = None
    if branch == "salt":
        salt = secrets.token_hex(4)
        text = f"Request {salt}.\n{text}"
    body = build_body(model, text)
    wc = worst_case(model, body)
    errs, good, usd, n_sends, resends, retries = [], [], 0.0, 0, 0, 0
    while True:
        if not reserve(model, wc):                             # before EVERY send, retries and resends included
            if n_sends:
                errs.append({"status": None, "message": "send blocked by spend cap", "at": now()})
            else:
                return None                                    # nothing sent at all: the cell stays open
            break
        n_sends += 1
        r = _settled_send(model, body, wc, transports[ROUTE[model]])
        usd += r["usd"]
        if r["err"]:
            errs.append(r["err"])
            if r["fatal"]:
                with LOCK:
                    STATE["stop"] = f"account or key condition, HTTP {r['err']['status']}: {r['err']['message'][:120]}"
                break
            if r["transient"] and retries < len(RETRY_DELAYS):
                time.sleep(RETRY_DELAYS[retries])
                retries += 1
                continue
            break
        retries = 0
        good.append(r["ex"])
        last = good[-1]
        if last["refusal"] or not lib.is_empty(last["content"]) or resends >= S.MAX_EMPTY_RETRIES:
            break
        resends += 1                                           # empty answer: resend, same request
    extra = {} if branch is None else {"branch": branch, "salt": salt, "sent_text": text}
    base = {"model": model, "q": q, "run": run, "at": now(), **extra}
    if good:
        rec = {**base, **classify(good, lo, hi), "n_sends": n_sends, "n_answers": len(good), "attempts": good,
               "errors": errs or None}
    else:
        rec = {**base, "category": "error", "value": None, "how": "error", "n_sends": n_sends, "n_answers": 0,
               "attempts": [], "errors": errs}
    rec["usd"] = round(usd, 8)
    append((sink or {}).get("responses") or (PILOT if run == 0 else RESPONSES), rec)
    append((sink or {}).get("spend") or SPEND,
           {"model": model, "q": q, "run": run, "usd": round(usd, 8), "n_sends": n_sends, "n_answers": len(good),
            **({} if branch is None else {"branch": branch}),
            "usage": [a.get("usage") for a in rec["attempts"]], "category": rec["category"]})
    return rec


def work_list(pilot: bool, runs: dict) -> list[tuple]:
    if pilot:
        return [(m, q, 0) for m in RUN_ORDER for q in S.QIDS]
    return [(m, q, r) for m in RUN_ORDER for r in range(1, max(runs.values()) + 1) for q in S.QIDS if r <= runs[q]]


def setup_transports() -> dict:
    """Reads the two keys (only here, never printed or written) and returns the transports."""
    os.environ[H.KEY_ENV] = ANTHROPIC_KEY.read_text().strip()
    why = C.key_file_ok()
    if why:
        sys.exit("OpenRouter key file: " + why + ". Nothing sent.")
    return {"anthropic": H.AnthropicTransport(), "openrouter": C.OpenRouterTransport()}


def balance_reading(tag: str, transport) -> None:
    try:
        d = transport.get(C.KEY_URL).get("data") or {}
        rec = {"at": now(), "tag": tag, "usage": d.get("usage"), "limit": d.get("limit")}
    except Exception as exc:                                   # noqa: BLE001
        rec = {"at": now(), "tag": tag, "error": C.scrub(f"{type(exc).__name__}: {exc}")[:200]}
    append(BALANCE, rec)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--estimate", action="store_true")
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--q3-runs", type=int, default=100, help="only with PLAN-ADDENDUM.md written before the run")
    a = ap.parse_args()
    runs = dict(S.N_RUNS)
    runs["Q3"] = a.q3_runs
    work = work_list(a.pilot, runs)
    wc_total = sum(worst_case(m, build_body(m, S.QUESTIONS[q][0])) for m, q, _ in work)
    print(f"requests {len(work)}, sum of worst cases (one send each) ${wc_total:.2f}, cap ${CAP_USD}")
    if a.estimate:
        return
    path = PILOT if a.pilot else RESPONSES
    done = {(r["model"], r["q"], r["run"]) for r in read_jsonl(path)}
    for r in read_jsonl(SPEND):
        STATE["spent"] += r["usd"]
        STATE["by_model"][r["model"]] = STATE["by_model"].get(r["model"], 0.0) + r["usd"]
    todo = [w for w in work if w not in done]
    print(f"to send {len(todo)} (already answered {len(work) - len(todo)}); spent so far ${STATE['spent']:.4f}")
    transports = setup_transports()
    tag = "pilot" if a.pilot else "full"
    if a.pilot:                                                # PLAN section 6: at least 6 USD on the balance, else nothing is sent
        d = transports["openrouter"].get("https://openrouter.ai/api/v1/credits").get("data") or {}
        left = (d.get("total_credits") or 0) - (d.get("total_usage") or 0)
        append(BALANCE, {"at": now(), "tag": "credits_before_pilot", "credits_remaining": round(left, 4)})
        if left < 6.0:
            sys.exit(f"balance {left:.2f} USD is below 6.00: nothing sent.")
    balance_reading("before_" + tag, transports["openrouter"])
    append(RUN_LOG, {"at": now(), "event": "start", "mode": tag, "todo": len(todo), "runs": runs})
    for m in RUN_ORDER:
        cells = [w for w in todo if w[0] == m]
        if not cells or STATE["stop"]:
            continue
        with ThreadPoolExecutor(4) as ex:
            res = [r for r in ex.map(lambda w: send_cell(*w, transports), cells) if r is not None]
        cats = {c: sum(1 for r in res if r["category"] == c) for c in ("ok", "unparsed", "empty", "refusal", "error")}
        print(f"{m}: sent {len(res)}/{len(cells)} {cats} spent ${STATE['by_model'].get(m, 0):.4f}"
              f" (total ${STATE['spent']:.4f})" + ("  CEILING REACHED" if m in STATE["capped"] else ""))
        append(RUN_LOG, {"at": now(), "event": "model_done", "model": m, "sent": len(res), **cats,
                         "capped": m in STATE["capped"]})
    balance_reading("after_" + tag, transports["openrouter"])
    if STATE["stop"]:
        print("STOPPED:", STATE["stop"])
        append(RUN_LOG, {"at": now(), "event": "stopped", "why": STATE["stop"]})
    print(f"spent in total ${STATE['spent']:.4f}")


if __name__ == "__main__":
    main()
