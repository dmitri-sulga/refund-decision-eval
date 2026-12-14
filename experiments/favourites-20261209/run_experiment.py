"""Runner of the "Favourites" experiment (exploratory). Plan: PLAN.md.

python run_experiment.py --estimate              # no network: case count and sum of reservations
python run_experiment.py --dry-run [--out DIR]   # no network, no keys: fake provider, files in DIR (default: a new tmp dir)
python run_experiment.py --register              # writes PREREG.txt (UTC time, sha256 of PLAN.md and the code files)
python run_experiment.py --smoke                 # 1 request per model on the coin question -> smoke.jsonl (not data)
python run_experiment.py --full                  # the 2800 cases; resumes from the journals; writes FINAL.json
Paid modes refuse to start unless PREREG.txt holds the sha256 of PLAN.md and of every code file as they are now, and
once FINAL.json exists. Keys: read only in setup_transports(), only in a paid mode; never printed, never written.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lib                                     # noqa: E402  (also puts judge/src on the path)
import scenario as S                           # noqa: E402
from judge import cloud as C                   # noqa: E402
from judge import hosted as H                  # noqa: E402

ANTHROPIC_KEY = Path.home() / ".config" / "llm-keys" / "anthropic.key"
CREDITS_URL = "https://openrouter.ai/api/v1/credits"
RETRY_DELAYS = list(S.RETRY_DELAYS)
FILE_LOCK = threading.Lock()
COND = threading.Condition()
STATE: dict = {}
RETRYABLE = ("network", "server", "rate_limit", "unreadable", "exception", "lost")


class Paths:
    def __init__(self, d: Path):
        self.dir = Path(d)
        j = self.dir.joinpath
        self.responses, self.smoke, self.attempts = j("responses.jsonl"), j("smoke.jsonl"), j("attempts.jsonl")
        self.spend, self.run_log, self.balance, self.final = j("spend.jsonl"), j("run_log.jsonl"), j("balance.json"), j("FINAL.json")
        self.broken, self.lock = j("broken_lines.txt"), j(".runner.lock")


def fresh_state() -> None:
    with COND:
        STATE.clear()
        STATE.update({"spent": 0.0, "by_model": defaultdict(float), "by_route": defaultdict(float), "inflight": 0.0,
                      "inflight_by": defaultdict(float), "inflight_route": defaultdict(float), "stop": None,
                      "capped": {}, "capped_route": {}})


fresh_state()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# ------------------------------------------------------------------ secrets, journals
SECRET_PATTERNS = re.compile(r"sk-ant-[A-Za-z0-9_\-]+|sk-or-[A-Za-z0-9_\-]+|Bearer\s+[A-Za-z0-9._~+/=\-]+")
SECRETS: set[str] = set()                      # exact key values loaded by this process (memory only)


def redact(text: str) -> str:
    """Every line of every file passes here before it is written: the exact values of the keys this process loaded
    (the Anthropic key, the keys the OpenRouter transport read) and anything shaped like sk-ant-..., sk-or-... or
    Bearer ... are replaced by [redacted]."""
    keys = set(SECRETS) | set(getattr(C, "_KEYS_READ", ()))
    if os.environ.get(H.KEY_ENV):
        keys.add(os.environ[H.KEY_ENV])
    text = SECRET_PATTERNS.sub("[redacted]", text)
    for k in sorted((k for k in keys if k and len(k) >= 8), key=len, reverse=True):
        text = text.replace(k, "[redacted]")
    return SECRET_PATTERNS.sub("[redacted]", text)


class JournalError(RuntimeError):
    """A journal could not be written: every worker stops at once; the tail is left for repair on resume."""


def halt(why: str) -> None:
    with COND:
        STATE["stop"] = {"scope": "journal", "why": why, "at": now()}
        COND.notify_all()


def append(path: Path, rec: dict) -> None:
    line = redact(json.dumps(rec, ensure_ascii=False, sort_keys=True)) + "\n"
    try:
        with FILE_LOCK:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
    except BaseException as exc:                              # noqa: BLE001 - any failure stops every worker
        halt(f"cannot write {Path(path).name}: {type(exc).__name__}")
        raise JournalError(f"cannot write {Path(path).name}: {type(exc).__name__}") from None


def atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(redact(data.decode("utf-8")).encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_or_none(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def numbered_jsonl(path: Path) -> list[tuple[int, dict]]:
    """-> [(line number counted from 1 on \\n, record)] for the non-blank lines."""
    if not path.exists():
        return []
    return [(i + 1, json.loads(l.decode("utf-8"))) for i, l in enumerate(path.read_bytes().split(b"\n")) if l.strip()]


def read_jsonl(path: Path) -> list[dict]:
    """Lines are split on \\n only (never on U+2028 and the like). A line that is not JSON raises ValueError."""
    if not path.exists():
        return []
    out = []
    for i, l in enumerate(path.read_bytes().split(b"\n")):
        if l.strip():
            try:
                out.append(json.loads(l.decode("utf-8")))
            except ValueError as exc:
                raise ValueError(f"{path.name}: line {i + 1} is not JSON") from exc
    return out


def _is_json(b: bytes) -> bool:
    try:
        json.loads(b.decode("utf-8"))
        return True
    except ValueError:
        return False


def repair_tail(path: Path, broken: Path) -> int:
    """Only the tail (bytes after the last \\n: a write cut by a crash) may be broken: it is moved, as text, to
    broken_lines.txt and the file is replaced atomically (tmp + os.replace). A tail that is whole JSON only gets its
    newline. A bad line that ends with \\n stops the runner. -> number of lines moved."""
    if not path.exists() or path.stat().st_size == 0:
        return 0
    raw = path.read_bytes()
    *body, tail = raw.split(b"\n")
    for i, l in enumerate(body):
        if l.strip() and not _is_json(l):
            sys.exit(f"{path.name}: line {i + 1} is not JSON and is not the cut tail; nothing sent. Look at it by hand.")
    if not tail:
        return 0
    if _is_json(tail):
        atomic_write(path, raw + b"\n")
        return 0
    with open(broken, "ab") as f:
        f.write(redact((b"[" + path.name.encode() + b" " + now().encode() + b"] " + tail).decode("utf-8", "replace"))
                .encode("utf-8") + b"\n")
        f.flush()
        os.fsync(f.fileno())
    atomic_write(path, b"".join(l + b"\n" for l in body))
    return 1


# ------------------------------------------------------------------ request body, cost
def build_body(model: str, text: str) -> dict:
    """One user message, no system prompt, no sampling or reasoning setting: provider defaults. max_tokens is the fixed,
    small value of scenario.MAX_TOKENS for the model."""
    if S.ROUTE[model] == "anthropic":
        return {"model": model, "max_tokens": S.MAX_TOKENS[model], "messages": [{"role": "user", "content": text}],
                "inference_geo": H.INFERENCE_GEO}
    return {"model": model, "max_tokens": S.MAX_TOKENS[model], "usage": {"include": True},
            "messages": [{"role": "user", "content": text}]}


def prices(model: str) -> tuple[float, float]:
    """USD per token (input, output), from the table in scenario.py only (not read from any provider)."""
    return S.PRICES[model]


def reservation(model: str, body: dict) -> float:
    """Conservative upper bound of ONE send: 1.25 x (input bound x input price + max_tokens x output price); the input
    bound is the body's UTF-8 byte count plus 2000 tokens."""
    pi, po = prices(model)
    n_in = len(json.dumps(body, ensure_ascii=False).encode("utf-8")) + S.INPUT_ALLOWANCE
    return S.RESERVE_FACTOR * (pi * n_in + po * body["max_tokens"])


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x >= 0


def answer_cost(model: str, usage) -> float:
    """max(reported cost, listed price x reported tokens). Raises ValueError when usage is missing or incomplete."""
    if not isinstance(usage, dict):
        raise ValueError("no usage")
    if S.ROUTE[model] == "anthropic":
        if not (_num(usage.get("input_tokens")) and _num(usage.get("output_tokens"))):
            raise ValueError("usage without token counts")
        pi, po = S.PRICES[model]
        return max(H.cost(model, usage), pi * usage["input_tokens"] + po * usage["output_tokens"])
    if not (_num(usage.get("prompt_tokens")) and _num(usage.get("completion_tokens"))):
        raise ValueError("usage without token counts")
    pi, po = S.OR_PRICES[model]
    computed = pi * usage["prompt_tokens"] + po * usage["completion_tokens"]
    return max(float(usage["cost"]) if _num(usage.get("cost")) else 0.0, computed)


# ------------------------------------------------------------------ budget
def _stop_event(scope: str, key: str, why: str) -> dict:
    return {"ev": "stop", "scope": scope, "key": key, "why": why, "at": now()}


def blocked(model: str) -> bool:
    return bool(STATE["stop"]) or model in STATE["capped"] or S.ROUTE[model] in STATE["capped_route"]


def reserve(model: str, wc: float, paths: Paths | None, case=None) -> str | None:
    """Reserve one send against the model ceiling, the route cap and the total cap. If it does not fit while other
    reservations are still open, wait for them to settle: a cap is declared reached only on settled amounts. The
    declaration is written to spend.jsonl and restored on resume. -> reservation id, or None (nothing may be sent)."""
    route, ev = S.ROUTE[model], None
    with COND:
        while True:
            if blocked(model):
                return None
            m_s, r_s, t_s = STATE["by_model"][model], STATE["by_route"][route], STATE["spent"]
            m_i, r_i, t_i = STATE["inflight_by"][model], STATE["inflight_route"][route], STATE["inflight"]
            if (m_s + m_i + wc <= S.MODEL_CAPS[model] and r_s + r_i + wc <= S.ROUTE_CAPS[route]
                    and t_s + t_i + wc <= S.CAP_USD):
                break
            if t_i > 1e-12:
                COND.wait(timeout=1.0)
                continue
            if m_s + wc > S.MODEL_CAPS[model]:
                STATE["capped"][model] = ev = _stop_event("model", model, f"model ceiling {S.MODEL_CAPS[model]} USD")
            elif r_s + wc > S.ROUTE_CAPS[route]:
                STATE["capped_route"][route] = ev = _stop_event("route", route, f"route cap {S.ROUTE_CAPS[route]} USD")
            else:
                STATE["stop"] = ev = _stop_event("total", "total", f"total cap {S.CAP_USD} USD")
            break
        if ev is None:
            STATE["inflight"] += wc
            STATE["inflight_by"][model] += wc
            STATE["inflight_route"][route] += wc
    if ev is not None:
        if paths is not None:
            append(paths.spend, ev)
        return None
    sid = uuid.uuid4().hex
    if paths is not None:                                     # a failed write raises JournalError: everything stops
        append(paths.spend, {"ev": "reserve", "sid": sid, "model": model, "route": route, "wc": wc,
                             "case": list(case) if case else None, "at": now()})
    return sid


def settle(model: str, sid: str, wc: float, usd: float, paths: Paths | None, unclear: bool = False) -> None:
    """Close a reservation at its charge. A charge above the reservation stops the model (event written)."""
    route = S.ROUTE[model]
    over = usd > wc * (1 + 1e-9)
    with COND:
        STATE["inflight"] -= wc
        STATE["inflight_by"][model] -= wc
        STATE["inflight_route"][route] -= wc
        STATE["spent"] += usd
        STATE["by_model"][model] += usd
        STATE["by_route"][route] += usd
        ev = None
        if over:
            STATE["capped"][model] = ev = _stop_event("model", model, f"charge {usd:.6f} above reservation {wc:.6f}")
        COND.notify_all()
    if paths is not None:
        append(paths.spend, {"ev": "settle", "sid": sid, "model": model, "usd": usd, "unclear": unclear, "at": now()})
        if ev:
            append(paths.spend, ev)


def restore(paths: Paths) -> dict:
    """Rebuild STATE from spend.jsonl and attempts.jsonl BEFORE anything else: settled sends at their charge; a
    reservation never settled (a crash while the send was out) at max(its reservation, the charge its journalled
    attempt names); stop events are restored, never reset; a charge above its reservation with no stop event of its
    model in the journal (a crash between the charge and the stop) gets its stop event now (`derived`). A reservation
    of a case with no attempt in the journal gets a `lost` attempt. -> {"settled", "unsettled", "lost", "derived"}"""
    res, done, stops = {}, {}, []
    for r in read_jsonl(paths.spend):
        if r.get("ev") == "reserve":
            res[r["sid"]] = r
        elif r.get("ev") == "settle":
            done[r["sid"]] = r
        elif r.get("ev") == "stop":
            stops.append(r)
    atts = {a["sid"]: a for a in read_jsonl(paths.attempts) if a.get("sid")}
    lost, stopped = 0, {e["key"] for e in stops if e.get("scope") == "model"}
    derived = []
    with COND:
        for sid, r in res.items():
            usd = done[sid]["usd"] if sid in done else max(r["wc"], (atts.get(sid) or {}).get("usd") or 0.0)
            STATE["spent"] += usd
            STATE["by_model"][r["model"]] += usd
            STATE["by_route"][r["route"]] += usd
            if usd > r["wc"] * (1 + 1e-9) and r["model"] not in stopped:
                stopped.add(r["model"])
                derived.append({**_stop_event("model", r["model"], f"charge {usd:.6f} above reservation "
                                              f"{r['wc']:.6f}"), "derived": True})
        for e in stops + derived:
            if e["scope"] == "model":
                STATE["capped"][e["key"]] = e
            elif e["scope"] == "route":
                STATE["capped_route"][e["key"]] = e
            else:
                STATE["stop"] = e
    for e in derived:
        append(paths.spend, e)
    for sid, r in res.items():
        if sid not in done and sid not in atts and r.get("case"):
            append(paths.attempts, {"ev": "attempt", "case": r["case"], "sid": sid, "outcome": "lost", "usd": r["wc"],
                                    "err": {"code": "lost", "status": None, "header_id": None}, "at": now()})
            lost += 1
    return {"settled": len(done), "unsettled": len(set(res) - set(done)), "lost": lost, "derived": len(derived)}


# ------------------------------------------------------------------ one send
def err_code(exc) -> str:
    st = getattr(exc, "status", None)
    if not isinstance(exc, (H.HostedError, C.CloudError)):
        return "exception"
    if st in (401, 402, 403):
        return "account"
    if st == 429:
        return "rate_limit"
    if st is not None and st >= 500:
        return "server"
    if st == 200:
        return "unreadable"
    if st is None:
        return "network" if exc.maybe_billed else "local"
    return "client"


def extract(model: str, resp: dict, hdrs: dict) -> dict:
    """The fields kept from an answer. body_id = `id` of the body; header_id = Anthropic's `request-id` HTTP header
    (the judge's transport reads it from the response headers of a 200). The OpenRouter transport of the judge returns
    no header id (its `generation-id` is a copy of the body id): None."""
    if S.ROUTE[model] == "anthropic":
        fin = resp.get("stop_reason")
        return {"content": "".join(b.get("text", "") for b in resp.get("content") or [] if b.get("type") == "text"),
                "finish": fin, "refusal": fin == "refusal", "usage": resp.get("usage"),
                "resolved_model": resp.get("model"), "provider": "anthropic", "body_id": resp.get("id"),
                "header_id": (hdrs or {}).get("request-id"), "header_date": (hdrs or {}).get("date")}
    ch = (resp.get("choices") or [{}])[0]
    msg, fin = ch.get("message") or {}, ch.get("finish_reason")
    return {"content": msg.get("content") or "", "finish": fin,
            "refusal": fin == "content_filter" or bool(msg.get("refusal")), "usage": resp.get("usage"),
            "resolved_model": resp.get("model"), "provider": resp.get("provider"), "body_id": resp.get("id"),
            "header_id": None, "header_date": (hdrs or {}).get("date"), "created": resp.get("created"),
            "system_fingerprint": resp.get("system_fingerprint"), "service_tier": resp.get("service_tier")}


def one_send(model: str, body: dict, wc: float, sid: str, transport, paths: Paths, case, k: int) -> dict:
    """Send once. The outcome (answer or error code, ids, charge, reservation id) is appended to attempts.jsonl
    BEFORE the reservation is settled and before anything else happens. Of an error only the runner's code and the
    HTTP status are stored; header_id is null (the judge's transports may fill `request_id` from the error BODY, so it
    is not a header); no field of the error body is written. An error is charged max(reservation, the cost of the
    usage it carries, if any)."""
    sent_at, t0 = now(), time.time()
    att = {"ev": "attempt", "case": list(case), "k": k, "sid": sid, "sent_at": sent_at}
    try:
        resp, hdrs = transport.send(body)
    except BaseException as exc:                              # noqa: BLE001 - any failure: charged in full
        if isinstance(exc, KeyboardInterrupt):
            raise
        try:
            billed = answer_cost(model, getattr(exc, "usage", None))
        except Exception:                                     # noqa: BLE001 - no usable usage: the reservation
            billed = 0.0
        st = getattr(exc, "status", None)
        att.update(outcome="error", usd=max(wc, billed), unclear=True, received_at=now(),
                   err={"code": err_code(exc), "status": st if isinstance(st, int) else None, "header_id": None})
    else:
        try:
            ex = extract(model, resp, hdrs)
        except Exception:                                     # noqa: BLE001
            ex = {"content": None, "refusal": False, "usage": None, "body_id": None, "header_id": None}
        try:
            usd, unclear = answer_cost(model, ex.get("usage")), False
        except Exception:                                     # noqa: BLE001 - no usage or no price: full reservation
            usd, unclear = wc, True
        att.update(outcome="answer", usd=usd, unclear=unclear, received_at=now(), wall_s=round(time.time() - t0, 3), **ex)
    append(paths.attempts, att)
    settle(model, sid, wc, att["usd"], paths, att["unclear"])
    return att


# ------------------------------------------------------------------ the case automaton (PLAN.md section 5, table)
def _counted(atts: list[dict]) -> list[dict]:
    return [a for a in atts if (a.get("err") or {}).get("code") != "account"]


def next_step(atts: list[dict]) -> tuple[str, float]:
    """-> ("send", delay seconds) or ("final", 0). At most MAX_SENDS sends; a non-empty answer or a refusal flag ends
    the case; an empty answer is resent at once; a network error, 5xx, 429 (or a send lost in a crash) is resent
    after a delay; any other error ends the case. Account errors (401/402/403) are not counted: they stop the run."""
    c = _counted(atts)
    if any(a["outcome"] == "answer" and (a.get("refusal") or not lib.is_empty(a.get("content"))) for a in c):
        return "final", 0
    if len(c) >= S.MAX_SENDS:
        return "final", 0
    if not c:
        return "send", 0
    last = c[-1]
    if last["outcome"] == "answer":
        return "send", 0
    if last["err"]["code"] in RETRYABLE:
        n_err = sum(1 for a in c if a["outcome"] != "answer")
        return "send", RETRY_DELAYS[min(n_err, len(RETRY_DELAYS)) - 1]
    return "final", 0


def classify(atts: list[dict], qid: str) -> dict:
    """Final category by priority parsed > unparsed > empty > error over all answers of the case. A refusal flag of
    the API is `unparsed` (how `refusal_flag`). The deciding answer gives content and ids."""
    best = None
    for a in _counted(atts):
        if a["outcome"] != "answer":
            cand = (0, "error", None, "error")
        elif a.get("refusal"):
            cand = (2, "unparsed", None, "refusal_flag")
        elif lib.is_empty(a.get("content")):
            cand = (1, "empty", None, "empty")
        else:
            v, how = lib.parse_answer(a["content"], qid)
            cand = (3, "parsed", v, how) if v is not None else (2, "unparsed", None, how)
        if best is None or cand[0] > best[0][0]:
            best = (cand, a)
    if best is None:
        return {"category": "error", "value": None, "how": "error", "content": None, "body_id": None, "header_id": None}
    (_, cat, v, how), a = best
    return {"category": cat, "value": v, "how": how, "content": a.get("content"),
            "body_id": a.get("body_id") if a["outcome"] == "answer" else None, "header_id": a.get("header_id")}


def send_case(model: str, qid: str, run: int, transports: dict, paths: Paths, hashes: dict | None,
              prior: list[dict] | None = None) -> dict | None:
    """Run the automaton of one case, journalling every send. -> the final record (appended to responses.jsonl, or
    smoke.jsonl for run 0), or None if the case stays open (nothing could be sent, or the run stopped)."""
    case, text = (model, qid, run), S.QUESTIONS[qid][0]
    body = build_body(model, text)
    wc = reservation(model, body)
    atts, cap_blocked = list(prior or []), False
    while True:
        step, delay = next_step(atts)
        if step == "final":
            break
        if delay:
            time.sleep(delay)
        sid = reserve(model, wc, paths, case)
        if sid is None:
            if not _counted(atts) or (STATE["stop"] or {}).get("scope") in ("account", "journal"):
                return None
            cap_blocked = True
            break
        a = one_send(model, body, wc, sid, transports[S.ROUTE[model]], paths, case, len(atts) + 1)
        atts.append(a)
        if (a.get("err") or {}).get("code") == "account":
            with COND:
                STATE["stop"] = {"scope": "account", "why": f"HTTP {a['err']['status']}", "at": now()}
            append(paths.run_log, {"at": now(), "event": "account_stop", "status": a["err"]["status"]})
            return None
    return write_final(case, atts, paths, hashes, cap_blocked)


def write_final(case: tuple, atts: list[dict], paths: Paths, hashes: dict | None, cap_blocked: bool) -> dict:
    model, qid, run = case
    text = S.QUESTIONS[qid][0]
    keep = ("k", "sid", "outcome", "content", "finish", "refusal", "body_id", "header_id", "header_date", "usage",
            "usd", "unclear", "err", "provider", "resolved_model", "created", "system_fingerprint", "service_tier",
            "sent_at", "received_at")
    rec = {"model": model, "q": qid, "run": run, "sent_text": text, "at": now(), "hashes": hashes,
           **classify(atts, qid), "n_sends": len(_counted(atts)), "blocked_by_cap": cap_blocked,
           "attempts": [{k: a.get(k) for k in keep} for a in atts], "usd": sum(a.get("usd") or 0.0 for a in atts)}
    append(paths.smoke if run == 0 else paths.responses, rec)
    return rec


# ------------------------------------------------------------------ schedule, registration
def schedule() -> list[tuple]:
    return [(m, q, r) for m in S.RUN_ORDER for r in range(1, S.N_RUNS + 1) for q in S.QIDS]


def smoke_schedule() -> list[tuple]:
    return [(m, S.SMOKE_QID, 0) for m in S.RUN_ORDER]


def prereg_check(folder: Path = HERE) -> tuple[dict | None, str | None]:
    """-> (registered hashes, None) if PREREG.txt is well formed and every hash equals the file as it is now."""
    p = folder / "PREREG.txt"
    if not p.exists():
        return None, "PREREG.txt does not exist (the plan is not registered)"
    try:
        _, reg = lib.read_prereg(p)
    except (ValueError, IndexError) as exc:
        return None, str(exc)
    cur = lib.current_hashes(folder)
    bad = [n for n in reg if reg[n] != cur[n]]
    return (reg, None) if not bad else (None, "changed after registration: " + ", ".join(bad))


def register(folder: Path = HERE) -> Path:
    p = folder / "PREREG.txt"
    if p.exists():
        sys.exit("PREREG.txt already exists; the plan is registered once.")
    if any((folder / n).exists() for n in ("responses.jsonl", "attempts.jsonl", "spend.jsonl", "smoke.jsonl")):
        sys.exit("data files already exist; registration must come before any request.")
    utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    p.write_text(lib.prereg_text(utc, lib.current_hashes(folder)), encoding="utf-8")
    return p


# ------------------------------------------------------------------ transports
class FakeTransport:
    """No network. Answers from a fixed, skewed list per question; ids and date like a real provider. `faults` is a
    list consumed one per send: None (answer), "" (empty answer), "timeout", 429, 500, 400, 401, "refusal",
    "nousage", ("leak", secret) (HTTP 500 with the secret in its text and its request_id), ("leakhdr", secret) (an
    answer whose request-id header and date header are the secret), ("billed", usage) (HTTP 500 carrying usage)."""
    ANSWERS = {"color": ["Blue", "blue.", "Teal", "**Green**"], "animal": ["Elephant", "the octopus", "Fox"],
               "fruit": ["Mango", "Kiwi", "Mango!"], "country": ["Japan", "New Zealand", "Peru"],
               "day": ["Thursday", "Wednesday", "Thursday."], "letter": ["Q", "K", "letter M"],
               "city": ["Kyoto", "Lisbon", "Kyoto"], "coin": ["Heads", "Tails", "Heads."]}

    def __init__(self, route: str, faults=None):
        self.route, self.faults, self.calls = route, list(faults or []), 0
        self._lock = threading.Lock()

    def send(self, body: dict):
        with self._lock:
            self.calls += 1
            n = self.calls
            fault = self.faults.pop(0) if self.faults else None
        E = H.HostedError if self.route == "anthropic" else C.CloudError
        qid = next(q for q, (t, _) in S.QUESTIONS.items() if t == body["messages"][0]["content"])
        kind, arg = fault if isinstance(fault, tuple) else (fault, None)
        if kind == "leak":
            raise E(500, f"fake HTTP 500 for key {arg}", request_id=arg)
        if kind == "billed":
            raise E(500, "fake HTTP 500 with usage", usage=arg)
        if fault == "timeout":
            raise E(None, "no answer: TimeoutError", maybe_billed=True)
        if isinstance(fault, int):
            raise E(fault, f"fake HTTP {fault} sk-or-v1-{'a' * 40}", request_id=f"hdr-{n}")
        opts = self.ANSWERS[qid]
        ans = "" if fault == "" else opts[(n * 7 + len(body["model"])) % len(opts)]
        date = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
        if self.route == "anthropic":
            resp = {"id": f"msg_fake_{uuid.uuid4().hex[:12]}", "model": body["model"],
                    "stop_reason": "refusal" if fault == "refusal" else "end_turn",
                    "content": [{"type": "text", "text": ans}], "usage": {"input_tokens": 20, "output_tokens": 3}}
            if fault == "nousage":
                del resp["usage"]
            if kind == "leakhdr":
                return resp, {"request-id": arg, "date": f"Bearer {arg}"}
            return resp, {"request-id": f"req_fake_{n}", "date": date}
        gid = f"gen-fake-{uuid.uuid4().hex[:12]}"
        resp = {"id": gid, "model": body["model"], "provider": "Fake",
                "choices": [{"message": {"content": ans}, "finish_reason": "content_filter" if fault == "refusal" else "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 3, "cost": 0.0}}
        if fault == "nousage":
            del resp["usage"]
        return resp, {"generation-id": gid, "date": date}


def setup_transports() -> dict:
    """Reads the two keys (only here, never printed or written) and returns the real transports."""
    os.environ[H.KEY_ENV] = ANTHROPIC_KEY.read_text().strip()
    SECRETS.add(os.environ[H.KEY_ENV])
    why = C.key_file_ok()
    if why:
        sys.exit("OpenRouter key file: " + why + ". Nothing sent.")
    return {"anthropic": H.AnthropicTransport(), "openrouter": C.OpenRouterTransport()}


def credits_left(transport) -> float | None:
    try:
        d = transport.get(CREDITS_URL).get("data") or {}
        return round((d.get("total_credits") or 0) - (d.get("total_usage") or 0), 4)
    except Exception:                                          # noqa: BLE001
        return None


def balance_reconcile(paths: Paths) -> dict:
    """OpenRouter balance drop (first `before_*` minus last `after_*` record of balance.json) against the OpenRouter
    charges of spend.jsonl (settled at their charge, unsettled at their reservation). A gap above BALANCE_GAP of the
    journal sum is flagged; it is written in DEVIATIONS.md by hand."""
    bal = read_jsonl(paths.balance)
    before = next((b["credits_remaining"] for b in bal if str(b.get("tag", "")).startswith("before_")), None)
    after = next((b["credits_remaining"] for b in reversed(bal) if str(b.get("tag", "")).startswith("after_")), None)
    res, done = {}, {}
    for r in read_jsonl(paths.spend):
        if r.get("ev") == "reserve" and r.get("route") == "openrouter":
            res[r["sid"]] = r["wc"]
        elif r.get("ev") == "settle":
            done[r["sid"]] = r["usd"]
    journal = sum(done.get(sid, wc) for sid, wc in res.items())
    if before is None or after is None:
        return {"journal_usd": journal, "balance_drop_usd": None, "over_gap": None}
    drop = before - after
    gap = abs(drop - journal) / journal if journal > 0 else (0.0 if abs(drop) < 1e-9 else float("inf"))
    return {"journal_usd": round(journal, 6), "balance_drop_usd": round(drop, 6), "gap": gap, "over_gap": gap > S.BALANCE_GAP}


# ------------------------------------------------------------------ main loop
def rebuild_finals(work: list[tuple], paths: Paths, hashes: dict | None, prior: dict, done: set) -> int:
    """Before anything is skipped or sent: every case of `work` with journalled sends and no final record gets its
    final record now if its table (5.1) is finished, or if its model is blocked by a recorded cap (`blocked_by_cap`).
    -> number of records written."""
    n = 0
    for w in work:
        atts = prior.get(w)
        if w in done or not atts or not _counted(atts):
            continue
        finished = next_step(atts)[0] == "final"
        if finished or (blocked(w[0]) and (STATE["stop"] or {}).get("scope") not in ("account", "journal")):
            write_final(w, atts, paths, hashes, cap_blocked=not finished)
            done.add(w)
            n += 1
    return n


def stop_lines(paths: Paths) -> dict:
    """-> {("model", id) | ("route", name) | ("total", "total"): line number of its first stop event in spend.jsonl}"""
    out = {}
    for i, r in numbered_jsonl(paths.spend):
        if r.get("ev") == "stop":
            out.setdefault((r.get("scope"), r.get("key")), i)
    return out


def stop_ref(lines: dict, model: str) -> int | None:
    return lines.get(("model", model)) or lines.get(("route", S.ROUTE[model])) or lines.get(("total", "total"))


def finalize_if_done(work: list[tuple], paths: Paths, hashes: dict | None) -> dict | None:
    """FINAL.json is written when every scheduled case has a final record, or has no send at all and its model is
    blocked by a stop event of spend.jsonl (model ceiling, route cap or total cap). It holds the sha256 of
    responses.jsonl, attempts.jsonl and spend.jsonl as they are now, n_open (always 0 when written), and for each case
    without a final record the reason and the line of the stop event in spend.jsonl."""
    done = {(r["model"], r["q"], r["run"]) for r in read_jsonl(paths.responses)}
    with_sends = {tuple(a["case"]) for a in read_jsonl(paths.attempts) if a.get("case")}
    lines, spend = stop_lines(paths), dict(numbered_jsonl(paths.spend))
    missing = []
    for w in work:
        if w in done:
            continue
        ref = stop_ref(lines, w[0])
        if ref is None or w in with_sends:
            return None
        missing.append({"case": list(w), "stop_line": ref, "reason": spend[ref].get("why")})
    fin = {"finalized_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "n_scheduled": len(work),
           "runs_per_cell": S.N_RUNS, "n_final": len(work) - len(missing), "n_open": 0, "n_blocked": len(missing),
           "missing": missing, "caps": {"models": STATE["capped"], "routes": STATE["capped_route"],
                                        "total": STATE["stop"]},
           "digests": {n: sha256_or_none(paths.dir / n) for n in ("responses.jsonl", "attempts.jsonl", "spend.jsonl")},
           "spent_usd": STATE["spent"], "hashes": hashes}
    atomic_write(paths.final, json.dumps(fin, indent=1, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return fin


def smoke_refusal(paths: Paths) -> str | None:
    """--smoke is refused once FINAL.json exists or spend.jsonl holds any reservation of the full run."""
    if paths.final.exists():
        return "FINAL.json exists"
    if any(r.get("ev") == "reserve" and r.get("case") and r["case"][2] != 0 for r in read_jsonl(paths.spend)):
        return "the full run has already reserved a send"
    return None


def first_send_of(paths: Paths, tag: str) -> bool:
    """True if spend.jsonl holds no reservation of this mode yet (smoke: run 0; full: runs 1..50)."""
    smoke = tag == "smoke"
    return not any(r.get("ev") == "reserve" and r.get("case") and (r["case"][2] == 0) == smoke
                   for r in read_jsonl(paths.spend))


def run(work: list[tuple], transports: dict, paths: Paths, tag: str, hashes: dict | None, threads: int = 4,
        preflight=None) -> dict:
    """Restores the state from the journals, writes the final records the journals already decide, then sends every
    remaining case of an unblocked model, continuing cases from the attempts journal. Resumable. `preflight` (the
    OpenRouter balance check) is called once, just before the first send of this mode; restoring and finalizing do
    not depend on it. A journal that cannot be written stops every worker (exit)."""
    paths.dir.mkdir(parents=True, exist_ok=True)
    lockf = open(paths.lock, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another runner holds the lock in this folder; nothing sent.")
    try:
        return _run(work, transports, paths, tag, hashes, threads, preflight)
    except JournalError as exc:
        sys.exit(f"{exc}; every worker stopped; the tail is left for repair on resume.")
    finally:
        fcntl.flock(lockf, fcntl.LOCK_UN)
        lockf.close()


def _run(work, transports, paths, tag, hashes, threads, preflight) -> dict:
    if tag == "smoke" and smoke_refusal(paths):
        sys.exit(f"--smoke refused: {smoke_refusal(paths)}; nothing sent.")
    out = paths.smoke if tag == "smoke" else paths.responses
    moved = sum(repair_tail(p, paths.broken) for p in (paths.responses, paths.smoke, paths.attempts, paths.spend))
    fresh_state()
    rs = restore(paths)
    done = {(r["model"], r["q"], r["run"]) for r in read_jsonl(out)}
    prior = defaultdict(list)
    for a in read_jsonl(paths.attempts):
        prior[tuple(a["case"])].append(a)
    rs["rebuilt"] = rebuild_finals(work, paths, hashes, prior, done)
    todo = [w for w in work if w not in done]
    print(f"[{tag}] to finish {len(todo)} of {len(work)}; spent so far ${STATE['spent']:.4f} ({rs}; broken tail lines moved: {moved})")
    append(paths.run_log, {"at": now(), "event": "start", "mode": tag, "todo": len(todo), "hashes": hashes, **rs})
    summary = {}
    if preflight and any(not blocked(w[0]) for w in todo) and first_send_of(paths, tag):
        ok = bool(preflight())
        append(paths.run_log, {"at": now(), "event": "balance_check", "ok": ok})
        if not ok:
            print("OpenRouter balance check failed: nothing sent (journals restored, finalization still checked).")
            todo = []
    for m in S.RUN_ORDER:
        cases = [w for w in todo if w[0] == m]
        if not cases or blocked(m):
            continue
        with ThreadPoolExecutor(threads) as ex:
            res = [r for r in ex.map(lambda w: send_case(*w, transports, paths, hashes, prior.get(w)), cases) if r]
        cats = {c: sum(1 for r in res if r["category"] == c) for c in ("parsed", "unparsed", "empty", "error")}
        summary[m] = {"final": len(res), "cases": len(cases), **cats, "blocked": blocked(m)}
        print(f"{m}: {len(res)}/{len(cases)} {cats} ${STATE['by_model'][m]:.4f} (total ${STATE['spent']:.4f})")
        append(paths.run_log, {"at": now(), "event": "model_done", "model": m, **summary[m]})
    if STATE["stop"]:
        append(paths.run_log, {"at": now(), "event": "stopped", "why": STATE["stop"]})
    if tag != "smoke" and finalize_if_done(work, paths, hashes):
        print(f"FINAL.json written: {paths.final}")
    print(f"spent in total ${STATE['spent']:.4f}")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("--estimate", "--dry-run", "--register", "--smoke", "--full"):
        g.add_argument(f, action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="dry-run only: output folder")
    a = ap.parse_args(argv)
    work = smoke_schedule() if a.smoke else schedule()
    wc = sum(reservation(m, build_body(m, S.QUESTIONS[q][0])) for m, q, _ in work)
    print(f"cases {len(work)}, sum of reservations (one send each) ${wc:.2f}, cap ${S.CAP_USD:.2f} "
          f"(OpenRouter {S.ROUTE_CAPS['openrouter']:.2f}, Anthropic {S.ROUTE_CAPS['anthropic']:.2f})")
    if a.estimate:
        return
    if a.register:
        print(f"registered: {register()}")
        return
    if a.dry_run:
        out = a.out or Path(tempfile.mkdtemp(prefix="favourites-dry-"))
        if out.resolve() == HERE:
            sys.exit("dry-run must not write into the experiment folder; use --out elsewhere.")
        RETRY_DELAYS[:] = [0] * len(RETRY_DELAYS)
        fake = {"anthropic": FakeTransport("anthropic"), "openrouter": FakeTransport("openrouter")}
        run(schedule(), fake, Paths(out), "dry-run", lib.current_hashes())
        print(f"dry-run files: {out}  (analyze: python analyze.py --dir {out})")
        return
    if (HERE / "FINAL.json").exists():
        sys.exit("FINAL.json exists: the data set is final; nothing sent.")
    hashes, why = prereg_check()
    if why:
        sys.exit(why + "; nothing sent.")
    paths, tag = Paths(HERE), "smoke" if a.smoke else "full"
    if a.smoke and smoke_refusal(paths):
        sys.exit(f"--smoke refused: {smoke_refusal(paths)}; nothing sent.")
    transports = setup_transports()

    def preflight() -> bool:
        left = credits_left(transports["openrouter"])
        append(paths.balance, {"at": now(), "tag": "before_" + tag, "credits_remaining": left})
        if left is None or left < S.MIN_OPENROUTER_BALANCE:
            print(f"OpenRouter balance {left} is below {S.MIN_OPENROUTER_BALANCE:.2f} (or unreadable).")
            return False
        return True
    run(work, transports, paths, tag, hashes, preflight=preflight)
    append(paths.balance, {"at": now(), "tag": "after_" + tag, "credits_remaining": credits_left(transports["openrouter"])})
    rec = balance_reconcile(paths)
    append(paths.run_log, {"at": now(), "event": "balance_reconcile", **rec})
    print(f"balance check: {rec}" + ("  -> gap above 20%: write it in DEVIATIONS.md" if rec.get("over_gap") else ""))


if __name__ == "__main__":
    main()
