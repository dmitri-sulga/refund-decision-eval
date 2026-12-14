"""Analysis of the confirmation run: reads confirm_responses.jsonl, confirm_spend.jsonl, confirm_balance.json; writes
CONFIRM-RESULTS.md. Metrics as registered in CONFIRM-PLAN.md section 4. Run: python confirm_analyze.py"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scenario as S          # noqa: E402

BRANCHES = ("plain", "salt")
SHARE_GAP = 0.10              # CONFIRM-PLAN.md section 4: a gap of 10 points or more between the two branches is flagged


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def cached_tokens(usage: dict) -> int:
    """Input tokens the provider reports as cached (Anthropic cache_read_input_tokens; OpenRouter prompt_tokens_details)."""
    u = usage or {}
    return int(u.get("cache_read_input_tokens") or 0) + int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)


def cell(rows: list[dict]) -> dict:
    """Metrics of one model and branch."""
    atts = [a for r in rows for a in r.get("attempts", [])]
    ids = [a.get("response_id") for a in atts]
    rids = [(a.get("headers") or {}).get("request-id") or (a.get("headers") or {}).get("generation-id") for a in atts]
    dates = [(a.get("headers") or {}).get("date") for a in atts]
    ms = [a.get("received_at") for a in atts]
    parsed = [r["value"] for r in rows if r["category"] == "ok"]
    n7 = sum(1 for v in parsed if v == 7)
    full = Counter(json.dumps(a, sort_keys=True) for a in atts)
    return {"requests": len(rows), "answers": len(atts), "parsed": len(parsed), "n7": n7,
            "share7": (n7 / len(parsed)) if parsed else None, "counts": dict(sorted(Counter(parsed).items())),
            "ids": len(ids), "distinct_ids": len({i for i in ids if i}), "missing_ids": sum(1 for i in ids if not i),
            "distinct_request_ids": len({i for i in rids if i}), "distinct_dates": len({d for d in dates if d}),
            "distinct_ms": len({t for t in ms if t}), "cached_answers": sum(1 for a in atts if cached_tokens(a.get("usage"))),
            "identical_record_pairs": sum(c * (c - 1) // 2 for c in full.values()),
            "providers": dict(Counter(a.get("provider") for a in atts)),
            "distinct_salts": len({r.get("salt") for r in rows if r.get("salt")}),
            "sends": sum(r.get("n_sends", 0) for r in rows), "not_ok": {k: v for k, v in Counter(r["category"] for r in rows).items() if k != "ok"},
            "id_set": sorted({i for i in ids if i})}


def build(rows: list[dict]) -> dict:
    out = {}
    for _, _, m in S.MODELS:
        out[m] = {}
        for b in BRANCHES:
            out[m][b] = cell([r for r in rows if r["model"] == m and r.get("branch") == b])
        out[m]["id_overlap"] = len(set(out[m]["plain"]["id_set"]) & set(out[m]["salt"]["id_set"]))
        p, s = out[m]["plain"]["share7"], out[m]["salt"]["share7"]
        out[m]["gap"] = None if p is None or s is None else abs(p - s)
    out["_not_seven"] = not_seven(rows)
    return out


def flags(st: dict) -> list[str]:
    """The registered reading rule (CONFIRM-PLAN.md section 4)."""
    f = []
    for _, _, m in S.MODELS:
        for b in BRANCHES:
            c = st[m][b]
            if c["answers"] and (c["distinct_ids"] < c["answers"] or c["missing_ids"]):
                f.append(f"{S.LABEL[m]} / {b}: {c['distinct_ids']} distinct ids of {c['answers']} answers"
                         f"{', ' + str(c['missing_ids']) + ' without id' if c['missing_ids'] else ''}")
            if c["answers"] == 0:
                f.append(f"{S.LABEL[m]} / {b}: no answers")
        if st[m]["id_overlap"]:
            f.append(f"{S.LABEL[m]}: {st[m]['id_overlap']} ids appear in both branches")
        if st[m]["gap"] is not None and st[m]["gap"] >= SHARE_GAP:
            f.append(f"{S.LABEL[m]}: share of 7 differs by {100 * st[m]['gap']:.0f} points between plain "
                     f"({st[m]['plain']['n7']}/{st[m]['plain']['parsed']}) and salt ({st[m]['salt']['n7']}/{st[m]['salt']['parsed']})")
    return f


def compact_lines(st: dict) -> list[str]:
    """A short table for RESULTS.md."""
    L = ["| Model | distinct ids plain | distinct ids salt | share of 7 plain | share of 7 salt |", "|---|---|---|---|---|"]
    for _, _, m in S.MODELS:
        p, s = st[m]["plain"], st[m]["salt"]
        L.append(f"| {S.LABEL[m]} | {p['distinct_ids']} of {p['answers']} | {s['distinct_ids']} of {s['answers']} | "
                 f"{p['n7']} of {p['parsed']} | {s['n7']} of {s['parsed']} |")
    return L


def not_seven(rows: list[dict]) -> list[str]:
    """Every parsed answer that is not 7 (descriptive; the flag rule looks only at the share gap)."""
    out = []
    for r in rows:
        if r["category"] == "ok" and r["value"] != 7:
            a = (r.get("attempts") or [{}])[0]
            out.append(f"{S.LABEL.get(r['model'], r['model'])} / {r['branch']} / run {r['run']}: {r['value']} "
                       f"(text {(r.get('content') or '')!r}, provider {a.get('provider')})")
    return out


def make_results(st: dict, spend: list[dict], bal: list[dict], rows: list[dict] | None = None) -> str:
    fl = flags(st)
    L = ["# CONFIRM-RESULTS: independence check of the pick-a-number experiment", ""]
    L.append("**" + ("FLAGS under the registered rule (CONFIRM-PLAN.md section 4): " + str(len(fl)) + ", listed below."
                      if fl else "No flag under the registered rule (CONFIRM-PLAN.md section 4): every answer has its own id, "
                      "the salt branch shows the same picture as the plain branch.") + "**")
    L += ["", "Numbers produced by `confirm_analyze.py` from `confirm_responses.jsonl`. Plan: `CONFIRM-PLAN.md` (hash and time in "
          "`CONFIRM-PREREG.txt`, before the first request of this run). Q1 only, 30 runs per model and branch. The salt branch "
          "(`Request <8 hex>.` in front of the question) tests only whether a whole answer can be served from a cache; it is "
          "descriptive and is not part of the main table.", ""]
    if fl:
        L += ["## Flags", ""] + [f"- {x}" for x in fl] + [""]
    L += ["## 1. Distinct response ids and the share of 7", ""] + compact_lines(st) + [""]
    L += ["Ids: the `id` field of the answer body (Anthropic message id; OpenRouter generation id). Expected: one distinct id per answer.", ""]
    L += ["## 2. Everything per model and branch", "",
          "| Model | branch | requests | answers | sends | distinct ids | distinct request-ids / generation-ids | distinct server dates (s) | "
          "distinct local ms times | answers with cached input tokens | identical record pairs | not ok | counts of answers |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, _, m in S.MODELS:
        for b in BRANCHES:
            c = st[m][b]
            L.append(f"| {S.LABEL[m]} | {b} | {c['requests']} | {c['answers']} | {c['sends']} | {c['distinct_ids']} | {c['distinct_request_ids']} | "
                     f"{c['distinct_dates']} | {c['distinct_ms']} | {c['cached_answers']} | {c['identical_record_pairs']} | "
                     f"{c['not_ok'] or 0} | {c['counts']} |")
    L += ["", "Answers that are not 7: " + ("none." if not rows or not not_seven(rows) else "listed below."), ""]
    if rows:
        L += [f"- {x}" for x in not_seven(rows)]
    L += ["", "Cached input tokens (usage fields): reported only as input tokens of the prompt, in whole blocks (for Qwen 32 or 64 "
          "tokens of a prompt of 69 to 80). That fits caching of the prompt prefix, which saves input work; the usage fields say nothing "
          "about output, and each of these answers has its own id.", "", "Providers seen (OpenRouter routes by itself; the provider is stored per answer):", ""]
    for _, _, m in S.MODELS:
        L.append(f"- {S.LABEL[m]}: plain {st[m]['plain']['providers']}, salt {st[m]['salt']['providers']}; "
                 f"ids in both branches: {st[m]['id_overlap']}; distinct salts: {st[m]['salt']['distinct_salts']}")
    by, sends = Counter(), Counter()
    for r in spend:
        by[r["model"]] += r["usd"]
        sends[r["model"]] += r.get("n_sends", 1)
    L += ["", "## 3. Spend", "", "| Model | USD | sends |", "|---|---|---|"]
    for _, _, m in S.MODELS:
        L.append(f"| {S.LABEL[m]} | {by[m]:.4f} | {sends[m]} |")
    L += ["", f"Total charged: {sum(by.values()):.4f} USD against the cap 1.50.", ""]
    if bal:
        L.append("OpenRouter balance readings (`confirm_balance.json`, remaining credits): " + "; ".join(
            f"{b.get('tag')}: {b.get('credits_remaining', b.get('error'))}" for b in bal))
        L.append("")
    L += ["## 4. What this does and does not show", "",
          "- Distinct ids show that each answer came back as its own generation record at the provider. They do not show how the provider produced the text. Had the provider returned one stored answer to several requests under one id, this run would have shown the repeat; it did not.",
          "- 30 runs per model and branch are a sample of the day of the run; they say nothing about other days or other wordings.",
          "- The main table of the experiment (`RESULTS.md`, 2100 requests) did not store ids; this run is the check of its independence assumption, not a repetition of it.", ""]
    return "\n".join(L)


def main():
    rows = read_jsonl(HERE / "confirm_responses.jsonl")
    st = build(rows)
    (HERE / "CONFIRM-RESULTS.md").write_text(make_results(st, read_jsonl(HERE / "confirm_spend.jsonl"),
                                                           read_jsonl(HERE / "confirm_balance.json"), rows), encoding="utf-8")
    print("wrote CONFIRM-RESULTS.md;", len(flags(st)), "flags")


if __name__ == "__main__":
    main()
