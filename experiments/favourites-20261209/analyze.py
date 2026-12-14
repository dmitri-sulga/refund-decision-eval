"""Analysis of the "Favourites" experiment. Reads FINAL.json and responses.jsonl, checks them, and writes table.json,
RESULTS.md and unparsed.md next to them. Metrics and reading rule exactly as in PLAN.md section 6.
python analyze.py [--dir DIR]          # DIR defaults to this folder (then PREREG.txt is required and checked)
Refuses (exit, nothing written) when: FINAL.json is missing; any hash differs from the registered set (or, for another
folder such as a dry run, from the files as they are now); the sha256 of responses.jsonl, attempts.jsonl or spend.jsonl
differs from the one FINAL.json recorded; n_open is not 0; a case appears twice or is not in the schedule; a scheduled
case has neither a final record nor a `missing` entry that points to a matching stop event of spend.jsonl."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lib                    # noqa: E402
import run_experiment as R    # noqa: E402
import scenario as S          # noqa: E402

CATS = ("parsed", "unparsed", "empty", "error")


class Refused(SystemExit):
    pass


def load(d: Path) -> tuple[dict, list[dict], dict]:
    """-> (FINAL, records, expected hashes) after every check of the docstring above."""
    d = Path(d)
    if not (d / "FINAL.json").exists():
        raise Refused("FINAL.json is missing: the data set is not final; no verdict is computed.")
    if d.resolve() == HERE:
        exp, why = R.prereg_check(HERE)
        if why:
            raise Refused(why)
    else:
        exp = lib.current_hashes(HERE)
    fin = json.loads((d / "FINAL.json").read_text(encoding="utf-8"))
    if fin.get("hashes") != exp:
        raise Refused("FINAL.json hashes differ from the registered plan and code")
    names = ("responses.jsonl", "attempts.jsonl", "spend.jsonl")
    dig = fin.get("digests") or {}
    if set(dig) != set(names) or any(dig[n] != R.sha256_or_none(d / n) for n in names):
        raise Refused("journal digest differs from FINAL.json: " + ", ".join(n for n in names
                      if dig.get(n) != R.sha256_or_none(d / n)))
    if fin.get("n_open") != 0:
        raise Refused(f"FINAL.json n_open is {fin.get('n_open')!r}, not 0")
    try:
        rows = R.read_jsonl(d / "responses.jsonl")
    except ValueError as exc:
        raise Refused(str(exc))
    sched, seen = set(R.schedule()), set()
    for r in rows:
        k = (r.get("model"), r.get("q"), r.get("run"))
        if r.get("hashes") != exp:
            raise Refused(f"mixed hashes: case {k} was written with other plan or code hashes")
        if k not in sched:
            raise Refused(f"case {k} is not in the schedule")
        if k in seen:
            raise Refused(f"case {k} appears twice")
        seen.add(k)
    if fin.get("n_scheduled") != len(sched) or fin.get("runs_per_cell") != S.N_RUNS or fin.get("n_final") != len(rows):
        raise Refused("FINAL.json counts do not match the schedule and the records")
    missing = fin.get("missing")
    if not isinstance(missing, list) or fin.get("n_blocked") != len(missing):
        raise Refused("FINAL.json has no valid list of the cases without a final record")
    spend = dict(R.numbered_jsonl(d / "spend.jsonl"))
    gone = set()
    for e in missing:
        k = tuple(e.get("case") or ())
        st = spend.get(e.get("stop_line")) or {}
        ok = st.get("ev") == "stop" and len(k) == 3 and k[0] in S.ROUTE and (
            (st.get("scope") == "model" and st.get("key") == k[0])
            or (st.get("scope") == "route" and st.get("key") == S.ROUTE[k[0]]) or st.get("scope") == "total")
        if not ok:
            raise Refused(f"case {k} has no final record and no matching stop event in spend.jsonl")
        if k in seen or k in gone or k not in sched:
            raise Refused(f"case {k} is listed as missing but is recorded, repeated or not scheduled")
        gone.add(k)
    if seen | gone != sched:
        raise Refused(f"{len(sched - seen - gone)} scheduled cases have neither a final record nor a recorded stop")
    return fin, rows, exp


def id_check(rows: list[dict]) -> dict:
    """PLAN.md section 4: a record that holds an answer (parsed, unparsed, empty) is used only if its deciding answer
    has a body id that appears exactly once among ALL answers received. -> {key: reason} of the records left out."""
    ids = Counter(a.get("body_id") for r in rows for a in r.get("attempts") or [] if a.get("outcome") == "answer"
                  and a.get("body_id"))
    out = {}
    for r in rows:
        if r["category"] == "error":
            continue
        b = r.get("body_id")
        if not b:
            out[(r["model"], r["q"], r["run"])] = "no body id"
        elif ids[b] > 1:
            out[(r["model"], r["q"], r["run"])] = "body id repeated"
    return out


def build(rows: list[dict], excluded: dict | None = None) -> dict:
    """-> {model: {q: stats}} from the schedule: 50 planned cases per cell."""
    excluded = excluded or {}
    by = {(r["model"], r["q"], r["run"]): r for r in rows}
    st = {}
    for _, _, m in S.MODELS:
        st[m] = {}
        for q in S.QIDS:
            cats, vals = Counter(), []
            for run in range(1, S.N_RUNS + 1):
                r = by.get((m, q, run))
                if r is None:
                    cats["missing"] += 1
                elif (m, q, run) in excluded:
                    cats["id_excluded"] += 1
                else:
                    cats[r["category"]] += 1
                    if r["category"] == "parsed":
                        vals.append(r["value"])
            cs = {c: cats[c] for c in (*CATS, "missing", "id_excluded")}
            st[m][q] = lib.cell_stats(vals, S.N_RUNS, cs)
            st[m][q]["resent"] = sum(1 for run in range(1, S.N_RUNS + 1)
                                     if (by.get((m, q, run)) or {}).get("n_sends", 0) > 1)
    return st


def pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def p_text(r):
    if not r["tested"]:
        return "not tested"
    if "b" in r and r["b"] == 0:
        return f"<= {r['p']:.1e}"
    return f"{r['p']:.2g}"


def cell_line(s):
    if not s["n"]:
        return "no parsed answers"
    tag = "" if s["usable"] else " (not usable)"
    return (f"{' / '.join(s['modes'])} {s['top_count']}/{s['n']} ({pct(s['top_share'])}; of 50: "
            f"{pct(s['share_of_planned'])}; Wilson {100 * s['wilson_lo']:.0f}-{100 * s['wilson_hi']:.0f}%){tag}")


WORD = {"repeats": "REPEATS: the pick-a-number pattern repeats on these questions",
        "null": "NULL RESULT: no strong shared favourite (published as such)",
        "mixed": "MIXED: neither the 'repeats' nor the 'null' rule of the plan holds",
        "insufficient data": "INSUFFICIENT DATA: fewer than 42 of 49 cells are usable; no reading is made"}


def make_results(st: dict, rows: list[dict], fin: dict, excluded: dict) -> str:
    v = lib.verdict(st)
    L = ["# RESULTS: Favourites (exploratory; produced by `analyze.py` from `FINAL.json` and `responses.jsonl`)", ""]
    L += [f"**Registered reading (PLAN.md section 6): {WORD[v['verdict']]}.** Usable cells (>= {S.MIN_PARSED} of "
          f"{S.N_RUNS} parsed): **{v['usable_cells']} of {v['cells_total']}**. Cells with a strong favourite (usable, "
          f"single mode, share >= {pct(S.STRONG_SHARE)}): **{v['strong_cells']} of {v['cells_total']}**. Questions on "
          f"which all 7 models share one single mode: **{v['n_same_top']} of {len(S.HEADLINE_QIDS)}**. The coin is in "
          "section 3 only.", ""]
    L += [f"Data set final at {fin['finalized_utc']}: {fin['n_scheduled']} cases scheduled ({S.N_RUNS} runs per model "
          f"and question), {fin['n_final']} with a final record, {fin['n_blocked']} without one (no send; blocked by a recorded cap), {fin['n_open']} open. Plan and code: "
          "sha256 in `PREREG.txt`, checked in full. Shares are over PARSED answers; 'of 50' is the share of all 50 "
          "planned cases (sensitivity). The Wilson interval is DESCRIPTIVE and optimistic: the mode is chosen from the "
          "same data, so the interval is too narrow; it is not used by the reading rule.", ""]
    L += ["## 1. Most frequent answer per model and question", "", "| Model | " + " | ".join(S.QIDS) + " |",
          "|---|" + "---|" * len(S.QIDS)]
    for _, _, m in S.MODELS:
        L.append(f"| {S.LABEL[m]} | " + " | ".join(cell_line(st[m][q]) for q in S.QIDS) + " |")
    L += ["", "## 2. Across models", "", "| Question | single mode shared by all 7 | modes (models) | distinct answers per model |",
          "|---|---|---|---|"]
    for q in S.QIDS:
        votes = lib.top_votes({m: st[m][q] for _, _, m in S.MODELS})
        shared = "not counted (coin)" if q == "coin" else (v["same_top"].get(q) or "no")
        L.append(f"| {q} | {shared} | " + ", ".join(f"{a} ({k})" for a, k in votes) + " | "
                 + " / ".join(str(st[m][q]["distinct"]) for _, _, m in S.MODELS) + " |")
    if v["not_usable"]:
        L += ["", "Cells not usable (fewer than 40 parsed): " + "; ".join(f"{S.LABEL[m]} / {q}" for m, q in v["not_usable"]) + "."]
    L += ["", "## 3. Coin and day of the week against equal shares (Holm over exactly 14 hypotheses)", "",
          "| Model | coin heads/n | coin p | coin p (Holm) | day Pearson | day p | day p (Holm) |", "|---|---|---|---|---|---|---|"]
    u = v["uniformity"]
    for _, _, m in S.MODELS:
        c, d = u[(m, "coin")], u[(m, "day")]
        hold = lambda r: f"{r['p_holm']:.2g}" if r["tested"] else "not tested (p = 1)"
        coin = f"{c['heads']}/{c['n']}" if c["tested"] else "not tested"
        day = f"{d['stat']:.1f}" if d["tested"] else "not tested"
        L.append(f"| {S.LABEL[m]} | {coin} | {p_text(c)} | {hold(c)} | {day} | {p_text(d)} | {hold(d)} |")
    L += ["", f"Models with Holm-adjusted p < {S.ALPHA}: coin {v['nonuniform_models']['coin']} of 7, day "
          f"{v['nonuniform_models']['day']} of 7. Coin: exact two-sided binomial test, p = 1/2. Day: Monte Carlo test, "
          f"Pearson statistic, {S.MC_SIMS} samples, seed {S.MC_SEED}, p = (b + 1) / ({S.MC_SIMS} + 1). A cell that is "
          "not usable is not tested and enters Holm with p = 1. A small p says the answers are not evenly spread; it "
          "does not say why.", ""]
    L += ["## 4. Every case by category (full answer counts in `table.json`; every unparsed answer in `unparsed.md`)", "",
          "| Model | Q | planned | parsed | unparsed | empty | error | missing | id excluded | resent |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    tot = Counter()
    for _, _, m in S.MODELS:
        for q in S.QIDS:
            s = st[m][q]
            L.append(f"| {S.LABEL[m]} | {q} | {s['n_planned']} | {s['n']} | {s['unparsed']} | {s['empty']} | "
                     f"{s['error']} | {s['missing']} | {s['id_excluded']} | {s['resent']} |")
            for k in ("n_planned", "n", "unparsed", "empty", "error", "missing", "id_excluded"):
                tot[k] += s[k]
    L += ["", f"All: {tot['n_planned']} planned, {tot['n']} parsed, unparsed {tot['unparsed']}, empty {tot['empty']}, "
          f"error {tot['error']}, missing {tot['missing']}, left out for ids {tot['id_excluded']}.", ""]
    why = Counter(excluded.values())
    L += ["## 5. Ids and spend", "",
          f"- Records left out of every metric because the deciding answer has no body id or a repeated one: "
          f"{len(excluded)} ({dict(why) or 'none'}).",
          f"- Charged (analysis cases, from the records): {sum(r.get('usd') or 0 for r in rows):.4f} USD; the whole "
          f"ledger, smoke test included, is `spend.jsonl` ({fin['spent_usd']:.4f} USD at finalization).", ""]
    L += ["## 6. Limits", "",
          "- Language models' \"random\" choices are known to be uneven; this run measures it on seven models on one day.",
          "- One wording per question; other wordings may give other answers. Default sampling settings; no system prompt.",
          "- Normalization changes only form. Synonyms, spellings, abbreviations, plurals and languages count as "
          "different answers. A preamble, several options or a refusal is unparsed (rules and examples: PLAN.md section 5).",
          "- Claude assembled the experiment and two Claude models are among the seven tested.", ""]
    return "\n".join(L)


def unparsed_md(rows: list[dict]) -> str:
    L = ["# Every unparsed answer, verbatim (JSON string literal: newlines shown as \\n)", ""]
    un = sorted((r for r in rows if r["category"] == "unparsed"), key=lambda r: (S.RUN_ORDER.index(r["model"]),
                S.QIDS.index(r["q"]), r["run"]))
    L += [f"- {S.LABEL[r['model']]} | {r['q']} | run {r['run']} | {r['how']} | "
          f"{json.dumps(r.get('content'), ensure_ascii=False)}" for r in un] or ["(none)"]
    return "\n".join(L) + "\n"


def table(st: dict, fin: dict) -> dict:
    keep = ("n_planned", "n", "unparsed", "empty", "error", "missing", "id_excluded", "counts", "modes", "single_mode",
            "top_count", "top_share", "share_of_planned", "distinct", "usable")
    return {"final": {k: fin[k] for k in ("finalized_utc", "n_scheduled", "runs_per_cell", "n_final", "n_open",
                                          "n_blocked", "digests")},
            "models": {m: S.LABEL[m] for _, _, m in S.MODELS}, "questions": {q: S.QUESTIONS[q][0] for q in S.QIDS},
            "cells": {m: {q: {**{k: st[m][q][k] for k in keep},
                              "wilson_descriptive": [None if x != x else x for x in (st[m][q]["wilson_lo"], st[m][q]["wilson_hi"])]}
                          for q in S.QIDS} for _, _, m in S.MODELS}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=HERE)
    a = ap.parse_args(argv)
    fin, rows, _ = load(a.dir)
    excluded = id_check(rows)
    st = build(rows, excluded)
    (a.dir / "table.json").write_text(json.dumps(table(st, fin), indent=1, ensure_ascii=False), encoding="utf-8")
    (a.dir / "RESULTS.md").write_text(make_results(st, rows, fin, excluded), encoding="utf-8")
    (a.dir / "unparsed.md").write_text(unparsed_md(rows), encoding="utf-8")
    print(f"wrote table.json, RESULTS.md and unparsed.md in {a.dir}")


if __name__ == "__main__":
    main()
