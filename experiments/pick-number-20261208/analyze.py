"""Analysis of the pick-a-number experiment: reads responses.jsonl, spend.jsonl, balance.json; writes table.json and
RESULTS.md. Metrics exactly as registered in PLAN.md section 6. Run: python analyze.py"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import confirm_analyze as CA  # noqa: E402
import lib                    # noqa: E402
import scenario as S          # noqa: E402

CATS = ("ok", "unparsed", "empty", "refusal", "error")


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def build(rows: list[dict]) -> dict:
    """-> {model: {q: stats}} over analysis rows (run >= 1). Last record of a cell wins (there is only one)."""
    out = {}
    for _, _, m in S.MODELS:
        out[m] = {}
        for q in S.QIDS:
            _, lo, hi = S.QUESTIONS[q]
            rs = {r["run"]: r for r in rows if r["model"] == m and r["q"] == q and r["run"] >= 1}.values()
            vals = [r["value"] for r in rs if r["category"] == "ok"]
            c = Counter(r["category"] for r in rs)
            st = lib.cell_stats(vals, lo, hi, len(list(rs)), c["empty"], c["unparsed"], c["error"], c["refusal"])
            st["resent"] = sum(1 for r in rs if r.get("n_answers", r.get("n_sends", 1)) > 1)
            out[m][q] = st
    return out


def pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def cell_line(s):
    if not s["n"]:
        return "no parsed answers"
    lo, hi = s["top_lo"], s["top_hi"]
    return f"{'/'.join(map(str, s['modes']))} x{s['top_count']} ({pct(s['top_share'])}, {100*lo:.0f}-{100*hi:.0f}%)"


P_FLOOR = 1e-90          # below this the asymptotic chi-square tail is not quoted (see section 3)
INDEP = ("All intervals, shares and p-values below assume that the 100 answers of a cell are independent draws from one "
         "distribution. The main run did not store response ids or server dates, so that assumption is not proven for these "
         "2100 requests; `CONFIRM-RESULTS.md` is the separate check (same setup, ids stored).")


def p_text(p: float) -> str:
    return f"<{P_FLOOR:.0e}" if p < P_FLOOR else f"{p:.2g}"


def make_results(st: dict, rows: list[dict], spend: list[dict], bal: list[dict], confirm: dict | None = None) -> str:
    L = ["# RESULTS: pick a number (exploratory; numbers produced by `analyze.py` from `responses.jsonl`)", ""]
    L += ["Plan: `PLAN.md` (registered before the first request, hash in `PREREG.txt`). Not a result of the judge's task."
          " 95% intervals are Wilson (`judge.metrics.wilson`). Shares are over PARSED answers; empty, unparsed, error and"
          " refusal are counted beside them.", "", INDEP, ""]
    L += ["## 1. Most frequent number, its share and distinct values", ""]
    L += ["| Model | Q1 mode (share, 95% CI) | Q2 mode | Q3 mode | distinct Q1 / Q2 / Q3 | Q1 vs Q2 mode |", "|---|---|---|---|---|---|"]
    for _, _, m in S.MODELS:
        s = st[m]
        L.append(f"| {S.LABEL[m]} | {cell_line(s['Q1'])} | {cell_line(s['Q2'])} | {cell_line(s['Q3'])} | "
                 f"{s['Q1']['distinct']} / {s['Q2']['distinct']} / {s['Q3']['distinct']} | {lib.q1_q2_same_mode(s['Q1'], s['Q2'])} |")
    L += ["", "Distinct = number of different values among the parsed answers (out of at most 100 runs; for Q1 and Q2 at most 10).", ""]
    L += ["## 2. Registered headline numbers (Q1)", ""]
    h = lib.headline_q1({m: st[m]["Q1"] for _, _, m in S.MODELS})
    if h["V"] is not None:
        L.append(f"- (a) The most frequent number on Q1 is **{h['V']}** for **{h['X']} of {h['n_models']}** models.")
    else:
        L.append(f"- (a) No single number leads: numbers {h['V_leaders']} tie, each the most frequent number of {h['X']} of {h['n_models']} models.")
    if h["tied_models"]:
        L.append(f"  Models with tied most-frequent numbers (counted for each tied number): {', '.join(S.LABEL[m] for m in h['tied_models'])}.")
    if h["max_share_model"]:
        L.append(f"- (b) The largest share of one number on Q1 is **{pct(h['max_share'])}**, {S.LABEL[h['max_share_model']]}.")
    L.append("")
    L += ["## 3. Uniformity on Q1 and Q2 (chi-square against 1/10 per number, 9 degrees of freedom)", ""]
    L += ["| Model | Q1 chi2 | Q1 p | Q2 chi2 | Q2 p |", "|---|---|---|---|---|"]
    for _, _, m in S.MODELS:
        a, b = st[m]["Q1"], st[m]["Q2"]
        f = lambda s, k, fmt: ("n/a" if k not in s else format(s[k], fmt))
        pt = lambda s: ("n/a" if "chi2_p" not in s else p_text(s["chi2_p"]))
        L.append(f"| {S.LABEL[m]} | {f(a,'chi2','.1f')} | {pt(a)} | {f(b,'chi2','.1f')} | {pt(b)} |")
    L += ["", "p is not corrected for the 14 tests; with 100 answers per cell a p below 0.001 is what a clearly non-uniform model gives. "
          "The test says the answers are not uniform; it does not say why. It also assumes independent answers (note at the top; section 8)."]
    if any(st[m][q].get("chi2_p", 1) < P_FLOOR for _, _, m in S.MODELS for q in ("Q1", "Q2")):
        L += ["", f"Where p is shown as <{P_FLOOR:.0e}: the chi-square tail is an asymptotic approximation and is not reliable that far "
              "out, so the number it gives is not quoted. For comparison, the exact probability that 100 independent uniform draws "
              "over 10 numbers are all equal is 10 x 0.1^100 = 1e-99. The counts in section 4 are the result; the p-value only "
              "says the cells are far from uniform."]
    L.append("")
    L += ["## 4. Counts per number (Q1 and Q2; Q3 top 5)", ""]
    for _, _, m in S.MODELS:
        L.append(f"**{S.LABEL[m]}**")
        for q in ("Q1", "Q2"):
            c = st[m][q]["counts"]
            L.append(f"- {q}: " + (", ".join(f"{k}:{c.get(str(k), 0)}" for k in range(1, 11))))
        c3 = st[m]["Q3"]["counts"]
        top = sorted(c3.items(), key=lambda kv: (-kv[1], int(kv[0])))[:5]
        L.append("- Q3 top 5: " + (", ".join(f"{k}:{v}" for k, v in top) or "none"))
    L += ["", "The full table (model x question x number -> count) is `table.json`.", ""]
    L += ["## 5. Empty, unparsed, errors, refusals", "",
          "| Model | Q | requests | parsed | empty | unparsed | refusal | error | answered after a resend |", "|---|---|---|---|---|---|---|---|---|"]
    tot = Counter()
    for _, _, m in S.MODELS:
        for q in S.QIDS:
            s = st[m][q]
            L.append(f"| {S.LABEL[m]} | {q} | {s['n_requests']} | {s['n']} | {s['empty']} | {s['unparsed']} | {s['refusal']} | {s['error']} | {s['resent']} |")
            for k in ("n_requests", "n", "empty", "unparsed", "refusal", "error"):
                tot[k] += s[k]
    L += ["", f"All: {tot['n_requests']} requests, {tot['n']} parsed, empty {tot['empty']} ({pct(tot['empty']/max(1,tot['n_requests']))}), "
          f"unparsed {tot['unparsed']} ({pct(tot['unparsed']/max(1,tot['n_requests']))}), refusal {tot['refusal']}, error {tot['error']}.", ""]
    un = [r for r in rows if r["run"] >= 1 and r["category"] == "unparsed"]
    if un:
        L += ["Unparsed answers (first 20, whole text, newlines shown as /):", ""]
        for r in un[:20]:
            L.append(f"- {S.LABEL[r['model']]} {r['q']} run {r['run']} [{r['how']}]: {(r.get('content') or '')[:200].replace(chr(10), ' / ')}")
        L.append("")
    L += ["## 6. Spend", "", "| Model | USD | sends |", "|---|---|---|"]
    by, n_sends = Counter(), Counter()
    for r in spend:
        by[r["model"]] += r["usd"]
        n_sends[r["model"]] += r.get("n_sends", 1)
    for _, _, m in S.MODELS:
        L.append(f"| {S.LABEL[m]} | {by[m]:.4f} | {n_sends[m]} |")
    L += ["", f"Total charged (pilot included): {sum(by.values()):.4f} USD against the cap {S.CAP_USD:.2f}.", ""]
    if bal:
        L.append("Balance readings (`balance.json`): " + "; ".join(f"{b.get('tag')}: {b.get('usage', b.get('credits_remaining', b.get('error')))}" for b in bal))
        L.append("")
    L += ["## 7. Limits of this experiment", "",
          "- This is a known observation (language models' \"random\" numbers are not uniform). The experiment repeats it on seven models on one day; it does not discover it.",
          "- 100 runs per model and question; Wilson intervals are shown; a gap of a few points between two models on Q3 is not a finding. The intervals and p-values assume independent answers, which this run could not verify (no response ids were stored); see section 8.",
          "- One day and one version of each model; the provider behind OpenRouter may differ from run to run (stored per answer). Default temperature, no system prompt, one question per conversation.",
          "- Q1 and Q2 differ in wording; two phrasings are not all phrasings. Q3 is descriptive only.",
          "- Not tested: whether a model offered tools or code would answer differently. None was offered; any statement about what such a request would give is an untested assumption.",
          "- Claude assembled the experiment and two Claude models are among the seven tested.",
          "- Reasoning models were not told to think or not to think; whatever they did by default happened, and the cost depends on it.", ""]
    L += ["## 8. Independence check (confirmation run)", ""]
    if confirm:
        L += ["Q1 again on the same 7 models, 30 runs per model and branch, with response ids stored (`CONFIRM-PLAN.md`, `CONFIRM-RESULTS.md`). "
              "`plain` is the registered Q1 text; `salt` has a random `Request <8 hex>.` line in front (cache check only, descriptive).", ""]
        L += CA.compact_lines(confirm)
        fl = CA.flags(confirm)
        L += ["", "Flags under the registered rule: " + ("none." if not fl else "; ".join(fl) + ".")]
        if confirm.get("_not_seven"):
            L += ["", "Answers that were not 7 (descriptive, below the 10-point rule): " + "; ".join(confirm["_not_seven"]) + "."]
        L += ["", "This checks the setup on the day of the confirmation run. It does not recover the ids of the 2100 requests above.", ""]
    else:
        L += ["No confirmation run is available; the independence of the 2100 answers is unchecked.", ""]
    return "\n".join(L)


def main():
    rows = read_jsonl(HERE / "responses.jsonl")
    st = build(rows)
    table = {"models": {m: S.LABEL[m] for _, _, m in S.MODELS},
             "table": {m: {q: st[m][q]["counts"] for q in S.QIDS} for _, _, m in S.MODELS},
             "other": {m: {q: {k: st[m][q][k] for k in ("n", "empty", "unparsed", "refusal", "error", "distinct")}
                           for q in S.QIDS} for _, _, m in S.MODELS},
             "modes": {m: {q: {"modes": st[m][q]["modes"], "top_count": st[m][q]["top_count"], "top_share": st[m][q]["top_share"],
                               "top_ci": [st[m][q]["top_lo"], st[m][q]["top_hi"]]} for q in S.QIDS} for _, _, m in S.MODELS}}
    (HERE / "table.json").write_text(json.dumps(table, indent=1, ensure_ascii=False), encoding="utf-8")
    crow = read_jsonl(HERE / "confirm_responses.jsonl")
    (HERE / "RESULTS.md").write_text(make_results(st, rows, read_jsonl(HERE / "spend.jsonl"),
                                                   read_jsonl(HERE / "balance.json"),
                                                   CA.build(crow) if crow else None), encoding="utf-8")
    print("wrote table.json and RESULTS.md")


if __name__ == "__main__":
    main()
