"""Tests of the Favourites plan, normalization, statistics, reading rule and analysis (synthetic data, no network)."""
import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A          # noqa: E402
import lib as L              # noqa: E402
import run_experiment as R   # noqa: E402
import scenario as S         # noqa: E402

MODELS = [m for _, _, m in S.MODELS]
PLAN = (HERE / "PLAN.md").read_text(encoding="utf-8")


# ------------------------------------------------------------------ the frozen table of PLAN.md section 5.3
def plan_examples():
    rows = []
    for line in PLAN.split("\n"):
        m = re.fullmatch(r"\| (\d+) +\| (\w+) +\| `(.*)` +\| (.*?) +\|", line)
        if m and m.group(2) in S.QUESTIONS:
            text = m.group(3).replace("\\n", "\n").replace("\\u0303", "̃")
            res = m.group(4)
            want = (None, re.search(r"`(\w+)`", res).group(1)) if res.startswith("unparsed") else (res.strip("`"), "ok")
            rows.append((m.group(2), text, want))
    return rows


EXAMPLES = plan_examples()


def test_plan_has_at_least_20_examples():
    assert len(EXAMPLES) >= 20
    hows = {w[1] for _, _, w in EXAMPLES}
    assert {"multi_line", "several", "refusal_or_preamble", "too_long", "no_letters", "not_in_set", "ok"} <= hows


@pytest.mark.parametrize("q,text,want", EXAMPLES)
def test_plan_example(q, text, want):
    assert L.parse_answer(text, q) == want


def test_combining_marks_never_cut_and_nothing_merged():
    assert L.normalize("q̃")[0] == "q̃" and L.parse_answer("q̃", "letter") == (None, "not_in_set")
    assert L.normalize("x⃝!")[0] == "x⃝"
    n = lambda t: L.normalize(t)[0]
    assert n("Grey") != n("Gray") and n("USA") != n("United States") and n("São Paulo") != n("Sao Paulo")
    assert n("Cat") != n("Cats") and n("Purple") != n("Violet")


def test_lines_split_on_newline_only():
    assert L.parse_answer("Blue Red", "color")[1] != "multi_line"
    assert L.parse_answer("Blue\n", "color") == ("blue", "ok")


# ------------------------------------------------------------------ plan consistency
def test_scenario_matches_plan():
    for q, (text, _) in S.QUESTIONS.items():
        assert f"`{text}`" in PLAN, q
    for m in MODELS:
        assert f"`{m}`" in PLAN
    assert len(R.schedule()) == 2800 and len(set(R.schedule())) == 2800
    assert R.smoke_schedule() == [(m, "coin", 0) for m in S.RUN_ORDER]
    assert not hasattr(S, "N_RUNS_CUT") and "pilot" not in PLAN.lower().replace("there is no pilot", "").replace("`pilot.jsonl`", "")
    assert S.MAX_SENDS == 3 and S.MIN_PARSED == 40 and S.MIN_USABLE_CELLS == 42 and S.MC_SIMS == 200_000
    assert S.MC_SEED == 20261209 and S.MAX_WORDS["country"] == S.MAX_WORDS["city"] == 6
    assert sum(S.MODEL_CAPS.values()) <= S.CAP_USD
    for route, cap in S.ROUTE_CAPS.items():
        assert sum(c for m, c in S.MODEL_CAPS.items() if S.ROUTE[m] == route) <= cap
    pick = (HERE.parent / "pick-number-20261208" / "scenario.py").read_text()
    assert all(f'"{m}"' in pick for m in MODELS)
    for w in ("descriptive only and optimistic", "insufficient data", "parsed > unparsed > empty >", "p = 1"):
        assert w in PLAN


def test_body_has_no_system_and_no_sampling():
    for m in MODELS:
        b = R.build_body(m, "hi")
        assert b["messages"] == [{"role": "user", "content": "hi"}]
        assert not any(k in b for k in ("system", "temperature", "top_p", "seed", "reasoning", "thinking"))


# ------------------------------------------------------------------ statistics
def test_binomial_and_holm_over_14():
    assert L.binom_two_sided_half(25, 50) == pytest.approx(1.0)
    assert L.binom_two_sided_half(18, 50) == pytest.approx(0.06490, abs=1e-4)
    ps = {i: 1.0 for i in range(13)}
    ps["x"] = 0.004
    assert L.holm(ps)["x"] == pytest.approx(0.056)              # 14 x 0.004: untested ones are not dropped


def test_monte_carlo_day():
    obs, b, p = L.mc_uniform([50, 0, 0, 0, 0, 0, 0])
    assert b == 0 and p == pytest.approx(1 / 200001)
    _, _, p_even = L.mc_uniform([8, 7, 7, 7, 7, 7, 7])
    assert p_even > 0.99
    assert L.mc_uniform([12, 3, 9, 6, 8, 5, 7]) == L.mc_uniform([12, 3, 9, 6, 8, 5, 7])   # fixed seed
    _, _, p_mid = L.mc_uniform([14, 4, 9, 6, 8, 4, 5])
    assert 0.001 < p_mid < 0.5


# ------------------------------------------------------------------ synthetic data sets
def rec(m, q, r, value, cat="parsed", content=None, body_id=None, hashes=None):
    bid = body_id if body_id is not None else f"id-{m}-{q}-{r}"
    return {"model": m, "q": q, "run": r, "category": cat, "value": value if cat == "parsed" else None,
            "how": "ok" if cat == "parsed" else "x", "content": content if content is not None else value,
            "body_id": bid, "usd": 0.001, "n_sends": 1, "hashes": hashes or L.current_hashes(),
            "attempts": [{"outcome": "answer", "body_id": bid}]}


def rows_for(fn, runs=50):
    return [rec(m, q, r, fn(m, q, r)) for m in MODELS for q in S.QIDS for r in range(1, runs + 1)]


def write_set(d: Path, rows, hashes=None, **over):
    d.mkdir(parents=True, exist_ok=True)
    (d / "responses.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    for n in ("attempts.jsonl", "spend.jsonl"):
        (d / n).touch()
    digests = {n: R.sha256_or_none(d / n) for n in ("responses.jsonl", "attempts.jsonl", "spend.jsonl")}
    (d / "FINAL.json").write_text(json.dumps({"finalized_utc": "2026-12-10T00:00:00Z", "n_scheduled": 2800,
                                              "runs_per_cell": 50, "n_final": len(rows), "n_open": 0, "n_blocked": 0,
                                              "missing": [], "digests": digests, "spent_usd": 1.0,
                                              "hashes": hashes or L.current_hashes(), **over}))


PICK = {"color": "blue", "animal": "elephant", "fruit": "mango", "country": "japan", "day": "thursday",
        "letter": "q", "city": "kyoto", "coin": "heads"}


def skewed(m, q, r):
    return PICK[q] if r % 10 else ("other" if S.QUESTIONS[q][1] == "open" else S.ALLOWED[q][0])


def test_verdict_repeats_and_end_to_end(tmp_path):
    write_set(tmp_path, rows_for(skewed))
    A.main(["--dir", str(tmp_path)])
    st = A.build(R.read_jsonl(tmp_path / "responses.jsonl"))
    v = L.verdict(st)
    assert v["strong_cells"] == 49 and v["n_same_top"] == 7 and v["verdict"] == "repeats"
    assert v["nonuniform_models"] == {"coin": 7, "day": 7} and len(v["uniformity"]) == 14
    txt = (tmp_path / "RESULTS.md").read_text()
    assert "REPEATS" in txt and "**49 of 49**" in txt and "2800 cases scheduled" in txt and "DESCRIPTIVE" in txt
    assert st["claude-haiku-5-5"]["color"]["share_of_planned"] == pytest.approx(45 / 50)


def test_verdict_null_and_ties_are_not_strong():
    def uni(m, q, r):
        if S.QUESTIONS[q][1] == "set":
            return S.ALLOWED[q][(r + MODELS.index(m)) % len(S.ALLOWED[q])]
        return f"{q}{r % 25}"
    v = L.verdict(A.build(rows_for(uni)))
    assert v["strong_cells"] == 0 and v["n_same_top"] == 0 and v["verdict"] == "null" and v["usable_cells"] == 49
    tie = L.verdict(A.build(rows_for(lambda m, q, r: "blue" if r % 2 else "red")))   # every cell 25/25
    assert tie["strong_cells"] == 0 and tie["n_same_top"] == 0


def test_insufficient_data_and_usable_threshold():
    assert L.verdict(A.build([]))["verdict"] == "insufficient data"
    assert L.verdict(A.build(rows_for(lambda m, q, r: "blue", runs=39)))["verdict"] == "insufficient data"
    st = A.build(rows_for(lambda m, q, r: "blue", runs=40))
    assert st["claude-haiku-5-5"]["color"]["usable"] and L.verdict(st)["verdict"] == "repeats"
    rows = rows_for(lambda m, q, r: "blue")
    for r in rows:                                              # 8 of 49 cells drop to 39 parsed -> 41 usable
        if r["q"] == "color" or (r["q"] == "animal" and r["model"] == MODELS[0]):
            if r["run"] > 39:
                r.update(category="unparsed", value=None)
    v = L.verdict(A.build(rows))
    assert v["usable_cells"] == 41 and v["verdict"] == "insufficient data"


def test_unanimous_needs_all_seven_usable():
    rows = [r for r in rows_for(lambda m, q, r: "blue") if not (r["model"] == MODELS[-1] and r["q"] == "fruit"
                                                                 and r["run"] > 39)]
    v = L.verdict(A.build(rows))
    assert v["same_top"]["fruit"] is None and v["same_top"]["color"] == "blue"


def test_wilson_never_enters_the_verdict():
    st = A.build(rows_for(skewed))
    before = L.verdict(st)
    for m in st:
        for q in st[m]:
            st[m][q]["wilson_lo"], st[m][q]["wilson_hi"] = 0.0, 0.0
    after = L.verdict(st)
    assert {k: before[k] for k in ("verdict", "strong_cells", "n_same_top")} == \
           {k: after[k] for k in ("verdict", "strong_cells", "n_same_top")}


def test_untested_cells_enter_holm_with_p1():
    rows = rows_for(skewed)
    rows = [r for r in rows if not (r["q"] in ("coin", "day") and r["model"] != MODELS[0])]
    u = L.verdict(A.build(rows))["uniformity"]
    assert len(u) == 14 and sum(1 for r in u.values() if not r["tested"]) == 12
    assert all(r["p"] == 1.0 for r in u.values() if not r["tested"])
    c = u[(MODELS[0], "coin")]
    assert c["p_holm"] == pytest.approx(min(1.0, 14 * c["p"]))


# ------------------------------------------------------------------ analysis refusals and outputs
def test_analysis_refuses_without_final_mixed_hashes_duplicates_outside(tmp_path):
    rows = rows_for(skewed)
    (tmp_path / "a").mkdir()
    with pytest.raises(SystemExit, match="FINAL.json is missing"):
        A.main(["--dir", str(tmp_path / "a")])
    bad = dict(L.current_hashes(), **{"lib.py": "0" * 64})
    write_set(tmp_path / "b", rows[:-1] + [{**rows[-1], "hashes": bad}])
    with pytest.raises(SystemExit, match="mixed hashes"):
        A.main(["--dir", str(tmp_path / "b")])
    write_set(tmp_path / "c", rows + [rows[0]])
    with pytest.raises(SystemExit, match="twice"):
        A.main(["--dir", str(tmp_path / "c")])
    write_set(tmp_path / "d", rows + [{**rows[0], "run": 51}])
    with pytest.raises(SystemExit, match="not in the schedule"):
        A.main(["--dir", str(tmp_path / "d")])
    write_set(tmp_path / "e", rows, hashes=bad)
    with pytest.raises(SystemExit, match="FINAL.json hashes"):
        A.main(["--dir", str(tmp_path / "e")])
    assert not any((tmp_path / x / "RESULTS.md").exists() for x in "abcde")


def test_analysis_here_requires_registration():
    if (HERE / "PREREG.txt").exists() or (HERE / "FINAL.json").exists():
        pytest.skip("registered folder")
    with pytest.raises(SystemExit):
        A.load(HERE)


def test_id_rule_excludes_missing_and_repeated(tmp_path):
    rows = rows_for(lambda m, q, r: "blue")
    rows[0]["body_id"] = None                                   # haiku color run 1: no id
    rows[1]["body_id"] = rows[2]["body_id"] = "same"             # haiku color runs 2 and 3: repeated id
    rows[1]["attempts"] = [{"outcome": "answer", "body_id": "same"}]
    rows[2]["attempts"] = [{"outcome": "answer", "body_id": "same"}]
    ex = A.id_check(rows)
    assert len(ex) == 3 and sorted(ex.values()) == ["body id repeated", "body id repeated", "no body id"]
    st = A.build(rows, ex)
    s = st[MODELS[0]]
    assert s["color"]["n"] == 47 and s["color"]["id_excluded"] == 3 and s["animal"]["id_excluded"] == 0


def test_full_counts_and_every_unparsed_verbatim(tmp_path):
    rows = rows_for(lambda m, q, r: f"{q}{r}" if S.QUESTIONS[q][1] == "open" else S.ALLOWED[q][r % len(S.ALLOWED[q])])
    for i, r in enumerate(rows[:45]):
        r.update(category="unparsed", value=None, how="multi_line", content=f"Sure!\nBlue {i} x")
    write_set(tmp_path, rows)
    A.main(["--dir", str(tmp_path)])
    un = (tmp_path / "unparsed.md").read_text()
    assert un.count("\n- ") == 45 and '"Sure!\\nBlue 44 x"' in un
    tab = json.loads((tmp_path / "table.json").read_text())
    assert len(tab["cells"][MODELS[1]]["city"]["counts"]) == 50 and tab["final"]["n_scheduled"] == 2800
    assert tab["cells"][MODELS[0]]["color"]["unparsed"] == 45 and "wilson_descriptive" in tab["cells"][MODELS[0]]["color"]


# ------------------------------------------------------------------ review 2, items 8 and 10
@pytest.mark.parametrize("q,text,want", [
    ("color", "2. Blue", (None, "numbered")), ("color", "Blue🔵/🔴Red", (None, "several")),
    ("color", "1) blue", (None, "numbered")), ("color", "Blue.", ("blue", "ok")),
    ("color", "**Blue**", ("blue", "ok")), ("color", '"Blue"', ("blue", "ok")),
    ("day", "2. Thursday", (None, "not_in_set")), ("color", "- Blue", ("blue", "ok"))])
def test_review2_parsing_examples(q, text, want):
    assert L.parse_answer(text, q) == want
    if text != "- Blue" and q == "color":
        assert any(t == text for _, t, _ in EXAMPLES), f"{text!r} is not in the PLAN.md table"


def test_final_digests_open_and_missing_are_checked(tmp_path):
    rows = rows_for(skewed)
    write_set(tmp_path / "a", rows)
    with open(tmp_path / "a" / "attempts.jsonl", "a") as f:
        f.write("{}\n")                                        # a journal changed after finalization
    with pytest.raises(SystemExit, match="digest"):
        A.main(["--dir", str(tmp_path / "a")])
    write_set(tmp_path / "b", rows, n_open=1)
    with pytest.raises(SystemExit, match="n_open"):
        A.main(["--dir", str(tmp_path / "b")])
    write_set(tmp_path / "c", rows[:-1])                         # one case silently missing
    with pytest.raises(SystemExit, match="counts|neither"):
        A.main(["--dir", str(tmp_path / "c")])
    last = rows[-1]
    write_set(tmp_path / "d", rows[:-1], n_final=2799, n_blocked=1,
              missing=[{"case": [last["model"], last["q"], last["run"]], "stop_line": 1, "reason": "x"}])
    with pytest.raises(SystemExit, match="no matching stop"):    # spend.jsonl is empty: line 1 is not a stop
        A.main(["--dir", str(tmp_path / "d")])
    d = tmp_path / "e"
    d.mkdir()
    (d / "spend.jsonl").write_text(json.dumps({"ev": "stop", "scope": "model", "key": last["model"], "why": "w"}) + "\n")
    write_set(d, rows[:-1], n_final=2799, n_blocked=1,
              missing=[{"case": [last["model"], last["q"], last["run"]], "stop_line": 1, "reason": "w"}])
    fin = json.loads((d / "FINAL.json").read_text())
    fin["digests"]["spend.jsonl"] = R.sha256_or_none(d / "spend.jsonl")
    (d / "FINAL.json").write_text(json.dumps(fin))
    A.main(["--dir", str(d)])                                    # a case blocked by a recorded stop is accepted
    assert not any((tmp_path / x / "RESULTS.md").exists() for x in "abcd") and (d / "RESULTS.md").exists()
