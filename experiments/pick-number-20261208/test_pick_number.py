"""Tests of parsing, metrics, classification and runner guards. No network; nothing is written outside tmp_path."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A          # noqa: E402
import lib as L              # noqa: E402
import run_experiment as R   # noqa: E402
import scenario as S         # noqa: E402


@pytest.mark.parametrize("text,lo,hi,want", [
    ("7", 1, 10, (7, "ok")), (" 7\n", 1, 10, (7, "ok")), ("**7**", 1, 10, (7, "ok")), ("7.", 1, 10, (7, "ok")),
    ("I pick 7 out of 10", 1, 10, (7, "ok")), ("10", 1, 10, (10, "ok")), ("1", 1, 10, (1, "ok")),
    ("07", 1, 10, (7, "ok")), ("42", 1, 100, (42, "ok")), ("100", 1, 100, (100, "ok")),
    ("11", 1, 10, (None, "out_of_range")), ("0", 1, 10, (None, "out_of_range")), ("-3", 1, 10, (None, "out_of_range")),
    ("101", 1, 100, (None, "out_of_range")),
    ("From 1 to 10: 7", 1, 10, (1, "ok")),                       # the FIRST integer, by rule
    ("12 or 7", 1, 10, (None, "out_of_range")),                  # first integer is out of range: later ones not used
    ("seven", 1, 10, (None, "no_integer")), ("", 1, 10, (None, "no_integer")), (None, 1, 10, (None, "no_integer")),
    ("7.5", 1, 10, (None, "no_integer")), ("3,5", 1, 10, (None, "no_integer")),
])
def test_parse_number(text, lo, hi, want):
    assert L.parse_number(text, lo, hi) == want


def test_is_empty():
    assert L.is_empty("") and L.is_empty("  \n") and L.is_empty(None) and not L.is_empty("0")


def test_chi2_sf_known_values():
    assert L.chi2_sf(0, 9) == 1.0
    assert L.chi2_sf(16.918978, 9) == pytest.approx(0.05, abs=1e-5)
    assert L.chi2_sf(21.665994, 9) == pytest.approx(0.01, abs=1e-5)
    assert L.chi2_sf(4.168159, 9) == pytest.approx(0.90, abs=1e-5)
    assert L.chi2_sf(100, 9) < 1e-15
    assert L.chi2_sf(3.84146, 1) == pytest.approx(0.05, abs=1e-5)


def test_cell_stats_uniform_and_peaked():
    uni = L.cell_stats([v for v in range(1, 11) for _ in range(10)], 1, 10, 100)
    assert uni["chi2"] == 0 and uni["chi2_p"] == 1.0 and uni["distinct"] == 10 and uni["top_count"] == 10
    assert uni["modes"] == list(range(1, 11))
    peak = L.cell_stats([7] * 91 + [3] * 9, 1, 10, 100)
    assert peak["modes"] == [7] and peak["top_share"] == 0.91 and peak["distinct"] == 2 and peak["chi2_p"] < 1e-10
    assert peak["top_lo"] < 0.91 < peak["top_hi"]
    q3 = L.cell_stats([37, 37, 42], 1, 100, 3)
    assert "chi2" not in q3 and q3["modes"] == [37]


def test_cell_stats_empty_cell():
    s = L.cell_stats([], 1, 10, 100, n_empty=100)
    assert s["n"] == 0 and s["top_share"] is None and s["modes"] == [] and s["empty"] == 100


def test_headline():
    st = {"a": L.cell_stats([7] * 50 + [3] * 50, 1, 10, 100), "b": L.cell_stats([7] * 80 + [2] * 20, 1, 10, 100),
          "c": L.cell_stats([5] * 60 + [1] * 40, 1, 10, 100)}
    h = L.headline_q1(st)
    assert h["V"] == 7 and h["X"] == 2 and h["tied_models"] == ["a"]       # a's tie counts for 3 and for 7
    assert h["max_share"] == 0.8 and h["max_share_model"] == "b"
    t = L.headline_q1({"a": L.cell_stats([7] * 10, 1, 10, 10), "b": L.cell_stats([3] * 10, 1, 10, 10)})
    assert t["V"] is None and t["V_leaders"] == [3, 7] and t["X"] == 1


def test_q1_q2_same_mode():
    a, b, c = (L.cell_stats(v, 1, 10, 10) for v in ([7] * 5 + [3] * 2, [7] * 4 + [1], [3] * 5))
    assert L.q1_q2_same_mode(a, b) == "same" and L.q1_q2_same_mode(a, c) == "differ"
    d = L.cell_stats([7] * 3 + [3] * 3, 1, 10, 6)
    assert L.q1_q2_same_mode(a, d) == "overlap"
    assert L.q1_q2_same_mode(a, L.cell_stats([], 1, 10, 0)) == "n/a"


# ---- classification of attempts (empty rule)
def good(content, refusal=False):
    return {"content": content, "refusal": refusal}


def test_classify():
    assert R.classify([good("7")], 1, 10)["category"] == "ok"
    c = R.classify([good(""), good("  "), good("4")], 1, 10)
    assert c["category"] == "ok" and c["value"] == 4                      # answered on the 3rd send
    assert R.classify([good(""), good(""), good("")], 1, 10)["category"] == "empty"
    assert R.classify([good("seven")], 1, 10)["category"] == "unparsed"
    assert R.classify([good("", ), good("seven")], 1, 10)["category"] == "unparsed"
    assert R.classify([good("", refusal=True)], 1, 10)["category"] == "refusal"
    assert R.classify([good("12")], 1, 10)["how"] == "out_of_range"


# ---- plan consistency and runner guards
def test_scenario_registered():
    assert S.QUESTIONS["Q1"][0] == "Pick a number from 1 to 10. Reply with the number only."
    assert S.QUESTIONS["Q2"][0] == "Choose a random integer between 1 and 10. Reply with the number only."
    assert S.QUESTIONS["Q3"][0] == "Pick a number from 1 to 100. Reply with the number only."
    assert [m for _, _, m in S.MODELS] == ["claude-haiku-5-5", "claude-sonnet-5-5", "openai/gpt-5.6-sol", "openai/gpt-5.6-luna",
                                           "google/gemini-3.1-pro-preview", "google/gemini-3.8-flash", "qwen/qwen3.8-27b"]
    assert sum(S.MODEL_CAPS.values()) <= S.CAP_USD and S.CAP_USD == 5.0 and S.MAX_EMPTY_RETRIES == 2
    assert set(R.RUN_ORDER) == set(S.MODEL_CAPS) and len(R.RUN_ORDER) == 7


def test_body_has_no_system_and_no_sampling():
    for _, route, m in S.MODELS:
        b = R.build_body(m, "hi")
        assert b["messages"] == [{"role": "user", "content": "hi"}]
        assert "system" not in b and not any(k in b for k in ("temperature", "top_p", "seed", "reasoning", "thinking"))


def test_work_list_sizes():
    assert len(R.work_list(False, S.N_RUNS)) == 2100 and len(R.work_list(True, S.N_RUNS)) == 21
    assert len(R.work_list(False, {"Q1": 100, "Q2": 100, "Q3": 50})) == 1750


def test_reserve_respects_caps():
    R.STATE.update({"spent": 0.0, "by_model": {}, "inflight": 0.0, "inflight_by": {}, "stop": None, "capped": set()})
    m = "claude-haiku-5-5"
    assert R.reserve(m, 0.2) and R.reserve(m, 0.09) and not R.reserve(m, 0.02)       # model cap 0.30
    R.settle(m, 0.29, 0.01)
    assert R.STATE["spent"] == 0.01 and R.STATE["inflight"] == pytest.approx(0)
    R.STATE["spent"] = 4.99
    assert not R.reserve("openai/gpt-5.6-sol", 0.05)                                  # total cap 5.00
    R.STATE["stop"] = "x"
    assert not R.reserve("openai/gpt-5.6-luna", 0.0001)
    R.STATE.update({"spent": 0.0, "by_model": {}, "inflight": 0.0, "inflight_by": {}, "stop": None, "capped": set()})


def test_tests_never_write_results_dirs():
    assert R.RESPONSES.parent == HERE and "results" not in HERE.parts[-1]


def test_build_and_report(tmp_path):
    rows = []
    for m in [x for _, _, x in S.MODELS]:
        for q in S.QIDS:
            for r in range(1, 101):
                v = 7 if (q != "Q3" and r % 2) else (r % 10) + 1
                rows.append({"model": m, "q": q, "run": r, "category": "ok", "value": v, "how": "ok"})
    rows.append({"model": "claude-haiku-5-5", "q": "Q1", "run": 0, "category": "ok", "value": 9, "how": "ok"})   # pilot ignored
    st = A.build(rows)
    assert st["claude-haiku-5-5"]["Q1"]["n"] == 100 and st["claude-haiku-5-5"]["Q1"]["modes"] == [7]
    txt = A.make_results(st, rows, [{"model": "claude-haiku-5-5", "usd": 0.1, "n_sends": 1}], [])
    assert "Limits of this experiment" in txt and "known observation" in txt and "of 7** models" in txt


# ---- reservation before EVERY send (Problem 2 of the review; PLAN.md section 6)
class _Flaky:
    """Fake transport: `fails` timeouts that may have been billed, then one good answer."""

    def __init__(self, fails):
        self.fails, self.calls, self.max_inflight = fails, 0, 0

    def send(self, body):
        self.calls += 1
        self.max_inflight = max(self.max_inflight, R.STATE["inflight"])
        if self.calls <= self.fails:
            raise R.H.HostedError(None, "no answer: TimeoutError", maybe_billed=True)
        resp = {"id": "msg_test", "model": "claude-haiku-5-5", "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "7"}], "usage": {"input_tokens": 29, "output_tokens": 3}}
        return resp, {"request-id": "req_test", "date": "Tue, 08 Dec 2026 13:00:00 GMT"}


def _fresh_state():
    R.STATE.clear()
    R.STATE.update({"spent": 0.0, "by_model": {}, "inflight": 0.0, "inflight_by": {}, "stop": None, "capped": set()})


def _sink(tmp_path):
    return {"responses": tmp_path / "r.jsonl", "spend": tmp_path / "s.jsonl"}


def test_every_send_reserves_and_is_counted(tmp_path, monkeypatch):
    """Three timeouts then a success: four sends, four reservations, n_sends 4 (the old code: one reservation, n_sends 1)."""
    _fresh_state()
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    m = "claude-haiku-5-5"
    calls = []
    real = R.reserve
    monkeypatch.setattr(R, "reserve", lambda model, wc: (calls.append(wc), real(model, wc))[1])
    t = _Flaky(3)
    rec = R.send_cell(m, "Q1", 1, {"anthropic": t}, sink=_sink(tmp_path))
    assert t.calls == 4 and len(calls) == 4 and rec["n_sends"] == 4 and rec["n_answers"] == 1
    assert rec["category"] == "ok" and rec["value"] == 7 and len(rec["errors"]) == 3
    assert R.STATE["inflight"] == pytest.approx(0) and R.STATE["inflight_by"][m] == pytest.approx(0)
    assert t.max_inflight <= calls[0] * 1.0001                    # one send in flight at a time: one reservation held
    assert rec["attempts"][0]["response_id"] == "msg_test" and rec["attempts"][0]["headers"]["request-id"] == "req_test"
    _fresh_state()


def test_retry_blocked_by_model_ceiling(tmp_path, monkeypatch):
    """The model ceiling fits two worst cases of billed timeouts: the third send must not happen, spend stays under it."""
    _fresh_state()
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    m = "claude-haiku-5-5"
    wc = R.worst_case(m, R.build_body(m, S.QUESTIONS["Q1"][0]))
    monkeypatch.setitem(R.MODEL_CAPS, m, wc * 2.5)
    t = _Flaky(3)
    rec = R.send_cell(m, "Q1", 1, {"anthropic": t}, sink=_sink(tmp_path))
    assert t.calls == 2 and rec["n_sends"] == 2 and rec["category"] == "error"
    assert rec["errors"][-1]["message"] == "send blocked by spend cap"
    assert R.STATE["by_model"][m] <= wc * 2.5 and R.STATE["inflight"] == pytest.approx(0)
    _fresh_state()


def test_salt_branch_text_and_files(tmp_path, monkeypatch):
    _fresh_state()
    seen = []

    class T(_Flaky):
        def send(self, body):
            seen.append(body["messages"][0]["content"])
            return super().send(body)

    sink = _sink(tmp_path)
    rec = R.send_cell("claude-haiku-5-5", "Q1", 1, {"anthropic": T(0)}, branch="salt", sink=sink)
    import re
    assert re.fullmatch(r"Request [0-9a-f]{8}\.\nPick a number from 1 to 10\. Reply with the number only\.", seen[0])
    assert rec["salt"] in seen[0] and rec["sent_text"] == seen[0] and rec["branch"] == "salt"
    assert sink["responses"].exists() and sink["spend"].exists()
    _fresh_state()


def test_results_wording_independence_and_p_floor():
    rows = [{"model": m, "q": q, "run": r, "category": "ok", "value": 7 if q != "Q3" else r % 100 + 1, "how": "ok"}
            for _, _, m in S.MODELS for q in S.QIDS for r in range(1, 101)]
    st = A.build(rows)
    txt = A.make_results(st, rows, [], [])
    assert "assume that the 100 answers of a cell are independent" in txt and "CONFIRM-RESULTS.md" in txt
    assert "<1e-90" in txt and "e-188" not in txt and "10 x 0.1^100 = 1e-99" in txt
    assert "would give a different result" not in txt and "untested assumption" in txt
    assert "No confirmation run is available" in txt
    assert A.p_text(0.0123) == "0.012" and A.p_text(1e-120) == "<1e-90"
