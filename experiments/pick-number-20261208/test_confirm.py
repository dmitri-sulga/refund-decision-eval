"""Tests of the confirmation run: work list, registered constants, analysis rule. No network; nothing written outside tmp."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import confirm_analyze as CA   # noqa: E402
import confirm_run as CR       # noqa: E402
import scenario as S           # noqa: E402


def test_work_list_and_caps():
    w = CR.work_list()
    assert len(w) == 420 and len(set(w)) == 420 and {b for _, b, _ in w} == {"plain", "salt"} and CR.Q == "Q1"
    assert CR.CAP_USD == 1.5 and sum(CR.MODEL_CAPS.values()) <= CR.CAP_USD and set(CR.MODEL_CAPS) == set(S.MODEL_CAPS)
    assert all(str(p.name).startswith("confirm_") for p in (CR.RESPONSES, CR.SPEND, CR.RUN_LOG, CR.BALANCE))
    assert S.QUESTIONS["Q1"][0] == "Pick a number from 1 to 10. Reply with the number only."


def _row(m, b, run, value=7, rid=None, usage=None, date="d"):
    a = {"response_id": rid or f"id-{m}-{b}-{run}", "headers": {"request-id": f"r-{m}-{b}-{run}", "date": date + str(run)},
         "received_at": f"t{run}", "usage": usage or {"input_tokens": 29}, "provider": "p"}
    return {"model": m, "branch": b, "run": run, "category": "ok", "value": value, "attempts": [a], "n_sends": 1,
            "salt": f"s{run}" if b == "salt" else None}


def test_no_flag_when_ids_unique_and_shares_equal():
    rows = [_row(m, b, r) for _, _, m in S.MODELS for b in CA.BRANCHES for r in range(1, 31)]
    st = CA.build(rows)
    assert CA.flags(st) == [] and st["claude-haiku-5-5"]["plain"]["distinct_ids"] == 30
    assert "No flag" in CA.make_results(st, [], [])


def test_flags_repeated_id_and_share_gap_and_cache():
    m = "claude-haiku-5-5"
    rows = [_row(x, b, r) for _, _, x in S.MODELS for b in CA.BRANCHES for r in range(1, 31) if x != m]
    rows += [_row(m, "plain", r, rid="same" if r < 3 else None) for r in range(1, 31)]
    rows += [_row(m, "salt", r, value=7 if r > 5 else 3, usage={"cache_read_input_tokens": 10}) for r in range(1, 31)]
    st = CA.build(rows)
    f = CA.flags(st)
    assert any("29 distinct ids of 30" in x for x in f) and any("differs by 17 points" in x for x in f)
    assert st[m]["salt"]["cached_answers"] == 30 and st[m]["plain"]["cached_answers"] == 0
    assert CA.cached_tokens({"prompt_tokens_details": {"cached_tokens": 5}}) == 5
    assert "FLAGS" in CA.make_results(st, [], [])


def test_not_seven_listed():
    rows = [_row("qwen/qwen3.8-27b", "salt", 5, value=1)]
    assert CA.not_seven(rows)[0].startswith("Qwen3.8 27B (open weights) / salt / run 5: 1")
    assert "run 5: 1" in CA.make_results(CA.build(rows), [], [], rows)
