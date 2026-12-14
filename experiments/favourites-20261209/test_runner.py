"""Tests of the Favourites runner: sends per case, spend, journals, resume, registration, FINAL.json (no network)."""
import json
import shutil
import sys
import threading
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A          # noqa: E402
import lib as L              # noqa: E402
import run_experiment as R   # noqa: E402
import scenario as S         # noqa: E402

HAIKU, QWEN, LUNA = "claude-haiku-5-5", "qwen/qwen3.8-27b", "openai/gpt-5.6-luna"


def fake(**faults):
    return {"anthropic": R.FakeTransport("anthropic", faults.get("anthropic")),
            "openrouter": R.FakeTransport("openrouter", faults.get("openrouter"))}


def evs(p):
    return [r["ev"] for r in R.read_jsonl(p.spend)]


# ------------------------------------------------------------------ the automaton (PLAN.md 5.1)
@pytest.mark.parametrize("faults,cat,sends,delays", [
    (["", "", ""], "empty", 3, []),
    (["timeout", "timeout", "timeout"], "error", 3, [20, 60]),
    ([429, None], "parsed", 2, [20]),
    ([500, "", None], "parsed", 3, [20]),
    (["", 500, 500], "empty", 3, [20]),
    ([400], "error", 1, []),
    (["refusal"], "unparsed", 1, []),
    ([None], "parsed", 1, []),
])
def test_case_automaton(tmp_path, no_network_and_clean_state, faults, cat, sends, delays):
    t = fake(openrouter=faults)
    rec = R.send_case(QWEN, "coin", 1, t, R.Paths(tmp_path), {"h": 1})
    assert rec["category"] == cat and rec["n_sends"] == sends == t["openrouter"].calls
    assert no_network_and_clean_state == delays
    assert len(R.read_jsonl(R.Paths(tmp_path).attempts)) == sends


def test_account_error_stops_and_leaves_case_open(tmp_path):
    p = R.Paths(tmp_path)
    assert R.send_case(QWEN, "coin", 1, fake(openrouter=[401]), p, None) is None
    assert R.STATE["stop"]["scope"] == "account" and not p.responses.exists()
    assert R.send_case(QWEN, "coin", 2, fake(), p, None) is None


def test_error_text_never_written_ids_kept_apart(tmp_path):
    p = R.Paths(tmp_path)
    R.send_case(QWEN, "coin", 1, fake(openrouter=[500, 400]), p, None)
    R.send_case(HAIKU, "coin", 1, fake(), p, None)
    R.send_case(LUNA, "coin", 1, fake(), p, None)
    for f in tmp_path.iterdir():
        assert "sk-or" not in f.read_text() and "fake HTTP" not in f.read_text()
    errs = [a["err"] for a in R.read_jsonl(p.attempts) if a["outcome"] == "error"]
    assert errs == [{"code": "server", "status": 500, "header_id": None}, {"code": "client", "status": 400, "header_id": None}]
    by = {r["model"]: r for r in R.read_jsonl(p.responses)}
    assert by[LUNA]["body_id"].startswith("gen-fake-") and by[LUNA]["header_id"] is None
    assert by[HAIKU]["body_id"].startswith("msg_fake_") and by[HAIKU]["header_id"].startswith("req_fake_")


# ------------------------------------------------------------------ spend
def test_reservation_is_conservative_and_any_doubt_charges_it(tmp_path, monkeypatch):
    p = R.Paths(tmp_path)
    b = R.build_body(QWEN, S.QUESTIONS["coin"][0])
    wc = R.reservation(QWEN, b)
    pi, po = S.OR_PRICES[QWEN]
    assert b["max_tokens"] == S.MAX_TOKENS[QWEN] == 1216
    assert wc == pytest.approx(1.25 * (S.MAX_TOKENS[QWEN] * po + pi * (len(json.dumps(b).encode()) + 2000)))
    R.send_case(QWEN, "coin", 1, fake(openrouter=["nousage"]), p, None)
    R.send_case(QWEN, "coin", 2, fake(openrouter=[400]), p, None)
    monkeypatch.setattr(R, "answer_cost", lambda m, u: 1 / 0)
    R.send_case(QWEN, "coin", 3, fake(), p, None)
    settles = [r for r in R.read_jsonl(p.spend) if r["ev"] == "settle"]
    assert [s["usd"] for s in settles] == [wc, wc, wc] and all(s["unclear"] for s in settles)


def test_overrun_stops_model_and_survives_resume(tmp_path, monkeypatch):
    p = R.Paths(tmp_path)
    monkeypatch.setattr(R, "answer_cost", lambda m, u: 1.0)
    R.send_case(QWEN, "coin", 1, fake(), p, None)
    assert QWEN in R.STATE["capped"] and evs(p)[-1] == "stop"
    assert R.send_case(QWEN, "coin", 2, fake(), p, None) is None
    R.fresh_state()
    R.restore(p)
    assert QWEN in R.STATE["capped"] and R.STATE["by_model"][QWEN] == pytest.approx(1.0)


def test_cap_declared_only_after_open_reservations_settle(tmp_path):
    p = R.Paths(tmp_path)
    s1 = R.reserve(HAIKU, 0.15, p)
    got = []
    th = threading.Thread(target=lambda: got.append(R.reserve(HAIKU, 0.10, p)))
    th.start()
    th.join(0.3)
    assert th.is_alive() and HAIKU not in R.STATE["capped"]     # waits: 0.15 is only reserved
    R.settle(HAIKU, s1, 0.15, 0.01, p)                          # it cost 0.01
    th.join(3)
    assert got and got[0] and HAIKU not in R.STATE["capped"]
    R.fresh_state()
    R.STATE["by_model"][HAIKU] = 0.15
    assert R.reserve(HAIKU, 0.10, p) is None and HAIKU in R.STATE["capped"]
    R.fresh_state()
    R.restore(p)
    assert HAIKU in R.STATE["capped"]                           # the stop event is restored


def test_route_and_total_caps(tmp_path):
    p = R.Paths(tmp_path)
    R.STATE["by_route"]["anthropic"] = 1.95
    assert R.reserve("claude-sonnet-5-5", 0.10, p) is None and "anthropic" in R.STATE["capped_route"]
    R.fresh_state()
    R.STATE["spent"] = 5.99
    assert R.reserve(QWEN, 0.02, p) is None and R.STATE["stop"]["scope"] == "total"


# ------------------------------------------------------------------ journals and resume
def test_attempt_journalled_before_settle(tmp_path, monkeypatch):
    p = R.Paths(tmp_path)
    real, seen = R.settle, []

    def check(model, sid, *a, **k):
        seen.append(any(x["sid"] == sid for x in R.read_jsonl(p.attempts)))
        return real(model, sid, *a, **k)
    monkeypatch.setattr(R, "settle", check)
    R.send_case(QWEN, "coin", 1, fake(openrouter=[""]), p, None)
    assert seen == [True, True]


def test_resume_continues_cases_from_the_journal(tmp_path):
    p = R.Paths(tmp_path)
    work = R.schedule()[:2]                                     # haiku color 1, haiku animal 1
    R.append(p.spend, {"ev": "reserve", "sid": "s1", "model": HAIKU, "route": "anthropic", "wc": 0.001,
                       "case": list(work[0])})
    R.append(p.attempts, {"ev": "attempt", "case": list(work[0]), "k": 1, "sid": "s1", "outcome": "answer",
                          "content": "Teal", "refusal": False, "body_id": "msg_x", "usd": 0.0001})
    R.append(p.spend, {"ev": "reserve", "sid": "s2", "model": HAIKU, "route": "anthropic", "wc": 0.001,
                       "case": list(work[1])})                  # crash while send s2 was out
    t = fake()
    R.run(work, t, p, "full", None)
    by = {(r["model"], r["q"]): r for r in R.read_jsonl(p.responses)}
    assert t["anthropic"].calls == 1                            # only the lost send is retried
    assert by[(HAIKU, "color")]["value"] == "teal" and by[(HAIKU, "color")]["body_id"] == "msg_x"
    assert by[(HAIKU, "animal")]["n_sends"] == 2 and by[(HAIKU, "animal")]["attempts"][0]["outcome"] == "lost"
    assert R.STATE["by_model"][HAIKU] >= 0.002                  # both unsettled reservations charged in full


def test_reader_splits_on_newline_only_and_tail_repair(tmp_path):
    p = R.Paths(tmp_path)
    R.append(p.responses, {"model": HAIKU, "q": "color", "run": 1, "content": "a b\u0085c"})
    assert R.read_jsonl(p.responses)[0]["content"] == "a b\u0085c"
    with open(p.responses, "a") as f:
        f.write('{"model": "claude-haiku-5-5", "q": "fru')
    assert R.repair_tail(p.responses, p.broken) == 1
    assert "fru" in p.broken.read_text() and len(R.read_jsonl(p.responses)) == 1
    assert not list(tmp_path.glob("*.tmp"))
    with open(p.responses, "a") as f:
        f.write("not json\n")                                   # a whole bad line, even the last one: fatal
    with pytest.raises(SystemExit, match="not JSON"):
        R.repair_tail(p.responses, p.broken)


# ------------------------------------------------------------------ registration
def copy_folder(tmp_path):
    d = tmp_path / "exp"
    d.mkdir()
    for n in ("PLAN.md", *S.CODE_FILES):
        shutil.copy(HERE / n, d / n)
    return d


def test_register_and_full_hash_checks(tmp_path):
    d = copy_folder(tmp_path)
    p = R.register(d)
    utc, reg = L.read_prereg(p)
    assert utc.endswith("Z") and reg == L.current_hashes(d) and len(reg) == 5
    assert R.prereg_check(d) == (reg, None)
    with pytest.raises(SystemExit, match="already exists"):
        R.register(d)
    (d / "analyze.py").write_text((d / "analyze.py").read_text() + "\n")
    assert "analyze.py" in R.prereg_check(d)[1]
    p.write_text(p.read_text().replace(reg["lib.py"], reg["lib.py"][:20]))
    assert R.prereg_check(d)[0] is None                         # a prefix of a hash is not a hash
    p.write_text("".join(l + "\n" for l in p.read_text().split("\n")[1:] if l))
    assert "registered_utc" in R.prereg_check(d)[1]


def test_paid_modes_refuse_without_prereg():
    if (HERE / "PREREG.txt").exists():
        pytest.skip("registered")
    for mode in ("--full", "--smoke"):
        with pytest.raises(SystemExit, match="PREREG"):
            R.main([mode])
    assert not (HERE / "PREREG.txt").exists() and not (HERE / "spend.jsonl").exists()


# ------------------------------------------------------------------ smoke, FINAL.json, dry run
def test_smoke_is_separate_and_charged(tmp_path):
    p = R.Paths(tmp_path)
    R.run(R.smoke_schedule(), fake(), p, "smoke", {"h": 1})
    assert len(R.read_jsonl(p.smoke)) == 7 and not p.responses.exists() and not p.final.exists()
    assert evs(p).count("settle") == 7 and R.STATE["spent"] > 0


def test_final_written_when_caps_block_the_rest(tmp_path, monkeypatch):
    p = R.Paths(tmp_path)
    work = [w for w in R.schedule() if w[2] <= 2]               # 112 cases
    monkeypatch.setitem(S.MODEL_CAPS, LUNA, R.reservation(LUNA, R.build_body(LUNA, "x" * 60)) * 3.5)
    monkeypatch.setattr(R, "answer_cost", lambda m, u: R.reservation(m, R.build_body(m, "x" * 60)) * 0.9)
    R.run(work, fake(), p, "full", {"h": 1}, threads=1)
    fin = json.loads(p.final.read_text())
    assert fin["n_open"] == 0 and fin["n_blocked"] > 0 and LUNA in fin["caps"]["models"]
    assert fin["n_final"] + fin["n_blocked"] == 112 and len(fin["missing"]) == fin["n_blocked"]
    spend = dict(R.numbered_jsonl(p.spend))
    assert all(spend[m["stop_line"]]["ev"] == "stop" and m["case"][0] == LUNA for m in fin["missing"])


def test_no_final_after_account_stop(tmp_path):
    p = R.Paths(tmp_path)
    R.run(R.schedule()[:16], fake(anthropic=[None, 401]), p, "full", None, threads=1)
    assert not p.final.exists()


def test_dry_run_end_to_end_and_no_resend(tmp_path):
    R.main(["--dry-run", "--out", str(tmp_path)])
    rows = R.read_jsonl(tmp_path / "responses.jsonl")
    fin = json.loads((tmp_path / "FINAL.json").read_text())
    assert len(rows) == 2800 and fin["n_final"] == 2800 and fin["n_open"] == 0 and fin["hashes"] == L.current_hashes()
    A.main(["--dir", str(tmp_path)])
    assert (tmp_path / "RESULTS.md").read_text().startswith("# RESULTS") and (tmp_path / "unparsed.md").exists()
    t = fake()
    R.run(R.schedule(), t, R.Paths(tmp_path), "full", None)
    assert t["anthropic"].calls + t["openrouter"].calls == 0
    assert not (HERE / "responses.jsonl").exists() or (HERE / "PREREG.txt").exists()


# ------------------------------------------------------------------ review 2 (REVIEW-codex-2.md)
def test_1_max_tokens_small_fixed_and_prices_from_the_table():
    from judge import hosted as H
    for m in S.MAX_TOKENS:
        assert R.build_body(m, "x")["max_tokens"] == S.MAX_TOKENS[m] <= 1216
        assert R.prices(m) == S.PRICES[m]
    assert S.MAX_TOKENS["claude-haiku-5-5"] == S.MAX_TOKENS["claude-sonnet-5-5"] == 16
    for m, mx in S.PICK_MAX_OUTPUT.items():                     # 4 x pick-number maximum, up to a multiple of 64
        assert S.MAX_TOKENS[m] == -(-4 * mx // 64) * 64
    for m, (pi, po) in S.ANTHROPIC_PRICES.items():
        assert (pi * 1e6, po * 1e6) == pytest.approx((H.PRICES[m]["input"], H.PRICES[m]["output"]))
    plan = (HERE / "PLAN.md").read_text()
    for m, n in S.MAX_TOKENS.items():
        assert f"| `{m}` | {n} |" in plan.replace("  ", " ") or f"`{m}` | {n}" in plan, m


def test_1_reserve_counts_spent_open_and_new(tmp_path):
    p = R.Paths(tmp_path)
    R.STATE["by_model"][HAIKU] = 0.05
    assert R.reserve(HAIKU, 0.10, p)                            # 0.05 + 0.10 <= 0.20
    got = []
    th = threading.Thread(target=lambda: got.append(R.reserve(HAIKU, 0.06, p)))
    th.start()
    th.join(0.3)
    assert th.is_alive()                                        # 0.05 + 0.10 open + 0.06 > 0.20: never sent now
    R.halt("test")
    th.join(3)
    assert got == [None]


def test_2_error_with_usage_charges_the_larger(tmp_path):
    p = R.Paths(tmp_path)
    b = R.build_body(QWEN, S.QUESTIONS["coin"][0])
    wc = R.reservation(QWEN, b)
    big = {"prompt_tokens": 10, "completion_tokens": 10_000, "cost": 0.0}
    small = {"prompt_tokens": 10, "completion_tokens": 1, "cost": 0.0}
    R.send_case(QWEN, "coin", 1, fake(openrouter=[("billed", small), 400]), p, None)
    R.send_case(QWEN, "coin", 2, fake(openrouter=[("billed", big), 400]), p, None)
    usd = [a["usd"] for a in R.read_jsonl(p.attempts)]
    assert usd[0] == pytest.approx(wc) and usd[2] == pytest.approx(R.answer_cost(QWEN, big)) and usd[2] > wc
    assert QWEN in R.STATE["capped"]                            # above the reservation: the model stops
    assert "completion_tokens" not in p.attempts.read_text()    # nothing of the error body is written


def _journal(p, model, case, sid, wc, usd=None, att=None):
    R.append(p.spend, {"ev": "reserve", "sid": sid, "model": model, "route": S.ROUTE[model], "wc": wc, "case": list(case)})
    if att:
        R.append(p.attempts, {"ev": "attempt", "case": list(case), "k": 1, "sid": sid, "usd": usd, **att})
    if usd is not None:
        R.append(p.spend, {"ev": "settle", "sid": sid, "model": model, "usd": usd, "unclear": False})


def test_3_4_resume_derives_the_stop_and_rebuilds_finals_first(tmp_path):
    p = R.Paths(tmp_path)
    work = R.schedule()[:3]                                     # haiku color 1, animal 1, fruit 1
    ans = {"outcome": "answer", "content": "Teal", "refusal": False, "body_id": "msg_a"}
    _journal(p, HAIKU, work[0], "s1", 0.001, usd=0.002, att=ans)   # overrun settled, crash before the stop event
    _journal(p, HAIKU, work[1], "s2", 0.001, usd=0.0001,
             att={"outcome": "answer", "content": "", "refusal": False, "body_id": "msg_b"})   # empty: would resend
    t = fake()
    R.run(work, t, p, "full", {"h": 1})
    assert t["anthropic"].calls == 0                            # the stop was derived before any send
    stops = [r for r in R.read_jsonl(p.spend) if r["ev"] == "stop"]
    assert len(stops) == 1 and stops[0]["key"] == HAIKU and stops[0]["derived"]
    by = {r["q"]: r for r in R.read_jsonl(p.responses)}
    assert by["color"]["value"] == "teal" and not by["color"]["blocked_by_cap"]
    assert by["animal"]["category"] == "empty" and by["animal"]["blocked_by_cap"]
    fin = json.loads(p.final.read_text())
    assert fin["n_final"] == 2 and fin["n_open"] == 0 and [m["case"] for m in fin["missing"]] == [list(work[2])]
    R.run(work, t, p, "full", {"h": 1})                         # a second resume adds nothing
    assert len([r for r in R.read_jsonl(p.spend) if r["ev"] == "stop"]) == 1 and len(R.read_jsonl(p.responses)) == 2


def test_5_balance_checked_once_before_the_first_send_and_never_blocks_recovery(tmp_path):
    p = R.Paths(tmp_path)
    calls = []
    work = R.schedule()[:2]
    _journal(p, HAIKU, work[0], "s1", 0.001, usd=0.0001,
             att={"outcome": "answer", "content": "Teal", "refusal": False, "body_id": "msg_a"})
    p.spend.write_text(p.spend.read_text().replace('"case": ["claude-haiku-5-5", "color", 1]',
                                                   '"case": ["claude-haiku-5-5", "color", 0]'))   # not a full-run send
    t = fake()
    R.run(work, t, p, "full", None, preflight=lambda: calls.append(1) or False)
    assert calls == [1] and t["anthropic"].calls == 0
    assert len(R.read_jsonl(p.responses)) == 1                  # the journalled case is final anyway
    assert any(e["event"] == "balance_check" and e["ok"] is False for e in R.read_jsonl(p.run_log))
    R.run(work, t, p, "full", None, preflight=lambda: calls.append(2) or True)
    assert calls == [1, 2] and t["anthropic"].calls == 1
    R.run(R.schedule()[:3], t, p, "full", None, preflight=lambda: calls.append(3) or True)
    assert calls == [1, 2] and t["anthropic"].calls == 2        # sends exist: no second balance check


def test_6_journal_write_error_stops_every_worker(tmp_path, monkeypatch):
    p = R.Paths(tmp_path)
    real = open

    def broken_open(f, mode="r", *a, **k):                      # every write to attempts.jsonl fails
        if Path(f).name == "attempts.jsonl" and "a" in mode:
            raise OSError("disk full")
        return real(f, mode, *a, **k)
    monkeypatch.setattr(R, "open", broken_open, raising=False)
    t = fake()
    with pytest.raises(SystemExit, match="cannot write attempts.jsonl"):
        R.run(R.schedule()[:40], t, p, "full", None, threads=4)
    assert t["anthropic"].calls <= 4 and R.STATE["stop"]["scope"] == "journal"
    assert not p.responses.exists() and not p.final.exists()
    assert evs(p).count("reserve") == t["anthropic"].calls and "settle" not in evs(p)   # left open for resume


def test_7_smoke_refused_after_a_full_reservation_or_final(tmp_path):
    p = R.Paths(tmp_path)
    _journal(p, HAIKU, R.schedule()[0], "s1", 0.001)
    t = fake()
    with pytest.raises(SystemExit, match="smoke refused"):
        R.run(R.smoke_schedule(), t, p, "smoke", None)
    q = R.Paths(tmp_path / "f")
    q.dir.mkdir()
    q.final.write_text("{}")
    with pytest.raises(SystemExit, match="smoke refused"):
        R.run(R.smoke_schedule(), t, q, "smoke", None)
    assert t["anthropic"].calls + t["openrouter"].calls == 0


def test_9_fake_key_never_reaches_a_file(tmp_path, monkeypatch):
    key = "sk-ant-api03-FAKEFAKEFAKE0123456789abcdef"
    plain = "plainsecretvalue0123456789"                       # a loaded key without a known prefix
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    monkeypatch.setattr(R, "SECRETS", {plain})
    p = R.Paths(tmp_path)
    R.send_case(HAIKU, "coin", 1, fake(anthropic=[("leak", key), ("leakhdr", key)]), p, None)
    R.send_case(QWEN, "coin", 1, fake(openrouter=[("leak", plain), ("leak", "sk-or-v1-" + "b" * 40), 400]), p, None)
    R.append(p.run_log, {"note": f"Bearer {plain}"})
    R.finalize_if_done([(HAIKU, "coin", 1), (QWEN, "coin", 1)], p, None)
    files = [f for f in tmp_path.rglob("*") if f.is_file()]
    assert p.final in files and p.attempts in files
    for f in files:
        txt = f.read_text(errors="replace")
        assert key not in txt and plain not in txt and "sk-ant-" not in txt and "sk-or-" not in txt
        assert "Bearer" not in txt and "fake HTTP" not in txt, f.name
    hdr = R.read_jsonl(p.attempts)[1]
    assert hdr["outcome"] == "answer" and hdr["header_id"] == "[redacted]"
    assert all(a["err"]["header_id"] is None for a in R.read_jsonl(p.attempts) if a["outcome"] == "error")
