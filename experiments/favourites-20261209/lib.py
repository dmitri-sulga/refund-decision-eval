"""Normalization, parsing, statistics, the reading rule and file hashes of the "Favourites" experiment. No network.
The only files read here are the plan and code files of this folder (for their sha256) and PREREG.txt."""
from __future__ import annotations

import hashlib
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
from judge.metrics import wilson          # noqa: E402  (Wilson interval of the judge, imported, not copied)
import scenario as S                      # noqa: E402

_MARKUP = re.compile(r"[*_`#~]")
_LIST_MARK = re.compile(r"^\s*[-+>•]\s+")       # step 3: a bullet only; a number is never removed
_NUMBERED = re.compile(r"^\d+[.)]")            # open questions: "1. blue", "2) red" -> unparsed `numbered`
_ARTICLE = re.compile(r"^(?:the|a|an)\s+")
_WS = re.compile(r"\s+")


def is_empty(text) -> bool:
    return not isinstance(text, str) or not text.strip()


def _keep(ch: str) -> bool:
    """Letters, digits and combining marks (category M*) are kept at the ends; everything else is cut there."""
    return ch.isalnum() or unicodedata.category(ch).startswith("M")


def _edge_strip(s: str) -> str:
    i, j = 0, len(s)
    while i < j and not _keep(s[i]):
        i += 1
    while j > i and not _keep(s[j - 1]):
        j -= 1
    return s[i:j]


def normalize(text) -> tuple[str, int]:
    """PLAN.md section 5, steps 1-8 -> (normalized text, number of non-empty lines). Only form is changed: case,
    markup, characters at the ends that are neither letters, digits nor combining marks, white space, one leading
    English article. Synonyms, spellings, abbreviations, plurals, languages and diacritics are NOT merged."""
    if is_empty(text):
        return "", 0
    lines = [l for l in text.split("\n") if l.strip()]
    s = unicodedata.normalize("NFC", lines[0]).casefold()
    s = _LIST_MARK.sub("", s)
    s = _MARKUP.sub("", s)
    s = _WS.sub(" ", _edge_strip(s)).strip()
    s = _ARTICLE.sub("", s)
    return _edge_strip(s), len(lines)


def _words(v: str) -> list[str]:
    return [w for w in (_edge_strip(x) for x in v.split(" ")) if w]


def parse_answer(text, qid: str) -> tuple[str | None, str]:
    """-> (value or None, how). how: ok | multi_line | not_in_set | no_letters | numbered | refusal_or_preamble |
    several | too_long (anything but ok is `unparsed`). Empty answers are handled before this (category `empty`)."""
    v, n_lines = normalize(text)
    if n_lines > 1:
        return None, "multi_line"
    if S.QUESTIONS[qid][1] == "set":
        return (v, "ok") if v in S.ALLOWED[qid] else (None, "not_in_set")
    if not any(ch.isalpha() for ch in v):
        return None, "no_letters"
    if _NUMBERED.match(v):
        return None, "numbered"
    words = _words(v)
    if any(w in S.REFUSAL_WORDS for w in words):
        return None, "refusal_or_preamble"
    if any(w in S.SEVERAL_WORDS for w in words) or "/" in v:      # step 5 cut the ends: any / left is between two characters
        return None, "several"
    if len(v.split(" ")) > S.MAX_WORDS[qid]:
        return None, "too_long"
    return v, "ok"


# ------------------------------------------------------------------ hashes (PLAN.md section 8)
def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def current_hashes(folder: Path = HERE) -> dict:
    return {n: sha256_file(Path(folder) / n) for n in ("PLAN.md", *S.CODE_FILES)}


def read_prereg(path: Path) -> tuple[str, dict]:
    """PREREG.txt: line 1 `registered_utc <ISO time ending in Z>`, then one `<64 hex>  <file>` line for PLAN.md and
    each code file, nothing else. -> (time, {file: sha256}). Any other shape raises ValueError."""
    lines = [l for l in Path(path).read_text(encoding="utf-8").split("\n") if l.strip()]
    m = re.fullmatch(r"registered_utc (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z)", lines[0] if lines else "")
    if not m:
        raise ValueError("PREREG.txt: the first line is not `registered_utc <UTC time>Z`")
    out = {}
    for l in lines[1:]:
        mm = re.fullmatch(r"([0-9a-f]{64})  (\S+)", l)
        if not mm or mm.group(2) in out:
            raise ValueError(f"PREREG.txt: bad line {l!r}")
        out[mm.group(2)] = mm.group(1)
    if set(out) != {"PLAN.md", *S.CODE_FILES}:
        raise ValueError("PREREG.txt: the files listed are not exactly PLAN.md and " + ", ".join(S.CODE_FILES))
    return m.group(1), out


def prereg_text(utc: str, hashes: dict) -> str:
    return f"registered_utc {utc}\n" + "".join(f"{hashes[n]}  {n}\n" for n in ("PLAN.md", *S.CODE_FILES))


# ------------------------------------------------------------------ statistics
def binom_two_sided_half(k: int, n: int) -> float:
    """Exact two-sided binomial test against p = 1/2 (symmetric: 2 x the smaller tail, at most 1)."""
    if n == 0:
        return 1.0
    lo = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(lo + 1)) / 2 ** n)


def pearson(counts, k: int) -> float:
    n = sum(counts)
    e = n / k
    return sum((c - e) ** 2 / e for c in counts) if n else 0.0


def mc_uniform(counts: list[int], sims: int = S.MC_SIMS, seed: int = S.MC_SEED) -> tuple[float, int, float]:
    """Monte Carlo test of equal shares, Pearson statistic: `sims` multinomial samples of the same n under equal
    shares (numpy default_rng(seed)); b = samples with statistic >= the observed (1e-9 tolerance);
    p = (b + 1) / (sims + 1). -> (statistic, b, p)"""
    k, n = len(counts), int(sum(counts))
    obs = pearson(counts, k)
    if n == 0:
        return obs, sims, 1.0
    sim = np.random.default_rng(seed).multinomial(n, [1.0 / k] * k, size=sims)
    e = n / k
    stats = ((sim - e) ** 2 / e).sum(axis=1)
    b = int((stats >= obs - 1e-9).sum())
    return obs, b, (b + 1) / (sims + 1)


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values over ALL keys (an untested hypothesis enters with p = 1)."""
    keys = sorted(pvals, key=lambda k: (pvals[k], str(k)))
    m, run, out = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


# ------------------------------------------------------------------ per cell, per question, verdict
def cell_stats(values: list[str], n_planned: int, cats: dict | None = None) -> dict:
    """values: the parsed answers (with valid ids) of one model and one question; n_planned = cases scheduled (50).
    top_share is over PARSED answers; share_of_planned (sensitivity) over all planned cases. Wilson is descriptive."""
    cnt = Counter(values)
    n = len(values)
    top = max(cnt.values()) if cnt else 0
    modes = sorted(v for v, c in cnt.items() if c == top) if cnt else []
    lo_w, hi_w = wilson(top, n) if n else (float("nan"), float("nan"))
    return {"n_planned": n_planned, "n": n, **(cats or {}),
            "counts": dict(sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))),
            "modes": modes, "single_mode": len(modes) == 1, "top_count": top,
            "top_share": (top / n) if n else None, "share_of_planned": top / n_planned if n_planned else None,
            "wilson_lo": lo_w, "wilson_hi": hi_w, "distinct": len(cnt), "usable": n >= S.MIN_PARSED}


def strong(s: dict) -> bool:
    return bool(s and s["usable"] and s["single_mode"] and s["top_share"] >= S.STRONG_SHARE)


def same_top(stats_by_model: dict) -> str | None:
    """The single mode shared by ALL 7 models of the question, else None. Every cell must be usable and have a
    single mode."""
    tops = set()
    for _, _, m in S.MODELS:
        s = stats_by_model.get(m)
        if not s or not s["usable"] or not s["single_mode"]:
            return None
        tops.add(s["modes"][0])
    return tops.pop() if len(tops) == 1 else None


def top_votes(stats_by_model: dict) -> list[tuple[str, int]]:
    """For a question: how many models have each answer among their most frequent answers (ties count for each)."""
    v = Counter()
    for s in stats_by_model.values():
        for a in s["modes"]:
            v[a] += 1
    return sorted(v.items(), key=lambda kv: (-kv[1], kv[0]))


def uniformity(st: dict) -> dict:
    """st: {model: {qid: stats}} -> {(model, qid): result} for exactly 14 hypotheses (7 models x coin, day). A cell
    that is not usable is `not tested` and enters Holm with p = 1."""
    raw = {}
    for _, _, m in S.MODELS:
        for q in S.TESTED:
            s = st.get(m, {}).get(q)
            if not s or not s["usable"]:
                raw[(m, q)] = {"test": "not tested", "p": 1.0, "tested": False}
            elif q == "coin":
                k = s["counts"].get("heads", 0)
                raw[(m, q)] = {"test": "exact binomial, two-sided, p=1/2", "heads": k, "n": s["n"],
                               "p": binom_two_sided_half(k, s["n"]), "tested": True}
            else:
                obs, b, p = mc_uniform([s["counts"].get(v, 0) for v in S.ALLOWED[q]])
                raw[(m, q)] = {"test": f"Monte Carlo, Pearson statistic, {S.MC_SIMS} samples, seed {S.MC_SEED}",
                               "stat": obs, "b": b, "p": p, "tested": True}
    assert len(raw) == 14
    adj = holm({k: v["p"] for k, v in raw.items()})
    for k in raw:
        raw[k]["p_holm"] = adj[k]
    return raw


def verdict(st: dict) -> dict:
    """Registered headline numbers and the reading rule of PLAN.md section 6. Uses counts, modes and shares only:
    the Wilson interval is descriptive and never enters it."""
    cells = [(m, q) for _, _, m in S.MODELS for q in S.HEADLINE_QIDS]
    get = lambda c: st.get(c[0], {}).get(c[1])
    usable = [c for c in cells if get(c) and get(c)["usable"]]
    strong_cells = [c for c in cells if strong(get(c))]
    same = {q: same_top({m: st[m][q] for m in st if q in st[m]}) for q in S.HEADLINE_QIDS}
    n_same = sum(1 for v in same.values() if v is not None)
    u = uniformity(st)
    nonuni = {q: sum(1 for (m, qq), r in u.items() if qq == q and r["p_holm"] < S.ALPHA) for q in S.TESTED}
    a = len(strong_cells)
    if len(usable) < S.MIN_USABLE_CELLS:
        word = "insufficient data"
    elif a >= S.REPEATS_CELLS and n_same >= S.REPEATS_QUESTIONS:
        word = "repeats"
    elif a < S.NULL_CELLS and n_same == 0:
        word = "null"
    else:
        word = "mixed"
    return {"cells_total": len(cells), "usable_cells": len(usable), "not_usable": [c for c in cells if c not in usable],
            "strong_cells": a, "same_top": same, "n_same_top": n_same, "uniformity": u, "nonuniform_models": nonuni,
            "verdict": word}
