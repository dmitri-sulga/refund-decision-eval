"""Parsing, cost and metrics of the pick-a-number experiment (exploratory). No network here."""
from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from judge.metrics import wilson          # noqa: E402  (Wilson interval of the judge, imported, not copied)

# an integer token: digits that are not part of a longer decimal number ("7.5", "1,5"); a sign is read but the sign
# alone makes the value negative, i.e. out of range
_INT = re.compile(r"(?<![\d.,])(-?\d+)(?![\d]|[.,]\d)")


def parse_number(text, lo: int, hi: int) -> tuple[int | None, str]:
    """-> (value or None, how). The FIRST integer token of the answer; if it is inside lo..hi, that is the value
    ('ok'); if it is outside, 'out_of_range'; if the answer has no integer token (number words, empty), 'no_integer'.
    Anything but 'ok' is 'unparsed' in the tables (counted, not dropped). Later integers are never looked at."""
    if not isinstance(text, str):
        return None, "no_integer"
    m = _INT.search(text)
    if not m:
        return None, "no_integer"
    v = int(m.group(1))
    return (v, "ok") if lo <= v <= hi else (None, "out_of_range")


def is_empty(text) -> bool:
    return not isinstance(text, str) or not text.strip()


def charge(reported, computed: float) -> float:
    r = float(reported) if isinstance(reported, (int, float)) and not isinstance(reported, bool) else 0.0
    return max(r, computed)


# ------------------------------------------------------------------ metrics
def chi2_sf(x: float, df: int) -> float:
    """Upper tail of the chi-square distribution (regularized upper incomplete gamma Q(df/2, x/2)); no scipy."""
    if x <= 0:
        return 1.0
    a, z = df / 2.0, x / 2.0
    if z < a + 1:                                   # series for P, then 1 - P
        term = total = 1.0 / a
        n = a
        for _ in range(1000):
            n += 1
            term *= z / n
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(-z + a * math.log(z) - math.lgamma(a)))
    b = z + 1 - a                                   # continued fraction (Lentz) for Q
    c, d = 1e300, 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return min(1.0, math.exp(-z + a * math.log(z) - math.lgamma(a)) * h)


def cell_stats(values: list[int], lo: int, hi: int, n_requests: int, n_empty=0, n_unparsed=0, n_error=0,
               n_refusal=0) -> dict:
    """values: the parsed numbers of one model and one question. Shares are over PARSED answers (n); empty, unparsed,
    error and refusal are counted next to it over all requests."""
    cnt = Counter(values)
    n = len(values)
    top = max(cnt.values()) if cnt else 0
    modes = sorted(v for v, c in cnt.items() if c == top) if cnt else []
    lo_w, hi_w = wilson(top, n) if n else (float("nan"), float("nan"))
    out = {"n_requests": n_requests, "n": n, "empty": n_empty, "unparsed": n_unparsed, "error": n_error,
           "refusal": n_refusal, "counts": {str(v): cnt[v] for v in sorted(cnt)}, "modes": modes, "top_count": top,
           "top_share": (top / n) if n else None, "top_lo": lo_w, "top_hi": hi_w, "distinct": len(cnt)}
    if hi - lo + 1 == 10 and n:
        e = n / 10.0
        chi = sum((cnt.get(v, 0) - e) ** 2 / e for v in range(lo, hi + 1))
        out.update({"chi2": chi, "chi2_df": 9, "chi2_p": chi2_sf(chi, 9)})
    return out


def headline_q1(stats_by_model: dict) -> dict:
    """Registered numbers. (a) V = the number that is a most-frequent number of the most models on Q1 (a model with
    tied most-frequent numbers counts for each of them, flagged); X = how many of the models. If two numbers tie for
    the most models, both are reported and no single V is claimed. (b) the largest top share on Q1 over models, and
    which model (ties: the first in list order)."""
    votes = Counter()
    tied_models = []
    for m, s in stats_by_model.items():
        if not s["modes"]:
            continue
        for v in s["modes"]:
            votes[v] += 1
        if len(s["modes"]) > 1:
            tied_models.append(m)
    best = max(votes.values()) if votes else 0
    leaders = sorted(v for v, c in votes.items() if c == best) if votes else []
    top_m, top_s = None, -1.0
    for m, s in stats_by_model.items():
        if s["top_share"] is not None and s["top_share"] > top_s:
            top_m, top_s = m, s["top_share"]
    return {"V": leaders[0] if len(leaders) == 1 else None, "V_leaders": leaders, "X": best,
            "n_models": len(stats_by_model), "tied_models": tied_models, "max_share": top_s if top_m else None,
            "max_share_model": top_m}


def q1_q2_same_mode(s1: dict, s2: dict) -> str:
    """'same' if the sets of most-frequent numbers are equal, 'overlap' if they share a number, else 'differ'."""
    a, b = set(s1["modes"]), set(s2["modes"])
    if not a or not b:
        return "n/a"
    return "same" if a == b else ("overlap" if a & b else "differ")
