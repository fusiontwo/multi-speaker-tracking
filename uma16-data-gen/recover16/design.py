"""Per-night A/B design (deck slides 15-28), derived only from the source's own speech segments.

Slots follow the deck's colour code for each night: the target slot(s) get the rule's top candidates, the
"key interferer / reference" slots the participants that overlap most with the first target, standby slots
stay empty in A, and everyone else is spread over the remaining slots by a per-night seeded permutation
(daily software remap, slide 7). B changes exactly one thing:
  rule               target candidates                          B
  none               least speech                               = A (repeatability)
  sparse             least speech                               first target, whole content
  short_utterances   most 0.3-1 s utterances                    only those utterances
  returns            most returns after >= 120 s of silence     3 s from every return
  dominance_change   new, old leader at the first lasting       new leader while leading
                     change of 5-min speech leader
  overlap            least speech                               only where they overlap someone
  overlap_alternate  two least speech                           alternately over their overlap events
  intermittent       below-median speech in most 5-min blocks   whole content
  reroute            most speech                                the key interferer plays from the standby slot
  move               longest mid-meeting silence                from that silence on it plays from the standby slot
A sparse target must still have >= 20 s of words. On a holdout night the targets must be speakers not heard
on any earlier night (slide 28).
"""
import zlib

import numpy as np

MUTE, FOREVER, MIN_WORDS_S = -120.0, 1e6, 20.0
SLOTS = [f"S{k:02d}" for k in range(1, 11)]


def lex(p):
    return [(a, b) for a, b, x in p["segments_s"] if x]


def speech(p):
    return sum(b - a for a, b in lex(p))


def union(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def intersect(x, y):
    return [[max(a, c), min(b, d)] for a, b in x for c, d in y if min(b, d) > max(a, c)]


def returns(p, gap=120.0):
    out, end = [], None
    for a, b in sorted(lex(p)):
        if end is not None and a - end >= gap:
            out.append(a)
        end = b if end is None else max(end, b)
    return out


def silence(p, L):
    """Longest gap between one's utterances centred in the middle half of the content."""
    s = union(lex(p))
    return max(((b, c) for (_, b), (c, _) in zip(s, s[1:]) if L / 4 <= (b + c) / 2 <= 3 * L / 4),
               key=lambda g: g[1] - g[0], default=(0.0, 0.0))


def plan(night, prog, seen=()):
    P = {p["id"]: p for p in prog["participants"]}
    L, g, rule = prog["content_len_s"], night.get("gain_db", 0.0), night["rule"]
    overlap = {i: intersect(union(lex(P[i])), union([s for j in P if j != i for s in lex(P[j])])) for i in P}
    by = lambda key: sorted(P, key=key)  # noqa: E731
    short = {i: [(a, b) for a, b in lex(P[i]) if 0.3 <= b - a <= 1.0] for i in P}
    span, extra = None, {}
    if rule == "short_utterances":
        cands = by(lambda i: -len(short[i]))
        span = lambda i: short[i]  # noqa: E731
    elif rule == "returns":
        cands = by(lambda i: -len(returns(P[i])))
        span = lambda i: [(a, a + 3.0) for a in returns(P[i])]  # noqa: E731
    elif rule == "dominance_change":
        lead = [max(P, key=lambda i: sum(max(0, min(b, t + 300) - max(a, t)) for a, b in lex(P[i]))) for t in range(0, int(L), 300)]
        k = next((k for k in range(2, len(lead) - 1) if lead[k - 2] == lead[k - 1] != lead[k] == lead[k + 1]), None)
        if k is None:
            raise ValueError("no lasting change of the leading speaker")
        end = next((j for j in range(k, len(lead)) if lead[j] != lead[k]), len(lead))
        cands = [lead[k], lead[k - 1]] + [i for i in by(lambda i: -speech(P[i])) if i not in lead[k - 1:k + 1]]
        span = lambda i: [(300.0 * k, min(L, 300.0 * end))]  # noqa: E731
    elif rule == "intermittent":
        med = np.median([speech(P[i]) for i in P])
        cands = by(lambda i: (speech(P[i]) > med, -len({int(a // 300) for a, _ in lex(P[i])}), speech(P[i])))
    elif rule == "reroute":
        cands = by(lambda i: -speech(P[i]))
    elif rule == "move":
        cands = by(lambda i: -np.diff(silence(P[i], L))[0])
    else:  # none, sparse, overlap, overlap_alternate
        cands = [i for i in by(lambda i: speech(P[i])) if speech(P[i]) >= MIN_WORDS_S]
        span = (lambda i: overlap[i]) if rule.startswith("overlap") else None  # noqa: E731

    if night.get("holdout"):
        cands = [i for i in cands if i not in seen]
    ts, refs, standby = night["targets"], night.get("refs", []), night.get("standby", [])
    target = cands[:len(ts)]
    key = sorted((i for i in P if i not in target), key=lambda i: -sum(b - a for a, b in intersect(overlap[target[0]], union(lex(P[i])))))
    key = key[:len(refs)]
    rest = [i for i in np.random.default_rng(zlib.crc32(f"night{night['night']}".encode())).permutation(sorted(P))
            if i not in target + key]
    free = [s for s in SLOTS if s not in ts + refs + standby]
    a = dict(zip(ts, target)) | dict(zip(refs, key)) | dict(zip(free, rest))
    if len(a) != len(P):
        raise ValueError(f"{len(P)} participants do not fit the free slots")
    b, gains = dict(a), []
    if rule in ("sparse", "intermittent"):
        gains = [{"slot": ts[0], "gain_db": g, "spans_s": [[0.0, L]]}]
    elif rule == "overlap_alternate":
        ev = sorted((x, y, s) for s, i in zip(ts[:2], target) for x, y in overlap[i])
        alt = [e for n, e in enumerate(ev) if n == 0 or e[2] != ev[n - 1][2]]
        gains = [{"slot": s, "gain_db": g, "spans_s": [[x, y] for x, y, q in alt if q == s]} for s in ts[:2]]
    elif span:
        gains = [{"slot": ts[0], "gain_db": g, "spans_s": [list(s) for s in span(target[0])]}]
    elif rule == "reroute":
        b[standby[0]] = b.pop(refs[0])
    elif rule == "move":
        t = sum(silence(P[target[0]], L)) / 2
        b[standby[0]] = target[0]
        gains = [{"slot": ts[0], "gain_db": MUTE, "spans_s": [[t, FOREVER]]},  # incl. its end sync sweep
                 {"slot": standby[0], "gain_db": MUTE, "spans_s": [[-FOREVER, t]]}]  # incl. its start sync sweep
        extra = {"move_at_s": round(t, 2)}
    if any(not x["spans_s"] for x in gains):
        raise ValueError(f"rule {rule} found no events")
    return {"night": night["night"], "rule": rule, "targets": dict(zip(ts, target)), "refs": dict(zip(refs, key)),
            "A": {"slots": dict(sorted(a.items())), "gains": []}, "B": {"slots": dict(sorted(b.items())), "gains": gains},
            "B_changed_s": {x["slot"]: round(sum(min(y, L) - max(x0, 0) for x0, y in x["spans_s"]), 1) for x in gains}, **extra}
