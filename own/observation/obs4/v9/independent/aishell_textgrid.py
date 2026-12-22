"""Continuous-time overlap rates for three reference conventions. Diagnostic only."""

from aishell import Path, D, csv, json, dump, Counter, re, OUT
import statistics


def summarize(events, end):
    timeline = Counter()
    for a, b in events:
        timeline[D(a)] += 1
        timeline[D(b)] -= 1
    n = 0
    lengths = Counter()
    prev = D(0)
    for t in sorted(timeline):
        lengths[n] += t - prev
        prev = t
        n += timeline[t]
    speech = sum(k * v for k, v in lengths.items())
    ov = sum(v for k, v in lengths.items() if k >= 2)
    ovs = sum(k * v for k, v in lengths.items() if k >= 2)
    return dict(
        wall=float(end),
        ref=float(speech),
        ov=float(ov),
        ovs=float(ovs),
        ov_wall_pct=float(100 * ov / end),
        ovs_ref_pct=float(100 * ovs / speech),
    )


def main():
    rows = []
    for line in Path("data/splits/real_test.jsonl").read_text().splitlines():
        r = json.loads(line)
        ref = Path(r["annot"])
        rttm = []
        for l in ref.read_text().splitlines():
            if not l.strip():
                continue
            _, _, _, a, t, *_ = l.split()
            rttm.append((D(a), D(a) + D(t)))
        all_tiers = []
        lex = []
        for line in ref.with_suffix(".TextGrid").read_text().splitlines():
            if "=" not in line:
                continue
            k, v = map(str.strip, line.split("=", 1))
            if k == "xmin":
                a = D(v)
            if k == "xmax":
                b = D(v)
            if k == "text" and v.strip('"').strip():
                all_tiers.append((a, b))
                if re.sub(r"<[^>]+>", "", v.strip('"')).strip():
                    lex.append((a, b))
        for source, items in [("rttm", rttm), ("all", all_tiers), ("lex", lex)]:
            rows.append(
                dict(
                    recording=r["id"],
                    source=source,
                    events=len(items),
                    **summarize(items, b),
                )
            )
    dump("aishell_textgrid.csv", rows)
    for source in ("rttm", "all", "lex"):
        print(
            source,
            {
                k: (statistics.mean if k.endswith("_pct") else sum)(
                    v[k] for v in rows if v["source"] == source
                )
                for k in list(rows[0])[2:]
            },
        )


if __name__ == "__main__":
    main()
