"""Read-only audit of full AISHELL-4 evaluation, from obs4, 1 CPU, no project imports."""

import csv, os, time, re, json, hashlib
from pathlib import Path
from collections import Counter
from decimal import Decimal as D
import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).resolve().parent
RAW = Path("results/raw")
AGG = Path("results/aggregated")


def gethash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dump(p, r):
    with (OUT / p).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(r[0]))
        w.writeheader()
        w.writerows(r)


def annotations(r, n):
    mid = r["id"]
    ref = Path(r["annot"])
    assert gethash(ref) == r["refsha"]
    tiers = sorted(r["spk"])
    assert len(tiers) == len(set(tiers))
    exact = np.zeros((n, len(tiers)), bool)
    fp = np.zeros_like(exact)

    def index(x):
        return max(
            0,
            int((D(x) * 100 + D(".5")).to_integral_value(rounding="ROUND_CEILING")) - 1,
        )

    prev = set()
    count = bad = 0
    for line in ref.read_text().splitlines():
        t = line.split()
        if not t:
            continue
        assert t[:3] == ["SPEAKER", mid, "1"]
        sid = tiers.index(t[7])
        a = D(t[3])
        b = a + D(t[4])
        count += 1
        bad += a < 0 or b > n / 100 or a >= b
        prev.add(t[7])
        exact[index(a) : index(b), sid] = 1
        aa = float(t[3])
        bb = aa + float(t[4])
        fp[max(0, int(np.ceil(100 * aa - 0.5))) : int(np.ceil(100 * bb - 0.5)), sid] = 1
    assert prev == set(tiers)
    words = np.zeros_like(exact)
    alltg = np.zeros_like(exact)
    tags = Counter()
    names = set()
    for line in ref.with_suffix(".TextGrid").read_text().splitlines():
        if "=" not in line:
            continue
        k, v = map(str.strip, line.split("=", 1))
        if k == "name":
            label = v.strip('"')
            names.add(label)
            idx = tiers.index(label)
        elif k == "xmin":
            t = index(v)
        elif k == "xmax":
            end = index(v)
        elif k == "text":
            text = v.strip('"').strip()
            if text:
                alltg[t:end, idx] = 1
                if re.sub(r"<[^>]+>", "", text).strip():
                    words[t:end, idx] = 1
                else:
                    tags[text] += 1
    assert names == set(tiers)
    return (
        exact,
        fp,
        dict(
            segments=count,
            invalid=bad,
            float_change=int((fp ^ exact).sum()),
            all_textgrid_diff=int((alltg ^ exact).sum()),
            no_tag_diff=int((words ^ exact).sum()),
            tag_events=sum(tags.values()),
            alltg_ov=int((alltg.sum(1) > 1).sum()),
            lexical_ov=int((words.sum(1) > 1).sum()),
        ),
        tags,
    )


def align(y, h):
    a, b = linear_sum_assignment(-np.einsum("ij,ik->jk", y, h, dtype=np.int64))
    assert len(a) == y.shape[1]
    target = np.zeros_like(h)
    target[:, b] = y[:, a]
    return target


def evaluate(y, hyps, mid, mode):
    base = hyps["nemotron"]
    target = align(y, base)
    k = y.sum(1)
    b = base.sum(1)
    exact = (base == target).all(1)
    over = k >= 2
    candidate = (k == 2) & (b == 1) & ((base & target).sum(1) == 1)
    for key, h in hyps.items():
        assert not (base & ~h).any() and ((h & ~base).sum(1) <= 1).all()
        r = h.sum(1)
        hit = (align(y, h) & h).sum(1)
        error = np.maximum(k, r) - hit
        rec = (h & ~base & target).sum(1)
        fp = (h & ~base & ~target).sum(1)
        yield dict(
            recording=mid,
            model=key,
            timing=mode,
            ref=int(k.sum()),
            err=int(error.sum()),
            miss=int((k - r).clip(min=0).sum()),
            fa=int((r - k).clip(min=0).sum()),
            conf=int((np.minimum(k, r) - hit).sum()),
            ov_ref=int(k[over].sum()),
            ov_err=int(error[over].sum()),
            missed=int((target & ~base).sum()),
            recover=int(rec.sum()),
            fp=int(fp.sum()),
            exact=int(exact.sum()),
            spoiled=int(fp[exact].sum()),
            damage=int((base & ~h & target).sum()),
            strict=int(candidate.sum()),
            second_id=int(rec[candidate].sum()),
            strict_fp=int(fp[candidate].sum()),
        )


def report(rows, metadata):
    n = 0
    print("metadata", {k: sum(d[k] for d in metadata) for k in list(metadata[0])[2:]})
    for mode in ("float", "tick"):
        for key in ("nemotron", "m5_13", "best_fixed_same_gate", "same_groupB"):
            block = [r for r in rows if r["timing"] == mode and r["model"] == key]
            total = {k: sum(d[k] for d in block) for k in list(block[0])[3:]}

            def rate(a, b="ref"):
                return round(100 * total[a] / total[b], 6)

            print(
                mode,
                key,
                "DER Miss FA Conf OVDER Recovery SetDamage Strict",
                *[rate(k) for k in ["err", "miss", "fa", "conf"]],
                rate("ov_err", "ov_ref"),
                rate("recover", "missed"),
                rate("spoiled", "exact"),
                rate("second_id", "strict"),
            )
    main = AGG / "aishell_full_paired.csv"
    if main.exists():
        lookup = {
            (row["recording"], row["model"]): row for row in csv.DictReader(main.open())
        }
        for row in rows:
            if row["timing"] != "float":
                continue
            control = lookup[row["recording"], row["model"]]
            for k in list(row)[3:-3]:
                assert int(row[k]) == int(control[k]), (
                    row["recording"],
                    row["model"],
                    k,
                    row[k],
                    control[k],
                )
                n += 1
        print("primary comparison", n)


def run():
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    test = Path("data/splits/real_test.jsonl")
    assert any(
        s.split() == [gethash(test), str(test)]
        for s in Path("data/splits/SHA256SUMS").read_text().splitlines()
    )
    records = [json.loads(l) for l in test.read_text().splitlines()]
    assert (
        len(records)
        == len(set(r["id"] for r in records))
        == len(set(r["refsha"] for r in records))
        == len(set(r["sha"][0] for r in records))
        == 20
    )
    avoid = set()
    for f in [
        *Path("data/splits").glob("*.jsonl"),
        Path("data/manifests/stress.jsonl"),
        Path("data/manifests/ali.json"),
        *[(OUT.parent / "configs" / (k + ".json")) for k in ["train", "dev", "test"]],
    ]:
        if f == test:
            continue
        for r in (
            json.loads(f.read_text())
            if f.suffix == ".json"
            else map(json.loads, f.read_text().splitlines())
        ):
            avoid.update([*r["sha"], *r["spk"], r["id"], r.get("refsha")])
    middle = json.loads(Path("data/manifests/middle.json").read_text())
    assert {r["sha"] for r in middle} == {r["sha"][0] for r in records}
    print(
        "rooms",
        Counter(r["id"].split("S0")[0] for r in records),
        "strings",
        len({s for r in records for s in r["spk"]}),
    )
    tags = Counter()
    metadata = []
    rows = []
    for r in records:
        mid = r["id"]
        path = Path(r["paths"][0])
        info = sf.info(path)
        assert avoid.isdisjoint([mid, *r["sha"], r["refsha"], *r["spk"]])
        assert (
            gethash(path) == r["sha"][0]
            and info.samplerate == 16000
            and info.channels == 8
        )
        n = (info.frames + 159) // 160
        y, yf, stats, c = annotations(r, n)
        tags.update(c)
        with np.load(RAW / f"ac_{mid}.npz") as d:
            p = d["p"].reshape(-1, 8)
        assert (
            len(p) == 24 * ((n + 23) // 24)
            and np.isfinite(p).all()
            and float(p.min()) >= 0
            and float(p.max()) <= 1
        )
        cache = RAW / f"evidence_{mid}.npz"
        for retry in range(180):
            if cache.exists():
                break
            time.sleep(2)
        with np.load(cache) as z:
            assert np.array_equal(z["p"].reshape(-1, 8), p)
            a = z["m5_13_a"]
            assert set(a) <= set(range(-1, 4))
            base = np.packbits(p >= 0.5, axis=1).reshape(-1, 24, 1)
            assert np.array_equal(z["prediction_nemotron"], base)
            fixed = z["prediction_fixed_action2"]
            assert np.array_equal(
                z["prediction_best_fixed_same_gate"],
                np.where((a < 0)[:, None, None], base, fixed),
            )
            assert np.array_equal(z["prediction_m5_13"][a < 0], base[a < 0])
            for k in range(4):
                assert np.array_equal(
                    z["prediction_m5_13"][a == k],
                    z[f"prediction_fixed_action{k}"][a == k],
                )
            hyps = {
                k: np.unpackbits(z["prediction_" + k].reshape(-1, 1), axis=1)[
                    :n
                ].astype(bool)
                for k in ("nemotron", "m5_13", "best_fixed_same_gate", "same_groupB")
            }
        k = y.sum(1)
        metadata.append(
            dict(
                recording=mid,
                room=mid.split("S0")[0],
                samples=info.frames,
                frames=n,
                pad=len(p) - n,
                spk=y.shape[1],
                ref=int(k.sum()),
                ov=int((k > 1).sum()),
                ov_speaker=int(k[k > 1].sum()),
                silence=int((k == 0).sum()),
                **stats,
            )
        )
        for mode, ref in [("float", yf), ("tick", y)]:
            rows.extend(evaluate(ref, hyps, mid, mode))
        print(mid, n, flush=True)
    print("tags", tags.most_common(12))
    dump("aishell_recordings.csv", metadata)
    dump("aishell_paired.csv", rows)
    report(rows, metadata)


if __name__ == "__main__":
    run()
