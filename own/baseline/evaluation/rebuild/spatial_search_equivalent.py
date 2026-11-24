"""Replay the frozen spatial model while pruning rejected prefixes of its Cartesian search."""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

from baselines.spatiospectral_diarization.run import audio, load, predict
from evaluation.rebuild.spatial_identity import cohort


def consistent_prefixes(peaks, peak_tdoas, pairs, tolerance):
    if not pairs or any(len(p) == 0 for p in peaks):
        return
    channels = 1 + max(max(edge) for edge in pairs)
    earlier = set()
    checks = []
    delays = []
    for (i, j), options in zip(pairs, peaks, strict=True):
        checks.append(
            [
                m
                for m in range(channels)
                if (min(i, m), max(i, m)) in earlier
                and (min(m, j), max(m, j)) in earlier
            ]
        )
        delays.append([float(peak_tdoas[n][i, j]) for n in range(len(options))])
        earlier.add((i, j))
    t = [[0.0] * channels for _ in range(channels)]
    chosen = [0] * len(pairs)

    def descend(k):
        i, j = pairs[k]
        for n, v in enumerate(delays[k]):
            # This is one of the original final triangle checks, in the same
            # floating-point order. No later edge can make this triangle valid.
            if any(abs(t[m][j] + t[i][m] - v) > tolerance for m in checks[k]):
                continue
            chosen[k] = n
            t[i][j], t[j][i] = v, -v
            if k + 1 == len(pairs):
                yield tuple(chosen)
            else:
                yield from descend(k + 1)

    yield from descend(0)


def install_probe():
    from spatiospectral_diarization import spatio_spectral_pipeline as release

    original = release.get_position_candidates
    source = inspect.getsource(original)
    expr = "itertools.product(*[np.arange(len(p)) for p in peaks])"
    if (
        source.count(expr) != 1
        or "t[m, ch] + t[ref_ch, m] - t[ref_ch, ch]" not in source
    ):
        raise ValueError("Unsupported release of the TDOA search")
    code = source.replace(expr, "_prefixes(peaks, peak_tdoas, ch_pairs, max_diff)")
    namespace = original.__globals__ | {"_prefixes": consistent_prefixes}
    exec(compile(code, inspect.getfile(original), "exec"), namespace)
    release.get_position_candidates = namespace[original.__name__]
    return hashlib.sha256(source.encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "roster", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("sessions", nargs="+")
    a = p.parse_args()
    inputs = dict(cohort(a.manifest, a.roster))
    if len(set(a.sessions)) != len(a.sessions) or set(a.sessions) - inputs.keys():
        p.error("Sessions must belong to the registered cohort")
    models = {"spatial": load(True), "joint": load(False)}
    digest = install_probe()
    a.out.mkdir(parents=True, exist_ok=True)
    for sid in a.sessions:
        wave = audio(inputs[sid][1]["audio_paths"], 180)
        for arm, model in models.items():
            dest = a.out / (sid + "_" + arm + ".json")
            if dest.exists():
                continue
            start = time.perf_counter()
            try:
                result = predict(model, wave)
            except (
                ValueError,
                IndexError,
                AssertionError,
                TypeError,
                RuntimeError,
            ) as exc:
                result = dict(
                    failure=repr(exc), inference_seconds=time.perf_counter() - start
                )
            result.update(
                implementation="exact early rejection of inconsistent TDOA tuples; all original final checks retained",
                original_candidate_function_sha256=digest,
            )
            temp = dest.with_suffix(".partial")
            temp.write_text(json.dumps(result))
            os.replace(temp, dest)
            print(
                sid,
                arm,
                result.get("estimated_count", result.get("failure")),
                round(result["inference_seconds"], 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
