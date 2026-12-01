#!/usr/bin/env python3
"""PhaseCoder strict search 2026-12-01: arithmetic checks on official text only (no model, no audio).

1. Label grids: which candidate grid reproduces the value strings printed in the paper's own
   QA prompts/answers (arXiv v2 LaTeX, Appendix D: DIST list, Task-1 example answers)?
2. STFT frame count of the released get_mag_phase_features (jax.scipy.signal.stft defaults:
   boundary='zeros', padded=True) for 4000 vs 4352 samples, by scipy's documented padding rule.

Usage: python3 -I grid_and_frames_check.py <path to arXiv v2 example_paper.tex>
"""
import json
import math
import re
import sys


def linspace(a, b, n, endpoint=True):
    if endpoint:
        return [a + j * (b - a) / (n - 1) for j in range(n)]
    return [a + j * (b - a) / n for j in range(n)]


def rnd(x):
    # round half away from zero, as a printf-style %d of round() would for these values
    return int(math.floor(abs(x) + 0.5)) * (1 if x >= 0 else -1)


def frames_scipy_default(n, nperseg=256, noverlap=128):
    # scipy/jax stft, boundary='zeros' (nperseg//2 zeros each side), padded=True
    step = nperseg - noverlap
    n_ext = n + 2 * (nperseg // 2)
    extra = (-(n_ext - nperseg) % step) % nperseg
    n_pad = n_ext + extra
    return (n_pad - nperseg) // step + 1


def frames_valid(n, nperseg=256, noverlap=128):
    step = nperseg - noverlap
    return (n - nperseg) // step + 1


def main(tex_path):
    tex = open(tex_path, encoding="utf-8").read()
    out = {"tex": tex_path}
    # 1a. distance strings in the Task-1 prompt (decimeters)
    m = re.search(r'DIST_VALUE is one and only one of the following strings from this list \(representing decimeters\): \[([^\]]*)\]', tex)
    dist_list = [int(s.strip().strip('"')) for s in m.group(1).split(',')]
    cands = {
        "linspace(0.1,6.0,12) endpoint-inclusive (Appendix B eq., M = 13 classes - 1 no-source)": linspace(0.1, 6.0, 12),
        "linspace(0.1,6.0,13) (colab cell 15, colab JSON line 303)": linspace(0.1, 6.0, 13),
        "linspace(0.1,6.0,12,endpoint=False)": linspace(0.1, 6.0, 12, endpoint=False),
    }
    out["distance_prompt_list_dm"] = dist_list
    out["distance_candidates"] = {k: {"dm": [rnd(10 * v) for v in g], "matches": [rnd(10 * v) for v in g] == dist_list} for k, g in cands.items()}
    # 1b. elevation values printed in the Task-1 example answers
    t1 = tex.find('Task 1: Two-source localization')
    t1_block = tex[t1:tex.find('\\end{lstlisting}', t1)]
    elev = sorted({int(v) for v in re.findall(r'elevation_degrees_[12]=(-?\d+)', t1_block)})
    out["elevation_example_values"] = elev
    ecands = {
        "linspace(-90,90,17) endpoint-inclusive (Appendix B eq., M = 18 - 1, signed atan2 range)": linspace(-90, 90, 17),
        "linspace(-90,90,18)": linspace(-90, 90, 18),
        "linspace(-90,90,17,endpoint=False)": linspace(-90, 90, 17, endpoint=False),
        "linspace(0,180,17) (polar 0..180)": linspace(0, 180, 17),
    }
    out["elevation_candidates"] = {k: {"rounded": [rnd(v) for v in g], "all_examples_on_grid": all(e in [rnd(v) for v in g] for e in elev)} for k, g in ecands.items()}
    # 1c. azimuth values printed in the Task-1 example answers
    az = sorted({int(v) for v in re.findall(r'azimuth_degrees_[12]=(\d+)', t1_block)})
    out["azimuth_example_values"] = az
    acands = {
        "signed linspace(-180,180,37) mod 360 (Appendix B eq., M = 38 - 1)": [v % 360 for v in linspace(-180, 180, 37)],
        "linspace(0,360,37) endpoint-inclusive mod 360": [v % 360 for v in linspace(0, 360, 37)],
        "colab linspace(0,360,37,endpoint=False)": linspace(0, 360, 37, endpoint=False),
    }
    out["azimuth_candidates"] = {k: {"distinct_rounded": sorted({rnd(v) % 360 for v in g}), "n_distinct": len({rnd(v) % 360 for v in g}), "all_examples_on_grid": all(a in {rnd(v) % 360 for v in g} for a in az)} for k, g in acands.items()}
    m = re.search(r'AZ_VALUE is one and only one of the following strings from this list: \[([^\]]*)\]', tex)
    az_list = [int(s.strip().strip('"')) for s in m.group(1).split(',')]
    out["azimuth_prompt_list"] = {"n": len(az_list), "values": az_list}
    for k, v in out["azimuth_candidates"].items():
        v["equals_prompt_list"] = v["distinct_rounded"] == sorted(az_list)
    # 2. frames
    out["frames"] = {n: {"release_stft_default": frames_scipy_default(n), "valid_no_padding": frames_valid(n)} for n in (4000, 4096, 4352)}
    out["sample_counts_giving_33_frames_release_stft"] = [n for n in range(3500, 4600) if frames_scipy_default(n) == 33][::127] + ["min=%d max=%d" % (min(n for n in range(3500, 4600) if frames_scipy_default(n) == 33), max(n for n in range(3500, 4600) if frames_scipy_default(n) == 33))]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
