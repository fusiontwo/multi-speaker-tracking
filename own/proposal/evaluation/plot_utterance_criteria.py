"""Draw the three subset criteria using one recorded NOTSOFAR-1 utterance."""
import csv
import json
from collections import defaultdict
from itertools import combinations, product

import numpy as np
import soundfile as sf
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle, Wedge
from matplotlib.textpath import TextToPath

from plot import COLORS, FONT_FAMILY, ROOT, plt


KEY = ("MTG_32003", "u0052")
COLUMN_WIDTH_MM = 88


def records(path):
    with (ROOT / path).open(newline="") as stream:
        return {(row["meeting_id"], row["utterance_id"]): row for row in csv.DictReader(stream)}


def panel(ax, title, count):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    ax.text(0, 1, title, va="top", fontsize=10.6)
    ax.text(1, 1, f"(n={count})", ha="right", va="top", fontsize=8.1)


def comparison_label(ax, measure, comparison):
    ax.text(.62, .43, measure, va="center", fontsize=8.1)
    ax.text(.62, .23, comparison, va="center", fontsize=9.4)


def draw_reference_switch(ax, packet, member):
    """Swap one of A's references; keep the other seven selected texts fixed."""
    refs_a = [text for speaker, text in json.loads(packet["enrollment"]) if speaker == "A"]
    excerpts = ["… " + " ".join(refs_a[0].split()[-3:]), refs_a[1].replace("<ST/>", "").strip()]
    for x, heading in [(.106, "Same utterance"), (.514, "One reference from A"), (.894, "Top match")]:
        ax.text(x, .735, heading, ha="center", va="center", fontsize=8)
    ax.text(.106, .425, f'“{packet["text"]}”', ha="center", va="center", fontsize=11.5)
    ax.plot([.209, .245], [.425, .425], color="#5A5652", lw=.65)
    ax.plot([.292, .245, .245, .292], [.54, .54, .31, .31], color="#5A5652", lw=.65)
    for idx, (y, excerpt) in enumerate(zip((.54, .31), excerpts)):
        winners = set()
        for model in ("minilm", "mpnet"):
            scores = json.loads(member[f"{model}_cosines"])
            # Use refs 2 and 3 for B, C and D. A always keeps ref 3.
            means = {s: (v[idx if s == "A" else 1] + v[2]) / 2 for s, v in scores.items()}
            winners.update(s for s, mean in means.items() if mean == max(means.values()))
        assert winners == [{"A"}, {"D"}][idx]
        ax.text(.514, y, f'“{excerpt}”', ha="center", va="center", fontsize=8.4, color=ACCENT)
        ax.annotate("", xy=(.825, y), xytext=(.753, y),
                    arrowprops=dict(arrowstyle="-|>", lw=.7, color="#4C4946", mutation_scale=7))
        ax.text(.894, y, next(iter(winners)), ha="center", va="center", fontsize=11)
    ax.text(.50, .077, "Ambiguous if ≥ 2 speakers can rank first in both encoders.",
            ha="center", va="center", fontsize=8)


def wrap_reference(text, width, measure):
    """Wrap on word boundaries in physical points without altering transcript tokens."""
    lines = []
    line = ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and measure(candidate) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return [*lines, line]


def reference_results(member, speakers):
    encoders = ("minilm", "mpnet")
    similarities = []
    for encoder in encoders:
        scores = json.loads(member[f"{encoder}_cosines"])
        similarities.append([scores[s] for s in speakers])
    cosines = np.asarray(similarities)
    pairs = list(combinations(range(3), 2))
    means = np.stack([(cosines[:, :, i] + cosines[:, :, j]) / 2 for i, j in pairs], axis=2)

    # Each speaker independently selects a pair. Count tied maxima for both candidates.
    wins = np.zeros(means.shape[:2], dtype=int)
    for selection in product(range(len(pairs)), repeat=len(speakers)):
        trial = means[:, np.arange(len(speakers)), selection]
        wins += trial == trial.max(axis=1, keepdims=True)
    for encoder, counts in zip(encoders, wins):
        assert set(speakers[counts > 0]) == set(member[f"{encoder}_candidates"].split(","))
    shared = speakers[(wins > 0).all(axis=0)]
    assert set(shared) == set(member["shared_candidates"].split(","))
    return means, wins, shared


LANG_WIDTH = COLUMN_WIDTH_MM / 25.4 * 72 - 20
ACCENT = "#8A480F"
TINT = "#FBEBD5"


def draw_candidates(ax, row, packet, member, n_flagged, n_total):
    """Lay out panel (a) in print points, returning the height needed at 88 mm."""
    ax.set_axis_off()
    width = LANG_WIDTH
    ink = "#171717"

    def label(x, y, value, size=8.1, *, ha="left", color=ink):
        return ax.text(x, y, value, fontsize=size, color=color, ha=ha, va="center")

    def rule(y, *, x0=0, x1=width, color="#B5B0AA", weight=.45):
        ax.plot([x0, x1], [y, y], color=color, lw=weight, solid_capstyle="butt")

    def band(x, y, w, h, fill):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor="none", zorder=0))

    references = defaultdict(list)
    for speaker, text in json.loads(packet["enrollment"]):
        references[speaker].append(text)
    speakers = np.asarray(sorted(references))
    assert all(len(entries) == 3 for entries in references.values())
    assert packet["text"] == row["text"]
    true_speaker = row["speaker"]
    means, wins, shared = reference_results(member, speakers)
    n_combinations = 3 ** len(speakers)

    label(0, 6, "(a) Linguistic ambiguity", 10.6)
    label(width, 6, f"(n={n_flagged})", 8.1, ha="right")
    band(0, 21, width, 35, "#F5F3F0")
    label(6, 33, f'“{row["text"]}”', 13.5)
    label(57, 33, f"Actual speaker {true_speaker} (hidden from both encoders)", 8.2)
    history = json.loads(packet["history"])
    label(6, 48, f"{KEY[0]} / {KEY[1]}   ·   Same {len(history)} preceding turns in every trial", 7.3)

    label(0, 69, "Enrollment utterances", 9.8)
    label(0, 81, "Original transcripts of each speaker’s first three non-overlapping turns.", 7.6)
    # Keep the original transcripts, including disfluencies and transcription tags.
    text_starts = (16, 91, 170)
    text_ends = (87, 166, width)
    band(0, 88, width, 13, "#F0EFED")
    label(3, 94.5, "ID", 7.4)
    for i, x in enumerate(text_starts, start=1):
        label(x, 94.5, f"Reference #{i}", 7.5)
    path = TextToPath()
    font = FontProperties(family=FONT_FAMILY, size=7.55)

    def measure(text):
        return path.get_text_width_height_descent(text, font, ismath=False)[0]

    y = 101
    for speaker in speakers:
        cell_lines = [wrap_reference(text, right - left, measure)
                      for text, left, right in zip(references[speaker], text_starts, text_ends)]
        label(3, y + 6.5, speaker, 8.6)
        for x, lines in zip(text_starts, cell_lines):
            for line_no, line in enumerate(lines):
                label(x, y + 6.5 + 8.7 * line_no, line, 7.55)
        y += 8.7 * max(map(len, cell_lines)) + 5
        rule(y)

    y += 15
    label(0, y, "Selected reference utterances", 9.8)
    label(0, y + 12, "Use the same reference numbers for all four speakers in each trial.", 7.7)
    label(0, y + 22, "Score = mean cosine similarity to the two selected utterances.", 7.7)
    start = y + 29
    label(4, start + 13, "Speaker", 7.8)
    group_left = (37, 135)
    for pair_id, (left, name) in enumerate(zip(group_left, ("#1 + #3", "#2 + #3")), start=1):
        center = left + 46
        band(left, start, 92, 13, "#F3E5D4")
        label(center, start + 6.6, name, 8.5, ha="center")
        values = means[:, :, pair_id]
        maxima = values.max(axis=1)
        top = speakers[values[0] == maxima[0]]
        assert len(top) == 1 and np.array_equal(top, speakers[values[1] == maxima[1]])
        winner = top.item()
        for e, encoder in enumerate(("MiniLM", "MPNet")):
            x = left + 23 + 46 * e
            label(x, start + 20, encoder, 7.7, ha="center")
            for s, score in enumerate(values[e]):
                yy = start + 33 + 10.5 * s
                if score == maxima[e]:
                    band(x - 16, yy - 4.8, 32, 9.6, TINT)
                label(x, yy, f"{score:.3f}", 8, ha="center")
        outcome = "correct" if winner == true_speaker else "incorrect"
        label(center, start + 80, f"{winner} ({outcome})", 8.6, ha="center", color=ACCENT)
    for s, speaker in enumerate(speakers):
        label(4, start + 33 + 10.5 * s, speaker, 8)
    rule(start + 26)
    rule(start + 71)
    label(4, start + 80, "Top ID", 7.8)

    y = start + 99
    label(0, y, "All reference choices", 9.8)
    label(0, y + 13, "Each speaker independently uses #1 + #2, #1 + #3, or #2 + #3.", 7.9)
    factors = " × ".join(["3"] * len(speakers))
    label(0, y + 26, f"{factors} = {n_combinations} combinations for this utterance", 8.7)
    columns = np.linspace(105, width - 12, len(speakers))
    band(0, y + 34, width, 13, "#F0EFED")
    label(3, y + 40.5, "Times ranked first", 7.8)
    for x, speaker in zip(columns, speakers):
        label(x, y + 40.5, speaker, 8, ha="center")
    for e, encoder in enumerate(("MiniLM", "MPNet")):
        yy = y + 54 + 11 * e
        label(3, yy, encoder, 8)
        for x, count in zip(columns, wins[e]):
            label(x, yy, str(count), 8.4, ha="center", color=ACCENT if count else "#525252")
    rule(y + 72)
    label(0, y + 82, f"Shared candidates  {{ {', '.join(shared)} }}   →   {len(shared)} ≥ 2   →   flagged", 8.7)
    label(0, y + 94, "Flag if at least two speakers can rank first in both encoders.", 7.9)

    y += 111
    label(0, y, "Reference sensitivity across all evaluation utterances", 9)
    fraction = n_flagged / n_total
    band(0, y + 8, width, 5, "#E2E0DC")
    band(0, y + 8, width * fraction, 5, COLORS["L"])
    label(0, y + 22, f"{n_flagged} / {n_total} flagged ({fraction:.2%})", 8.3, color=ACCENT)
    label(width, y + 22, f"{n_total - n_flagged} unflagged", 8, ha="right")
    height = y + 29
    ax.set(xlim=(0, width), ylim=(height, 0))
    return height


def draw_azimuth(ax, centers, speaker):
    angles = {key: item["representative_deg"] for key, item in centers.items()}
    offsets = {key: (az - angles[speaker] + 180) % 360 - 180
               for key, az in angles.items() if key != speaker}
    nearest = min(offsets, key=lambda key: abs(offsets[key]))
    gap = abs(offsets[nearest])
    start = angles[speaker] + min(offsets[nearest], 0)
    # Use equal Cartesian scales so the wedge has the measured angular width.
    dial = ax.inset_axes([.015, .035, .555, .68])
    dial.set(xlim=(-1.61, .47), ylim=(-.19, 1.06), aspect="equal")
    dial.set_axis_off()
    dial.add_patch(Wedge((0, 0), 1.38, start, start + gap, fc=COLORS["S"],
                         ec="black", lw=.9, joinstyle="round"))
    for key in [speaker, nearest]:
        angle = np.deg2rad(angles[key])
        x, y = 1.38 * np.cos(angle), 1.38 * np.sin(angle)
        dial.plot(x, y, "o", ms=3.8, mec="black", mew=.75, mfc="white")
        dial.annotate(key, (x, y), xytext=(-4, 3 if key == speaker else -2),
                      textcoords="offset points", ha="right", va="center", fontsize=8)
    dial.plot(0, 0, "o", ms=4, color="black")
    dial.annotate("Array", (0, 0), xytext=(5, -2), textcoords="offset points",
                  ha="left", va="center", fontsize=8)
    return gap


def draw_duration(ax, row, audio):
    start, end = float(row["start_time"]), float(row["end_time"])
    duration = end - start
    with sf.SoundFile(ROOT / "data" / audio["channel"]) as stream:
        rate = stream.samplerate
        first, last = round(start * rate), round(end * rate)
        stream.seek(first)
        samples = stream.read(last - first)
    assert samples.ndim == 1 and len(samples) == last - first
    wave = ax.inset_axes([.055, .07, .48, .53])
    wave.set(xlim=(0, duration), ylim=(-1.04, 1.04))
    wave.set_axis_off()
    # Draw the recorded amplitude envelope over the annotated utterance only.
    edges = np.linspace(0, len(samples), 78, dtype=int)
    bins = np.split(samples, edges[1:-1])
    peak = np.max(abs(samples))
    wave.fill_between((edges[:-1] + edges[1:]) / (2 * rate),
                      [b.min() / peak for b in bins], [b.max() / peak for b in bins],
                      facecolor=COLORS["V"], edgecolor="black", lw=.7)


def main():
    evaluation = records("manifests/evaluation.csv")
    subsets = records("manifests/subsets.csv")
    membership = records("evaluation/linguistic_proxy/membership.csv")
    assert evaluation.keys() == subsets.keys() == membership.keys()
    row = evaluation[KEY]
    centers = json.loads((ROOT / "spatial-only/results/enroll/enrollment.json").read_text())[KEY[0]]
    packet = records("manifests/blind_review.csv")[KEY]
    width_pt = COLUMN_WIDTH_MM / 25.4 * 72
    n_flagged = sum(int(r["linguistic_ambiguity_proxy"]) for r in membership.values())
    detail = plt.figure()
    detailed_panel = detail.add_axes([0, 0, 1, 1])
    detail_height = draw_candidates(detailed_panel, row, packet, membership[KEY], n_flagged, len(membership))

    margin, gap_pt, h_other, h_a = 8, 12, 65, 89
    detail_page = detail_height + 2 * margin
    detail.set_size_inches(width_pt / 72, detail_page / 72)
    detailed_panel.set_position([10 / width_pt, margin / detail_page,
                                 LANG_WIDTH / width_pt, detail_height / detail_page])
    page_height = 2 * margin + h_a + 2 * (gap_pt + h_other)
    fig = plt.figure(figsize=(width_pt / 72, page_height / 72))

    def position(top, height):
        return [10 / width_pt, (page_height - top - height) / page_height,
                LANG_WIDTH / width_pt, height / page_height]

    language = fig.add_axes(position(margin, h_a))
    panel(language, "(a) Linguistic ambiguity", n_flagged)
    draw_reference_switch(language, packet, membership[KEY])
    space = fig.add_axes(position(margin + h_a + gap_pt, h_other))
    duration = fig.add_axes(position(page_height - margin - h_other, h_other))
    gap = draw_azimuth(space, centers, row["speaker"])
    assert np.isclose(gap, float(subsets[KEY]["nearest_enrollment_gap_deg"]))
    panel(space, "(b) Spatial ambiguity", sum(int(r["spatial_ambiguity"])
          for r in subsets.values()))
    comparison_label(space, "Nearest enrollment gap", f"{gap:.2f}° ≤ 15°")
    panel(duration, "(c) Short utterances", sum(int(r["short_utterances"])
          for r in subsets.values()))
    comparison_label(duration, "Duration", f'{float(row["duration"]):.2f} s ≤ 0.75 s')
    draw_duration(duration, row, records("manifests/V/evaluation.csv")[KEY])
    # Keep the vector page and raster canvas at the same physical column width.
    directory = ROOT / "figures"
    panel_dir = directory / "panels"
    panel_dir.mkdir(exist_ok=True)
    for ext, metadata in [("pdf", {"CreationDate": None}), ("svg", {"Date": None}), ("png", {})]:
        fig.savefig(directory / f"utterance_criteria.{ext}", dpi=400, metadata=metadata)
        detail.savefig(panel_dir / f"linguistic_ambiguity.{ext}", dpi=400, metadata=metadata)
    plt.close(fig)
    plt.close(detail)


if __name__ == "__main__":
    main()
