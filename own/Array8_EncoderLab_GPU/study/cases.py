"""Aligned orthographic matches, with separate time lanes for the source labels."""

from .blocks import blocks
from .names import NAMES


def panels(data, canvas, txt, line, rect, export, C, LABEL, W):
    descriptions = {
        **{k: v + " alone matches all four words" for k, v in NAMES.items()},
        "complement": "Every word has a correct assignment across models",
        "failure": "All three models miss every word",
    }
    groups = [["spatial", "acoustic", "context"], ["complement", "failure"]]
    red = "#AA2026"
    speakers = {}
    for row in data:
        mapping = speakers.setdefault(row["session"], {})
        for key in ["reference", *(k + "_mapped" for k in NAMES)]:
            label = row[key]
            if label and label not in mapping:
                mapping[label] = [
                    "#62398E",
                    "#94610C",
                    "#7D3453",
                    "#555E6D",
                    "#475E1E",
                    "#88574B",
                    "#615C15",
                    "#3D537A",
                ][len(mapping)]
    for num, categories in enumerate(groups):
        chosen = [k for k in categories if any(q["category"] == k for q in data)]
        if not chosen:
            continue
        height = 184
        ax = canvas(height * len(chosen) + 16)
        for ix, category in enumerate(chosen):
            rows = [r for r in data if r["category"] == category]
            assert len(rows) == 4
            s = rows[0]["session"]
            y = ix * height
            letter = "abcde"[list(descriptions).index(category)]
            txt(
                ax,
                3,
                y + 7,
                "(" + letter + ")  " + descriptions[category],
                9.1,
                True,
                "left",
            )
            txt(
                ax,
                W - 3,
                y + 7,
                s
                + "   ·   words "
                + rows[0]["asr_index"]
                + "–"
                + rows[-1]["asr_index"],
                8.4,
                False,
                "right",
            )
            left = 137
            dx = (W - 4 - left) / 4
            for j, key in enumerate(["reference", *NAMES]):
                top = y + 17 + j * 28
                label, color = (
                    ("Ground Truth", "black") if not j else (LABEL[j - 1], C[j - 1])
                )
                txt(ax, 3, top + 12.5, label, 8.45, True, "left", color)
                for a, b, raw, _ in blocks(rows, key):
                    mapped = raw if not j else rows[a][key + "_mapped"]
                    tint = speakers[s].get(mapped, red if raw == "UNK" else "0.35")
                    title = (
                        raw
                        if not j or raw == "UNK"
                        else raw + "  →  " + (mapped or "unmatched")
                    )
                    x = left + dx * a
                    rect(ax, x, top, dx * (b - a) - 2, 25, tint)
                    txt(
                        ax,
                        x + (dx * (b - a) - 2) / 2,
                        top + 6.5,
                        title,
                        8.4,
                        True,
                        c=tint,
                    )
                    for pos in range(a, b):
                        word = rows[pos]["word" if j else "ref_word"]
                        bad = mapped != rows[pos]["reference"]
                        mid = left + dx * (pos + 0.5) - 1
                        txt(ax, mid, top + 17.2, word, 8.7, c=red if bad else "black")
                        if bad:
                            line(
                                ax,
                                mid - 10,
                                top + 22.3,
                                mid + 10,
                                top + 22.3,
                                red,
                                lw=0.7,
                            )
            txt(ax, 3, y + 135, "ASR emission (s)", 8.3, False, "left")
            for i, r in enumerate(rows):
                txt(ax, left + dx * (i + 0.5) - 1, y + 135, r["emit_grid_s"], 8.3)
            start = min(float(r["ref_start"]) for r in rows)
            end = max(float(r["ref_end"]) for r in rows)
            t0, t1 = left + 27, W - 33

            def time_x(t):
                return t0 + (t - start) / (end - start) * (t1 - t0)

            txt(ax, 3, y + 150, "Reference time (s)", 8.3, False, "left")
            txt(
                ax,
                3,
                y + 162,
                "Utterances" if rows[0]["dataset"] == "libricss" else "Word spans",
                8.15,
                False,
                "left",
            )
            for j, span in enumerate([rows[:2], rows[2:]]):
                name = span[0]["reference"]
                col = speakers[s][name]
                yy = y + 149 + j * 11.5
                txt(ax, left + 17, yy, name, 8.3, True, "right", col)
                for a, b in sorted(
                    {(float(r["ref_start"]), float(r["ref_end"])) for r in span}
                ):
                    x, x1 = time_x(a), time_x(b)
                    line(ax, x, yy, x1, yy, col, lw=2.1)
                    for u in [x, x1]:
                        line(ax, u, yy - 2.7, u, yy + 2.7, col)
            for t in (start, end):
                txt(ax, time_x(t), y + 171, f"{t:.2f}", 8.15)
            if ix + 1 < len(chosen):
                line(ax, 3, y + 179, W - 3, y + 179, "0.65", lw=0.55)
        txt(
            ax,
            3,
            height * len(chosen) + 6,
            "Equal-width words   ·   Output ID → recording-wide match   ·   Underline = wrong speaker   ·   UNK = no assignment",
            8.4,
            False,
            "left",
        )
        export(
            ax.figure, "modal_comparison", ["04_unique_matches", "05_joint_errors"][num]
        )
