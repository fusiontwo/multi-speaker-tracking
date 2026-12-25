"""Generate booktabs fragments, CSV and typeset assets from identical records."""

from .names import NAMES


def table_data(read):
    """Only scored recordings go in the paper. Preserve the historical run logs."""
    recordings = [q for q in read("recordings") if q["role"] != "unscored"]
    sessions = {q["session"] for q in recordings}
    scores = [q for q in read("scores") if q["session"] in sessions]
    try:
        extra = read("supplement_recordings")
    except FileNotFoundError:
        return recordings, scores
    extra_scores = read("supplement_scores")
    if len(extra) != 1 or extra[0]["session"] != "wolf_6" or "wolf_6" in sessions:
        raise ValueError("Expected one distinct WOLF supplemental recording")
    if sorted(q["system"] for q in extra_scores) != sorted(NAMES.values()):
        raise ValueError("Expected exactly one WOLF result per model")
    for r in extra_scores:
        if any(
            r[k] != extra[0][k] for k in ("session", "uem_start", "uem_end", "ref_ids")
        ):
            raise ValueError("Inconsistent WOLF evaluation interval or speaker count")
    return recordings + extra, scores + extra_scores


def latex(path, header, rows, best, notes, breaks):
    def esc(s):
        return (
            s.replace("_", r"\_")
            .replace("%", r"\%")
            .replace("↓", r"$\downarrow$")
            .replace("†", r"$^{\dagger}$")
            .replace("×", r"$\times$")
            .replace("&", r"\&")
        )

    def row(cols):
        return " & ".join(cols) + r" \\"

    body = [
        r"% Requires booktabs, graphicx and multirow. Use the manuscript's Times text and math fonts.",
        r"\begingroup\centering\fontsize{8.5}{10}\selectfont\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\linewidth}{!}{\begin{tabular}{@{}ll"
        + "r" * (len(header) - 2)
        + r"@{}}\toprule",
        row([r"\textbf{" + esc(h) + "}" for h in header]),
        r"\midrule",
    ]
    for i, values in enumerate(rows):
        cols = [esc(v) for v in values]
        if best is not None:
            if i and i % 3 == 0:
                body.append(r"\midrule")
            cols[0] = r"\multirow{3}{*}{" + cols[0] + "}" if i % 3 == 0 else ""
            for j in best[i]:
                cols[j] = r"\textbf{" + cols[j] + "}"
        elif i in breaks:
            body.append(r"\midrule")
        body.append(row(cols))
    body.extend(
        [
            r"\bottomrule\end{tabular}}\par",
            r"\raggedright " + r"\par ".join(map(esc, notes)),
            r"\par\endgroup",
        ]
    )
    path.write_text("\n".join(body) + "\n")


def draw_tables(read, write, canvas, txt, line, export, F, C, LABEL, W, duration):
    recordings, scores = table_data(read)
    breaks = {
        i
        for i in range(1, len(recordings))
        if recordings[i]["subset"] != recordings[i - 1]["subset"]
    }
    out = F / "tables"
    out.mkdir(parents=True, exist_ok=True)
    labels = {
        "mtsd": "MTSD",
        "ami": "AMI",
        "notsofar": "NOTSOFAR-1",
        "wolf": "WOLF",
        "libricss": "LibriCSS",
        "locata": "LOCATA",
    }
    h1 = [
        "Dataset",
        "Recording",
        "Mode",
        "Array × Ch.",
        "Spk.",
        "Length",
        "Ovl. (%)",
        "Reference",
        "Role",
    ]
    h2 = ["Dataset", "Model", "DER ↓", "Miss ↓", "FA ↓", "Confusion ↓", "JER ↓"]
    rows1, rows2, best = [], [], []
    for q in recordings:
        key = q["session"]
        data = labels[q["dataset"]]
        ch = q["channels"]
        tag = q["role"]
        kind = {"RIR synthesis": "RIR", "Live, moving": "Moving"}.get(
            q["mode"], q["mode"]
        )
        array = {
            "array_2 linear": "Linear 2",
            "Rockfall 0": "Rockfall",
            "DICIT": "DICIT",
        }.get(q["array"], q["array"])
        rows1.append(
            [
                data,
                key,
                kind,
                array + " × " + ch,
                q["ref_ids"],
                duration(q["duration_s"] if tag == "supplement" else q["end_s"]),
                f"{float(q['overlap_pct']):.2f}",
                {
                    "Released RTTM": "RTTM",
                    "Words + 200 ms": "Words",
                    "Meeting info": "Utterances",
                }.get(q["annotation"], q["annotation"]),
                {
                    "development": "Dev.",
                    "motion": "Motion",
                    "evaluation": "Eval.",
                    "supplement": "Suppl.",
                }[tag],
            ]
        )
        group = [
            next(r for r in scores if r["session"] == key and r["system"] == m)
            for m in LABEL
        ]
        display = data + "  " + key + ("†" if int(q["ref_ids"] or 0) > 8 else "")
        metrics = ["der", "miss", "fa", "confusion", "jer"]
        for r in group:
            rows2.append(
                [
                    display,
                    r["system"],
                    *[f"{float(r[k]):.2f}" for k in metrics],
                ]
            )
            best.append(
                [
                    j + 2
                    for j, k in enumerate(metrics)
                    if r[k] and float(r[k]) == min(float(x[k]) for x in group)
                ]
            )
    notes1 = [
        "Length is the scored interval (mm:ss.ss). Overlap is relative to speech time. DICIT uses 8 of 15 channels.",
        "RIR denotes synthesis. Replay denotes loudspeaker re-recording. AMI words are joined across gaps up to 200 ms.",
    ]
    if any(r["dataset"] == "wolf" for r in recordings):
        notes1.append(
            "WOLF uses manual labels from 271.98 to 320.00 s of wolf_6. This excerpt is excluded from pooled results."
        )
    notes2 = [
        "All metrics are percentages. Bold indicates the minimum per recording, including ties.",
        "† More than eight reference speakers. Context Model (Nemotron) supports overlapping speech with eight output slots.",
        "Spatial Model (PhaseCoder) and Acoustic Model (Nemotron) assign at most one speaker per chunk.",
    ]
    if any(r["dataset"] == "wolf" for r in recordings):
        notes2.append(
            "WOLF is scored only from 271.98 to 320.00 s of wolf_6 (manual labels). MTSD dis was used for development."
        )
    for n, head, records, marks, notes, xx in [
        (
            "table1_recordings",
            h1,
            rows1,
            None,
            notes1,
            [3, 65, 166, 225, 269, 313, 363, 417, 479],
        ),
        (
            "table2_performance",
            h2,
            rows2,
            best,
            notes2,
            [3, 133, 284, 331, 375, 435, 489],
        ),
    ]:
        write(out / (n + ".csv"), [head, *records])
        latex(out / (n + ".tex"), head, records, marks, notes, breaks)
        perf = marks is not None
        dy = 11.4 if perf else 14
        end = 20 + dy * len(records)
        ax = canvas(end + len(notes) * 10.7 + 7)
        line(ax, 2, 2, W - 2, 2, lw=1)
        line(ax, 2, 18, W - 2, 18, lw=0.7)
        for j, h in enumerate(head):
            txt(ax, xx[j], 10, h, 8.65, True, "left" if j < 2 else "center")
        for i, row in enumerate(records):
            y = 20 + (i + 0.5) * dy
            if i and (i % 3 == 0 if perf else i in breaks):
                line(ax, 2, y - dy / 2, W - 2, y - dy / 2, "0.5", lw=0.48)
            for j, val in enumerate(row):
                if perf and j == 0 and i % 3 != 1:
                    continue
                txt(
                    ax,
                    xx[j],
                    y,
                    val,
                    8.35,
                    perf and j in best[i],
                    "left" if j < 2 else "center",
                    C[i % 3] if perf and j == 1 else "black",
                )
        line(ax, 2, end + 1, W - 2, end + 1, lw=1)
        for j, note in enumerate(notes):
            txt(ax, 3, end + 10 + j * 10.7, note, 8.15, False, "left")
        export(ax.figure, "tables", n)
