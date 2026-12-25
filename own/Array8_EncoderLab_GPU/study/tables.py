"""Generate booktabs fragments, CSV and typeset assets from identical records."""


def latex(path, header, rows, best, notes):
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
        elif i == 7:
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
    recordings = read("recordings")
    scores = read("scores")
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
                q["ref_ids"] or "N/A",
                duration(q["end_s"]),
                f"{float(q['overlap_pct']):.2f}" if q["overlap_pct"] else "N/A",
                {
                    "Released RTTM": "RTTM",
                    "Words + 200 ms": "Words",
                    "Meeting info": "Utterances",
                }.get(q["annotation"], q["annotation"]),
                {
                    "development": "Dev.",
                    "motion": "Motion",
                    "evaluation": "Eval.",
                    "unscored": "Unscored",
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
                    *[f"{float(r[k]):.2f}" if r[k] else "N/A" for k in metrics],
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
        "Length is processed mm:ss.ss. Overlap is relative to speech time. DICIT uses 8 of 15 channels.",
        "RIR denotes synthesis. Replay denotes loudspeaker re-recording. AMI words are joined across gaps up to 200 ms.",
    ]
    if any(r["dataset"] == "wolf" for r in recordings):
        notes1.append(
            "The rule separates the seven original recordings from the extension. WOLF has no verified timed labels."
        )
    notes2 = [
        "All metrics are percentages. Bold indicates the minimum per recording, including ties.",
        "† More than eight reference speakers. Context Model (Nemotron) supports overlapping speech with eight output slots.",
        "Spatial Model (PhaseCoder) and Acoustic Model (Nemotron) assign at most one speaker per chunk.",
    ]
    if any(r["dataset"] == "wolf" for r in recordings):
        notes2.append(
            "WOLF has no verified timed labels. MTSD dis was used for development."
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
        latex(out / (n + ".tex"), head, records, marks, notes)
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
            if i and (i % 3 == 0 if perf else i == 7):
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
