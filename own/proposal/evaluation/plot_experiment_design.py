"""Single-column overview of the NOTSOFAR-1 study and proposed human validation."""
import pandas as pd
from matplotlib.patches import Rectangle

from plot import COLORS, CURRENT_RESULTS, ROOT, plt


def main():
    cohort = pd.read_csv(ROOT / "manifests/cohort_flow.csv")
    rows = pd.read_csv(CURRENT_RESULTS / "joined.csv")
    assert not rows.duplicated(["meeting_id", "utterance_id"]).any()
    n = len(rows)
    meetings = rows.meeting_id.nunique()
    assert n == cohort.evaluation.sum() and meetings == (cohort.evaluation > 0).sum()
    n_enroll = cohort.loc[cohort.evaluation > 0, "enrollment"].sum()
    n_text = int(rows.linguistic_ambiguity_proxy.sum())
    n_space = int(rows.spatial_ambiguity.sum())
    n_short = int(rows.short_utterances.sum())

    width = 88 / 25.4 * 72
    height = 388
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    left, right = 9, width - 9
    ink, muted, rule = "#191919", "#444444", "#AAA8A5"

    def label(x, y, value, size=8.2, *, align="left", color=ink):
        ax.text(x, y, value, ha=align, va="center", fontsize=size, color=color, linespacing=1.16)

    def line(x0, x1, y, color=rule, lw=.55):
        ax.plot([x0, x1], [y, y], color=color, lw=lw, solid_capstyle="butt")

    # The two sets occur sequentially within each eligible meeting.
    label(left, 12, "(a) NOTSOFAR-1 meeting cohort", 10.5)
    label(left, 26, f"{len(cohort)} meetings screened   →   {meetings} eligible", 8.5, color=muted)
    line(left, right, 35)
    label(left + 2, 47, f"{n_enroll} enrollment utterances", 8.9)
    label(116, 47, "→", 10, align="center")
    label(130, 47, f"{n} evaluation utterances", 8.9)
    label(left + 2, 64, "First 3 non-overlapping\nutterances per speaker", 7.8)
    label(130, 64, "All non-overlapping turns\nafter the last enrollment", 7.8)

    # Each modality identifies the speaker for every evaluation utterance.
    label(left, 92, "(b) Identify the speaker of each utterance", 10.5)
    modalities = [
        ("Language", "Qwen3-30B", "Transcript + up to\n10 preceding turns", "L"),
        ("Spatial", "SRP-PHAT", "Direction from\n7-channel audio", "S"),
        ("Acoustic", "ECAPA-TDNN", "Voice embedding\nfrom channel 0", "V"),
    ]
    gutter = 4
    card_width = (right - left - 2 * gutter) / 3
    for i, (name, model, inputs, key) in enumerate(modalities):
        x = left + i * (card_width + gutter)
        ax.add_patch(Rectangle((x, 103), card_width, 48, facecolor="#FAFAF9",
                               edgecolor="#777572", linewidth=.55))
        line(x, x + card_width, 103, COLORS[key], 2)
        center = x + card_width / 2
        label(center, 113, name, 9, align="center")
        label(center, 125, model, 7.9, align="center")
        label(center, 140, inputs, 7.35, align="center", color=muted)
    label((left + right) / 2, 162, "Same annotated boundaries. One enrolled speaker ID per system.", 8.1, align="center")

    label(left, 184, "(c) Compare speaker attribution error (SAE)", 10.5)
    label(left, 198, "All three systems are scored in each group. Groups may overlap.", 7.7)
    line(left, right, 205)
    for y, condition, count in [
        (214, "All evaluation utterances", n),
        (227, "Linguistic ambiguity (text-reference sensitivity)", n_text),
        (250, "Nearest enrollment azimuth gap ≤ 15°", n_space),
        (263, "Utterance duration ≤ 0.75 s", n_short),
    ]:
        label(left + 2, y, condition, 8.3)
        label(right - 2, y, f"n = {count}", 8.3, align="right")
    label(left + 8, 238, "Vary 2 of 3 texts. MiniLM and MPNet share ≥ 2 possible winners.", 7.4, color=muted)
    line(left, right, 272)
    label(left, 282, "Also report DER, Miss and cpWER. Bootstrap 95% CIs by meeting.", 7.6)

    # Proposed validation is visually distinct from the completed model evaluation.
    ax.add_patch(Rectangle((left, 299), right - left, 81, linewidth=.8,
                           linestyle=(0, (3, 2)), edgecolor="#5F5C57", facecolor="#F7F7F5"))
    label(left + 6, 311, "(d) Human validation", 10.2)
    label(right - 6, 311, "PROPOSED", 7.8, align="right", color=muted)
    label(left + 6, 325, "Sample randomly", 7.8)
    label(left + 76, 325, f"{n_text} text-flagged", 8.3, color="#874614")
    label(left + 157, 325, f"{n - n_text} unflagged", 8.3)
    label(left + 6, 339, "Raters see the enrollment texts, prior dialogue and target utterance.", 7.7)
    label(left + 6, 350, "They select all plausible speakers, blind to the true ID and flag.", 7.7)
    line(left + 6, right - 6, 359)
    label(left + 6, 370, "Compare how often raters select ≥ 2 speakers in the two groups.", 7.8)

    for ext, metadata in [("pdf", {"CreationDate": None}), ("svg", {"Date": None}), ("png", {})]:
        fig.savefig(ROOT / "figures" / f"experiment_design.{ext}", dpi=400, metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    main()
