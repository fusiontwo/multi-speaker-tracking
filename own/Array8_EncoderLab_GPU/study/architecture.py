"""Print-scale signal paths with measured examples and expanded residual blocks."""

import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
from matplotlib.patches import Circle, Ellipse, Polygon, FancyBboxPatch, Arc
from matplotlib.collections import PolyCollection

BASE = Path(__file__).resolve().parent
RUN = BASE.parent / "logs/three_models" / "OV20_session0"
INK = "#101418"
LILAC = "#E5DDF3"
MINT = "#D9EDE3"
SAND = "#F9E9CE"
ROSE = "#F4DADC"
ICE = "#DCEAF7"


def shade(c, f):
    return tuple((1 - f) + f * np.array(mpl.colors.to_rgb(c)))


class Diagram:
    def __init__(self, index, ax, txt, color):
        self.i = index
        self.ax = ax
        self.txt = txt
        self.c = color
        self.tint = shade(color, 0.18)
        self.data = dict(np.load(BASE / "architecture_example.npz"))
        self.key = ("spatial", "acoustic", "context")[index]
        with (RUN / "words.csv").open(encoding="utf-8-sig") as f:
            self.word = next(
                q
                for q in csv.DictReader(f)
                if q["emit_grid_s"] == "6.81" and q["word"] == "wait"
            )
        with np.load(RUN / "activity.npz") as tracks:
            self.tracks = tracks[self.key][500:900]
        assert not self.tracks[:, 3:].any()

    def t(self, x, y, s, size=8.1, b=False, col=INK, ha="center"):
        return self.txt(self.ax, x, y, s, size, b, ha, col, linespacing=1.03, zorder=8)

    def path(self, *pts, c=INK, lw=0.8, dash=False, z=4):
        self.ax.plot(
            *zip(*pts),
            lw=lw,
            color=c,
            solid_capstyle="round",
            solid_joinstyle="round",
            ls=(0, (3, 2)) if dash else "-",
            zorder=z,
        )

    def arrow(self, *pts, dash=False, c=INK):
        # Trim each shaft to the base of an identical filled head.
        b, a = map(np.asarray, pts[-2:])
        v = (a - b) / np.linalg.norm(a - b)
        normal = np.array([-v[1], v[0]])
        self.path(*pts[:-1], a - 3.1 * v, c=c, dash=dash)
        self.ax.add_patch(
            Polygon(
                [a, a - v * 4.7 + normal * 2.1, a - v * 4.7 - normal * 2.1],
                fc=c,
                ec="none",
                zorder=6,
            )
        )

    def dot(self, x, y, r=1.45, color=INK):
        self.ax.add_patch(Circle((x, y), r, fc=color, ec="none", zorder=7))

    def box(self, x, y, w, h, fill="white", r=3, edge=INK, dash=False):
        self.ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={r}",
                facecolor=fill,
                edgecolor=edge,
                lw=0.8,
                linestyle=(0, (2, 2)) if dash else "-",
                zorder=2,
            )
        )

    def block(self, x, y, w, h, label, fill, sub=None, sz=8.1):
        self.box(x, y, w, h, fill)
        self.t(x + w / 2, y + h / 2 - (4.6 if sub else 0), label, sz, True)
        if sub:
            self.t(x + w / 2, y + h / 2 + 5.2, sub, 7.8)

    def snow(self, x, y, r=4.2):
        for a in np.arange(6) * np.pi / 3:
            v = np.array([np.sin(a), np.cos(a)]) * r
            u = np.array([-v[1], v[0]])
            p = np.array([x, y])
            self.path(p, p + v, c="#15496B", lw=0.85, z=6)
            for j in (-1, 1):
                self.path(
                    p + 0.49 * v, p + 0.77 * v + 0.24 * j * u, c="#15496B", lw=0.72, z=6
                )

    def title(self, name):
        self.t(3, 9, name, 11.2, True, self.c, "left")
        self.t(223, 9, "16 kHz   ·   240 ms   ·   No lookahead", 8.1)
        self.snow(300, 9)
        self.t(308, 9, "Frozen encoder", 8.3, ha="left")
        self.arrow((379, 9), (396, 9))
        self.t(401, 9, "Data", 8.3, ha="left")
        if self.i != 2:
            self.arrow((433, 9), (450, 9), dash=True)
            self.t(455, 9, "Control", 8.3, ha="left")
        else:
            self.join(438, 9)
            self.t(447, 9, "Concatenate", 8.3, ha="left")
        self.path((3, 19), (504, 19), c=self.c, lw=1.05)

    def heat(self, x, y, w, h, data, phase=False, skew=2.5):
        low, high = (-np.pi, np.pi) if phase else np.percentile(data, [5, 99.7])
        colors = mpl.colormaps["twilight_shifted" if phase else "magma"](
            ((data[::-1] - low) / (high - low)).clip(0, 1)
        )
        # Vector cells share edges. The slope separates the stacked microphone planes.
        colors = colors[::2]
        m, n = colors.shape[:2]
        xx, yy = np.meshgrid(np.linspace(x, x + w, n + 1), np.linspace(y, y + h, m + 1))
        pts = np.stack((xx, yy + skew * (xx - x) / w), axis=-1)
        v = np.stack((pts[:-1, :-1], pts[:-1, 1:], pts[1:, 1:], pts[1:, :-1]), axis=2)
        self.ax.add_collection(
            PolyCollection(
                v.reshape(-1, 4, 2),
                facecolors=colors.reshape(-1, 4),
                edgecolors="face",
                linewidths=0.12,
                antialiaseds=False,
                zorder=3,
            )
        )

    def join(self, x, y):
        self.ax.add_patch(Circle((x, y), 5, fc=LILAC, ec=INK, lw=0.8, zorder=5))
        for xx in [x - 1, x + 1]:
            self.path((xx, y - 2.4), (xx, y + 2.4), z=7)

    def mic(self):
        x = 27
        if not self.i:
            for y in (46, 43):
                self.ax.add_patch(
                    Ellipse(
                        (x, y),
                        33,
                        17,
                        fc=self.tint if y == 43 else self.c,
                        ec=INK,
                        lw=0.8,
                        zorder=3,
                    )
                )
            for k in range(6):
                a = np.pi * k / 3
                self.dot(x + 12 * np.cos(a), 43 + 5.9 * np.sin(a), 1.28)
            self.dot(x, 43, 1.35, self.c)
        else:
            self.box(x - 4, 30, 8, 16, self.tint, 4)
            for side in [-1, 1]:
                for y in [34, 37, 40]:
                    self.path((x + 4 * side, y), (x + 1.7 * side, y), lw=0.68)
                self.path((x + 7 * side, 39), (x + 7 * side, 42))
            self.ax.add_patch(
                Arc((x, 42), 14, 13, theta1=0, theta2=180, lw=0.9, color=INK)
            )
            self.path((x, 48.5), (x, 53))
            self.path((x - 5, 53), (x + 5, 53))
        w = self.data["wave"]
        self.ax.fill_between(
            np.linspace(5, 49, w.shape[1]),
            65 + w[0] * 11,
            65 + w[1] * 11,
            lw=0.45,
            color=self.c,
            zorder=5,
        )
        self.t(x, 84, "Mic array" if not self.i else "Mic 1", 8.6, True)
        self.t(x, 95, "C = 7 or 8" if not self.i else "3,840 samples", 7.8)
        self.path((49, 65), (54, 65), (54, 179))
        self.dot(54, 65)
        self.arrow((54, 65), (63, 65))

    def tokens(self, x, y, w, h, n, c=None):
        width = (w - 1.2 * (n - 1)) / n
        for j in range(n):
            self.box(
                x + (width + 1.2) * j,
                y,
                width,
                h,
                shade(c or self.c, [0.38, 0.74, 0.23, 0.52, 0.9, 0.4, 0.67][j % 7]),
                0.7,
                edge=c or self.c,
            )

    def features(self):
        self.box(63, 26, 117, 79, r=7)
        if self.i == 0:
            self.t(121.5, 35, "STFT   ·   256 FFT, hop 128", 8.4, True)
            for j in range(2, -1, -1):
                self.heat(69 + j * 2, 46 - j * 1.5, 31, 12, self.data["magnitude"][j])
            self.t(86, 65, "Magnitude", 7.7)
            self.heat(70, 71, 34, 13, self.data["phase"], True)
            self.t(87, 93, "Phase", 7.7)
            self.path((104, 53), (109, 53), (109, 78), (104, 78))
            self.arrow((109, 55), (117, 55))
            self.block(117, 44, 57, 22, "Projection", ICE, "258 → 256")
            self.arrow((145.5, 66), (145.5, 74))
            self.box(117, 74, 57, 25, LILAC)
            self.t(145.5, 81, "CLS + positions", 7.75, True)
            self.t(145.5, 92, "Mic, time, order", 7.55)

        else:
            self.t(121.5, 33, "STFT power → Mel → log", 8.4, True)
            self.t(121.5, 43, "353 past samples, FFT 512 / 160", 7.6)
            self.heat(69, 52, 37, 23, self.data["mel"])
            self.t(87, 83, "Log-Mel", 8.15, True)
            self.t(87, 93, "24 × 128", 7.8)
            self.arrow((106, 59), (117, 59))
            self.block(
                117,
                50,
                57,
                21,
                "Stack 8",
                ICE,
                ("T" if self.i == 1 else "3") + " × 1,024",
            )
            self.arrow((145.5, 71), (145.5, 78))
            self.block(117, 78, 57, 21, "Projection", LILAC, "1,024 → 512")
        self.path((174, 87), (177, 87), (177, 65), (180, 65))

    def encoder(self):
        p = np.array([[202, 37], [265, 47], [265, 83], [202, 93]])
        for offset in [(5, -5), (2.5, -2.5), (0, 0)]:
            self.ax.add_patch(
                Polygon(p + offset, fc=self.tint, ec=INK, lw=0.8, zorder=3)
            )
        self.snow(209, 47, 4.1)
        self.t(234, 56, ["PhaseCoder", "Nemotron", "Nemotron"][self.i], 8.9, True)
        self.t(
            234, 66, ["Transformer", "Blocks 1–15", "Blocks 1–31"][self.i], 8.35, True
        )
        self.t(234, 76, ["× 5", "Input LN", "Input + final LN"][self.i], 7.85)
        if self.i == 2:
            self.arrow((180, 65), (186, 65))
            self.join(191, 65)
            self.arrow((196, 65), (202, 65))
        else:
            self.arrow((180, 65), (202, 65))

    def output(self):
        self.t(465, 35, "Speaker activity", 8.65, True)
        self.box(428, 44, 75, 38, r=0)
        self.path((441, 44), (441, 82))
        for i in range(3):
            y = 51 + 12 * i
            self.t(434.5, y, f"S{i + 1}", 7.6, True)
            spans = np.flatnonzero(
                np.diff(np.r_[False, self.tracks[:, i], False])
            ).reshape(-1, 2)
            for a, b in spans:
                self.ax.add_patch(
                    Polygon(
                        [
                            [443 + 59 * a / 400, y - 3.2],
                            [443 + 59 * b / 400, y - 3.2],
                            [443 + 59 * b / 400, y + 3.2],
                            [443 + 59 * a / 400, y + 3.2],
                        ],
                        fc=self.c,
                        ec="none",
                        zorder=3,
                    )
                )
        for j in range(5):
            self.path((443 + 59 * j / 4, 82), (443 + 59 * j / 4, 84), lw=0.65)
        for j in range(5):
            self.t(443 + 59 * j / 4, 90, str(5 + j) if j < 4 else "9 s", 7.6)
        self.t(465, 101, "24 × 8" if self.i == 2 else "24 × 24", 8.1, True)
        self.t(465, 112, "Direct IDs" if self.i == 2 else "≤ 1 ID / chunk", 7.9)
        self.arrow((420, 65), (428, 65))
        self.arrow((465, 118), (465, 149), (381, 149), (381, 166))

    def asr(self):
        self.t(26, 174, "Shared", 8.7, True)
        self.t(26, 184, "ASR", 8.7, True)
        self.arrow((54, 179), (64, 179))
        self.block(64, 166, 70, 26, "Mic 1 log-Mel", ICE, "24 × 128")
        self.arrow((134, 179), (147, 179))
        self.block(147, 166, 81, 26, "FastConformer", ICE, "3 × 1,024")
        self.arrow((228, 179), (241, 179))
        self.block(241, 166, 63, 26, "RNN-T", ICE, "3 × 640")
        self.arrow((304, 179), (339, 179))
        self.t(321, 171, "“wait”", 8.6)
        self.block(339, 166, 84, 26, "Speaker vote", SAND, "240 ms at t − 400 ms")
        self.arrow((423, 179), (438, 179))
        self.box(438, 166, 65, 26, self.tint, r=4, edge=self.c)
        self.t(
            470.5,
            179,
            self.word[self.key] + "   ·   " + self.word["word"],
            9.5,
            True,
            self.c,
        )
        self.t(419, 157, "Activity history", 7.8)

    def identity(self):
        self.t(313, 36, "CLS readout" if not self.i else "Block 15 tap", 8.7, True)
        self.t(313, 48, "2 × (dense + ReLU)" if not self.i else "Mean of T tokens", 7.9)
        self.tokens(288, 59, 50, 12, 7)
        self.t(313, 82, "256-D vector" if not self.i else "512-D vector", 8.2, True)
        self.t(313, 93, "Pool ≤ 4 vectors" if not self.i else "Probe only, T = 3", 7.9)
        self.arrow((265, 65), (287, 65))
        self.arrow((339, 65), (355, 65))
        self.box(355, 30, 65, 69, r=6)
        self.t(387.5, 40, "Clustering", 8.5, True)
        for x, y, k in [(371, 59, 0), (400, 55, 1), (390, 71, 2)]:
            self.ax.add_patch(
                Ellipse(
                    (x, y),
                    21,
                    13,
                    angle=-21,
                    fc=shade(self.c, 0.085),
                    ec=self.c,
                    lw=0.6,
                    ls=(0, (2, 1.6)),
                    zorder=4,
                )
            )
            for dx, dy in [(-5, 3), (4, -3), (1, 2), (-3, -1), (6, 0)]:
                self.dot(x + dx, y + dy, 1.15, self.c)
        self.t(387.5, 89, "Cosine " + ("0.85" if not self.i else "0.976"), 8.1)
        self.arrow((388, 118), (388, 99), dash=True)

    def vad(self):
        self.t(233, 102, "L × 256", 8.1, True)
        self.dot(54, 131)
        self.arrow((54, 131), (66, 131))
        self.box(66, 114, 103, 34, r=4)
        x, y = 85, 139
        for j in range(5):
            a = -np.pi / 2 + (j - 2) * 0.49
            v = np.array([np.cos(a), np.sin(a)])
            self.ax.add_patch(
                Ellipse(
                    np.array([x, y]) + 9 * v,
                    19,
                    4.4,
                    angle=np.degrees(a),
                    facecolor=shade(self.c, 0.32),
                    edgecolor=self.c,
                    lw=0.65,
                    zorder=4,
                )
            )
        self.dot(x, y, 2)
        self.t(131, 126, "Delay and sum", 8.3, True)
        self.t(131, 137, "B × 3,840", 8)
        self.arrow((169, 131), (182, 131))
        self.block(182, 118, 69, 26, "Silero VAD", MINT, "24 × B")
        self.arrow((251, 131), (264, 131))
        self.block(264, 118, 77, 26, "Max + hold", MINT, "0.30 / 0.15")
        self.arrow((341, 131), (355, 131))
        self.block(355, 118, 65, 26, "Speech gate", SAND, "24 frames")
        self.t(
            204,
            156,
            "B = 11 linear, 12 circular or 10 seat beams   ·   64 + 512 samples per VAD step",
            7.85,
        )

    def acoustic(self):
        self.t(234, 102, "T × 512", 8.1, True)
        self.t(107, 117, "Recent chunks", 8.35, True)
        for i in range(6):
            self.box(
                68 + 16 * i, 125, 13, 10, shade(self.c, 0.14 + 0.11 * i), 1, edge=self.c
            )
        self.t(116, 144, "T = 3–18 tokens", 8.1)
        self.t(116, 155, "0.24–1.44 s, no cache", 7.9)
        self.arrow((161, 130), (169, 130), (169, 105))
        self.arrow((275, 65), (275, 109), (207, 109), (207, 118))
        self.dot(275, 65)
        self.block(189, 118, 76, 26, "Blocks 16–31", self.tint, "Final LN")
        self.arrow((265, 131), (277, 131))
        self.block(277, 118, 67, 26, "Activity head", MINT, "8T × 8")
        self.arrow((344, 131), (355, 131))
        self.block(355, 118, 65, 26, "Speech gate", SAND, "Max σ ≥ 0.5")
        self.t(267, 156, "Use the newest 24 frames", 7.9)

    def context(self):
        self.arrow((265, 65), (290, 65))
        self.block(290, 50, 60, 30, "Activity head", MINT, "8L × 8 logits")
        self.t(320, 38, "All tokens", 8.3, True)
        self.arrow((350, 65), (361, 65))
        self.block(361, 50, 59, 30, "Sigmoid", self.tint, "σ ≥ 0.5")
        self.t(390, 38, "Latest 24", 8.3, True)
        self.dot(278, 65)
        self.arrow((278, 65), (278, 103), (300, 103))
        self.tokens(301, 98, 46, 10, 7)
        self.t(324, 88, "Mean of last 3", 7.8)
        self.t(325, 116, "512-D probe", 8.2, True)
        self.t(234, 102, "L × 512", 8.1, True)
        self.dot(355, 65)
        self.arrow((355, 65), (355, 133), (250, 133))
        self.t(302, 126, "Update with logits", 8.0)
        self.box(65, 111, 185, 46, r=6)
        self.t(109, 120, "Arrival-order cache", 8.1, True)
        self.t(211, 120, "FIFO queue", 8.2, True)
        self.tokens(75, 128, 66, 10, 9, self.c)
        self.tokens(182, 128, 58, 10, 8, "#5079A5")
        self.arrow((181, 133), (142, 133))
        self.t(161, 126, "222", 7.65, True)
        self.t(109, 148, "A ≤ 264", 7.9)
        self.t(211, 148, "F ≤ 264", 7.9)
        self.arrow((191, 111), (191, 70))
        self.t(302, 147, "Top-k on cache overflow", 8)
        self.t(236, 27, "L = A + F + 3", 8.05)

    def addition(self, x, y):
        self.ax.add_patch(Circle((x, y), 5.4, fc="white", ec=INK, lw=0.8, zorder=5))
        self.t(x, y, "+", 10, True)

    def transformer(self):
        self.box(3, 201, 300, 92, r=7)
        s = self.i == 0
        n = "T" if self.i == 1 else "L"
        self.t(
            12,
            212,
            "Transformer block   × " + ("5" if s else "31"),
            9,
            True,
            self.c,
            "left",
        )
        self.t(294, 212, "Post-norm" if s else "Pre-norm", 8.3, True, ha="right")
        y = 245
        if s:
            self.arrow((11, y), (31, y))
            self.block(31, 231, 85, 28, "Self-attention", ICE, "Q, K, V   L × 4 × 256")
            self.arrow((116, y), (124, y))
            self.addition(130, y)
            self.arrow((136, y), (145, y))
            self.block(145, 231, 25, 28, "LN", LILAC)
            self.arrow((170, y), (187, y))
            self.block(187, 231, 58, 28, "ReLU FFN", ROSE, "256 → 256")
            self.arrow((245, y), (253, y))
            self.addition(259, y)
            self.arrow((265, y), (273, y))
            self.block(273, 231, 22, 28, "LN", LILAC)
            skips = [(20, 130), (178, 259)]
        else:
            self.arrow((11, y), (28, y))
            self.block(28, 231, 21, 28, "LN", LILAC)
            self.arrow((49, y), (58, y))
            self.block(
                58, 231, 85, 28, "RoPE attention", ICE, "Q, K, V   " + n + " × 8 × 64"
            )
            self.arrow((143, y), (151, y))
            self.addition(157, y)
            self.arrow((163, y), (181, y))
            self.block(181, 231, 22, 28, "LN", LILAC)
            self.arrow((203, y), (212, y))
            self.block(212, 231, 60, 28, "GELU FFN", ROSE, "512 → 2,048")
            self.arrow((272, y), (282, y))
            self.addition(288, y)
            skips = [(19, 157), (172, 288)]
        for a, b in skips:
            self.dot(a, y, 1.3)
            self.arrow((a, y), (a, 223), (b, 223), (b, 239))
        self.t(
            153,
            270,
            "4 heads   ·   Projection 1,024 → 256   ·   FFN 256 → 256 → 256"
            if s
            else "8 heads   ·   Projection 512 → 512   ·   FFN 512 → 2,048 → 512",
            8,
        )
        self.t(
            153,
            283,
            "L = 33C + 1   ·   232 or 265 tokens   ·   output L × 256"
            if s
            else "Rotary positions on Q and K   ·   block output " + n + " × 512",
            8,
        )

    def details(self):
        self.box(310, 201, 194, 92, r=7)
        if not self.i:
            self.t(320, 212, "Spatial patch construction", 9, True, self.c, "left")
            self.t(407, 226, "C × (160 past + 3,840 current samples)", 8.1)
            self.block(319, 235, 64, 27, "STFT", ICE, "C × 129 × 33")
            self.arrow((383, 248.5), (396, 248.5))
            self.block(396, 235, 98, 27, "Magnitude + phase", LILAC, "33C × 258")
            self.t(407, 272, "Microphone encoding   C × 3 → C × 256", 8)
            self.t(407, 283, "Repeat 33 times per mic before addition", 8)
        else:
            n = "T" if self.i == 1 else "L"
            self.t(320, 212, "Speaker activity head", 9, True, self.c, "left")
            self.t(
                407, 226, "Final LN   " + n + " × 512   →   Linear   " + n + " × 192", 8
            )
            self.block(319, 235, 85, 27, "Conv 1D, k = 3", MINT, "192" + " → 1,536")
            self.arrow((404, 248.5), (416, 248.5))
            self.block(416, 235, 78, 27, "Subpixel × 8", MINT, "8" + n + " × 192")
            self.t(407, 272, "ReLU → Linear (192) → ReLU → Linear (8)", 8)
            self.t(407, 283, "8" + n + " × 8 logits   →   24 × 8 current scores", 8)

    def draw(self, title):
        self.title(title)
        self.mic()
        self.features()
        self.encoder()
        if self.i == 2:
            self.context()
        else:
            self.identity()
            if self.i == 1:
                self.acoustic()
            else:
                self.vad()
        self.output()
        self.asr()
        self.transformer()
        self.details()


def diagram(index, canvas, txt, export, C, LABEL):
    ax = canvas(296)
    plot = Diagram(index, ax, txt, C[index])
    plot.draw(LABEL[index])
    export(ax.figure, "architecture", plot.key + "_model_architecture")
