"""Incremental two-column output. The final word can still acquire wordpieces."""

import csv
from datetime import datetime
from pathlib import Path
import re
from tools.paths import ROOT


class TurnLogs:
    def __init__(self, names, directory=ROOT / "logs"):
        self.directory = Path(directory)
        self.directory.mkdir(exist_ok=True, parents=True)
        self.files, self.writers = {}, {}
        self.cursor = {name: 0 for name in names}
        self.pending = {name: [] for name in names}
        old = [self.directory / f"{n}_log.csv" for n in names]
        # Move the matching metadata and feature files along with the CSVs.
        if (self.directory / "run.json").exists():
            old = list(self.directory.glob("*_log.csv"))
        old += [
            self.directory / file
            for file in (
                "activity.npz",
                "representations.npz",
                "run.json",
                "words.csv",
                "times.npz",
            )
        ]
        if any(p.exists() for p in old):
            archive = self.directory / datetime.now().strftime(
                "previous_%Y%m%d_%H%M%S_%f"
            )
            archive.mkdir()
            for p in old:
                if p.exists():
                    p.rename(archive / p.name)
        for name in names:
            f = (self.directory / f"{name}_log.csv").open(
                "x", encoding="utf-8-sig", newline=""
            )
            self.files[name] = f
            self.writers[name] = csv.writer(f)
            self.writers[name].writerow(["화자 ID", "발화내용"])
            f.flush()

    def _emit(self, name):
        row = self.pending[name]
        if row:
            text = " ".join(w[2].strip() for w in row if w[2].strip())
            text = re.sub(r"\s+([.,?!:;])", r"\1", text)
            if text:
                self.writers[name].writerow([row[0][1], text])
                self.files[name].flush()
            row.clear()

    def update(self, name, words, final=False):
        end = len(words) if final else max(0, len(words) - 1)
        row = self.pending[name]
        for i in range(self.cursor[name], end):
            word = words[i]
            if row and (word[1] != row[-1][1] or word[0] - row[-1][0] >= 1.2):
                self._emit(name)
            row.append(word)
            if len(row) >= 36 or re.search(r'[.?!]["’”)]?$', word[2]):
                self._emit(name)
        self.cursor[name] = end
        if final or (
            row
            and words
            and (row[-1][1] != words[-1][1] or words[-1][0] - row[-1][0] >= 1.2)
        ):
            self._emit(name)

    def close(self, transcripts):
        for name, f in self.files.items():
            try:
                self.update(name, transcripts[name].words, final=True)
            finally:
                f.close()
