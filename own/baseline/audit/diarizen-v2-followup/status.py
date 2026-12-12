"""Read the paired job's receipts and latest native progress without starting the service."""
import json
from pathlib import Path
import subprocess

OUT = Path(__file__).resolve().parent / "full-meeting"
UNIT = "diarizen-v2-aishell4-full-cpu.service"


def read(path):
    return json.loads(path.read_bytes())


def main():
    reg = read(OUT / "preregistration.json")
    print(subprocess.run(["systemctl", "--user", "show", UNIT, "-p", "ActiveState", "-p", "NRestarts",
                          "-p", "MemoryCurrent", "-p", "MemoryPeak", "-p", "InvocationID"],
                         capture_output=True, text=True).stdout.strip())
    counts = {"release": 0, "comparison": 0}
    for uid in reg["run_order"]:
        for side in counts:
            dest = OUT / uid / side
            scored = dest / "score.json"
            if scored.exists():
                counts[side] += 1
                continue
            attempts = sorted(dest.glob("attempt-*"))
            if attempts:
                last = attempts[-1]
                progress = last/"progress.json"
                print(uid, side, last.name, read(progress) if progress.is_file() else "model startup")
    print("Scored recordings", counts, "of", len(reg["rows"]), "per environment")
    print((OUT / "per-record.tsv").read_text(), end="")
    if (OUT/"complete.json").exists():
        for side, value in read(OUT/"complete.json")["pooled"].items():
            print(side, "pooled DER %", value["DER_percent"])


if __name__ == "__main__":
    main()
