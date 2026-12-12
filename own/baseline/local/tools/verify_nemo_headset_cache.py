"""Verify the restored 80 local headset mixes against the preserved 160-session input audit."""
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parents[1]
data = (base / ".artifacts/data").resolve()


def verify():
    protocol = json.loads((base / "evidence/inputs/nemo-nsf-mhm-protocol.json").read_bytes())
    manifest = data / "nemotron-eval/mhm.json"
    if not manifest.is_file():
        return False
    sessions = json.loads(manifest.read_bytes())
    expected = {uid: row for row in protocol["rows"] for uid in row["sessions"]}
    if len(sessions) != 160 or {row["session"] for row in sessions} != expected.keys():
        return False
    verified = set()
    for row in sessions:
        original = expected[row["session"]]
        path = data / "nsf-close/mixed" / (original["meeting"] + ".flac")
        if (row["condition"] != "nsf-mhm" or Path(row["file"]).resolve() != path.resolve()
                or row["frames"] != original["frames"] or row["sha256"] != original["mix_sha256"]):
            return False
        if path not in verified:
            if not path.is_file():
                return False
            with path.open("rb") as audio:
                if hashlib.file_digest(audio, "sha256").hexdigest() != row["sha256"]:
                    return False
            verified.add(path)
    return len(verified) == 80


if __name__ == "__main__":
    if not verify():
        raise SystemExit("Headset inputs require restoration or manifest repair.")
    print("Verified 80 restored FLAC files and 160 session mappings.", flush=True)
