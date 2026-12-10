"""Export additional digits from DiariZen's own scorer for existing complete raw runs."""
import json
from pathlib import Path
import re
import subprocess

base = Path(__file__).resolve().parents[1]
root = (base/".artifacts").resolve()
source = root/"src/diarizen"
for score in sorted((root/"outputs").glob("diarizen*/dscore.txt")):
    folder = score.parent
    exact = folder/"dscore-precise.txt"
    found = re.search(r"^\*+ OVERALL \*+\s+([\d.]+)", score.read_text(), re.M)
    if not found or exact.exists() or len(found[1].partition(".")[2]) > 5:
        continue
    log = root/"logs"/(folder.name+".log")
    if not log.is_file():
        continue
    logtext = log.read_text(errors="replace")
    match = re.search(r"/env/(diarizen[-\w]*)/lib/python", logtext)
    if not match:
        continue
    name = folder.name
    if "alimeeting" in name:
        dataset = "AliMeeting"
    elif "aishell4" in name:
        dataset = "AISHELL4"
    elif "sdm" in name:
        dataset = "AMI"
    else:
        continue
    refs = source/"recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test"/dataset/"rttm"
    records = json.loads((folder/"recordings.json").read_text())
    assert len(records) == len({r["uri"] for r in records}) == (16 if dataset=="AMI" else 20)
    py = root/"env"/match[1]/"bin/python"
    cmd = [str(py), str(source/"dscore/score.py"), "-r", str(refs), "-s",
           *[str(folder/(r["uri"]+".rttm")) for r in sorted(records,key=lambda r:r["uri"])],
           "--collar", "0", "--n_digits", "15"]
    tmp = exact.with_suffix(".partial")
    with tmp.open("w") as out:
        subprocess.run(cmd, stdout=out, check=True)
    value = re.search(r"^\*+ OVERALL \*+\s+([\d.]+)", tmp.read_text(), re.M)
    assert value and abs(float(value[1])-float(found[1])) <= 0.0000051
    tmp.replace(exact)
    print(folder.name, found[1], value[1], flush=True)
