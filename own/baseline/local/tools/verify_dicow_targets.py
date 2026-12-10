"""Read the paper, checkpoint card and public EMMA tables for the two single-channel tasks."""
from datetime import datetime, timezone
from hashlib import sha1, sha256
from html import unescape
import json
import re

import requests

from dicow_runs import base, conditions, root

paper = root / "docs/dicow.txt"
pattern = r"^[ \t]*(?:\+ augmentations \[DiCoW v3\.3\]|DiCoW v3\.3)[ \t]+((?:\d+\.\d+[ \t]+){9}\d+\.\d+)[ \t]*$"
tables = [[float(v) for v in row.split()] for row in re.findall(pattern, paper.read_text(), re.MULTILINE)]
paper_order = ("nsf", "ami-sdm", "ami-ihm", "lsmix-1", "lsmix-2", "lsmix-3",
               "libri2-both", "libri2-clean", "libri3-both", "libri3-clean")
assert len(tables) == 2
by_dataset = {key: [oracle, diar] for _, key, _, oracle, diar, _ in conditions}
assert [by_dataset[k] for k in paper_order] == [list(v) for v in zip(*tables, strict=True)]
lock = json.loads((base / "locks/hub.json").read_text())["dicow"]
card = (root / "models/dicow/README.md").read_bytes()
blob = b"blob " + str(len(card)).encode() + b"\0" + card
assert sha1(blob).hexdigest() == lock["files"]["README.md"]["blob"]
card_row, = (line for line in card.decode().splitlines() if line.startswith("| **AMI (SDM)**"))
sdm_card = float(re.findall(r"(\d+\.\d+)%", card_row)[-1])
space = json.loads((base / "locks/dicow-emma-reference.json").read_text())
site = "https://but-fit-emma-leaderboard.hf.space"
session = requests.Session()
metadata = session.get("https://huggingface.co/api/spaces/" + space["repo"], timeout=30)
metadata.raise_for_status()
revision = metadata.json()["sha"]
config = session.get(site + "/config", timeout=30)
config.raise_for_status()
layout = config.json()
endpoint = site + layout["api_prefix"] + "/call/get_leaderboard_df"
public = {}
for task in ("single_channel_gt_diar", "single_channel_real_diar"):
    query = session.post(endpoint, json={"data": [task]}, timeout=30)
    query.raise_for_status()
    response = session.get(endpoint + "/" + query.json()["event_id"], timeout=60)
    response.raise_for_status()
    values = [json.loads(l[6:]) for l in response.text.splitlines() if l.startswith("data: [")]
    table = values[-1][0]
    ids = [unescape(re.sub(r"<[^>]+>", "", row[0])) for row in table["data"]]
    public[task] = dict(headers=table["headers"], model_ids=ids, values=table["data"],
                        returned_table_sha256=sha256(json.dumps(table, sort_keys=True).encode()).hexdigest())
data = dict(paper="https://arxiv.org/abs/2601.19194v1", paper_pdf_sha256=sha256((root/"docs/dicow.pdf").read_bytes()).hexdigest(),
            paper_table_1={k: dict(oracle_tcpwer=o, diarizen_tcpwer=d) for k, (o, d) in by_dataset.items()},
            checkpoint_card="https://huggingface.co/" + lock["id"] + "/blob/" + lock["revision"] + "/README.md",
            checkpoint_card_ami_sdm_diarizen_tcpwer=sdm_card, checkpoint_card_sha256=sha256(card).hexdigest(),
            leaderboard="https://huggingface.co/spaces/" + space["repo"], leaderboard_revision=revision,
            utc=datetime.now(timezone.utc).isoformat(), public_tables=public)
target = base / "evidence/inputs/dicow-published-targets.json"
target.write_text(json.dumps(data, indent=2) + "\n")
print("AMI SDM", by_dataset["ami-sdm"][1], sdm_card, {k: v["model_ids"] for k, v in public.items()})
