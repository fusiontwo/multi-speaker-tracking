"""Verify the frozen subgroup from its blind inputs before joining predictions."""
import hashlib
import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent

def load_membership(blind):
    receipt = json.loads((HERE/"receipt.json").read_text())
    path = HERE/"membership.csv"
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    if sha(path)!=receipt["sha256"]:
        raise ValueError("Frozen linguistic proxy labels differ")
    for name,p in [("blind_review.csv",blind),("method.json",HERE/"method.json"),("measure.py",HERE/"measure.py")]:
        if sha(p)!=receipt["inputs"][name]: raise ValueError(f"Proxy input mismatch: {name}")
    frame=pd.read_csv(path)
    keys=["meeting_id","utterance_id"]
    original=pd.read_csv(blind,usecols=keys)
    if not frame[keys].equals(original[keys]) or frame[keys].duplicated().any() or len(frame)!=receipt["n"]:
        raise ValueError("Incomplete or misaligned proxy labels")
    if not frame.linguistic_ambiguity_proxy.isin([0,1]).all(): raise ValueError("Invalid flag")
    return frame[keys+["linguistic_ambiguity_proxy"]]
