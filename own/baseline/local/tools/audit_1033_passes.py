"""Reconcile the requested 10:33 PASS population with its verified post-reset raw executions."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from publish_protocol_audit import base, ev, root, reference_commit, FIELDS, packed, read, write

def sha(p):
    with p.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    subprocess.run([sys.executable,base/'tools/audit_reference_passes.py'],check=True)
    subprocess.run([sys.executable,base/'tools/compare_dicow_ami_runs.py','ihm','oracle','--native'],check=True)
    prior_file=ev/'inputs/reference-20-raw-executions.json'
    old=read(prior_file)
    lookup={tuple(s[k] for k in FIELDS):s for s in old['units']}
    prefix=subprocess.check_output(['git','rev-parse','--show-prefix'],cwd=base,text=True).strip()
    snap=subprocess.check_output(['git','show',reference_commit+':'+prefix+'evidence/master-evaluation.csv'],cwd=base,text=True)
    passed=[u for u in csv.DictReader(snap.splitlines()) if u['status']=='PASS']
    dicow_file=ev/'inputs/dicow-ami-ihm-oracle-native-paired.json'
    dicow=read(dicow_file)
    units={}
    for unit in passed:
        key=tuple(unit[k] for k in FIELDS)
        uid=key[0]+'-'+hashlib.sha256(packed(key).encode()).hexdigest()[:16]
        if unit['model']=='dicow':
            assert key[2]=='AMI IHM-mix' and key[3].startswith('oracle')
            assert len(dicow['rows'])==16 and len(set(dicow['runs']))==2
            assert all(t['length']==89875 and t['errors']==9871 for t in dicow['totals'])
            units[uid]=dict(key=key,runs=dicow['runs'],score_evidence=str(dicow_file.relative_to(base)),sha256=sha(dicow_file))
        else:
            record=lookup.pop(key)
            pair=ev/'inputs'/record['pair_evidence']
            assert sha(pair)==record['pair_sha256']
            units[uid]=dict(key=key,runs=record['runs'],score_evidence=str(pair.relative_to(base)),sha256=sha(pair))
    assert len(passed)==len(units)==20 and len(lookup)==1
    omitted,=lookup
    assert omitted[0]=='nemotron' and omitted[2]=='NOTSOFAR1 MHM'
    report=dict(baseline_commit=reference_commit,rebuild_commit=old['reset_commit'],historical_execution_evidence_sha256=sha(prior_file),
                prior_withdrawal_already_excluded=omitted,units=units)
    write(ev/'inputs/accepted-1033-raw-executions.json',json.dumps(report,indent=2)+'\n')
    print(len(units),'verified raw-run pairs',flush=True)
if __name__=='__main__':
    main()
