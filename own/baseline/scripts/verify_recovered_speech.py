"""Exercise both official splits and original split roles through byte-verified recovery."""
import hashlib
import json
from pathlib import Path
from baselines.spatialnet.verified_source import DATA, ORIGINAL, VerifiedSpeech, original_hashes
from evaluation.io import digest

OUT=Path('results/logs/spatialnet_verified_readthrough.json')


def main():
    inventory=json.loads((DATA/'librispeech_inventory.json').read_text())
    hashes=original_hashes()
    selected=[next(row for row in inventory['rows'] if row['role']==role and row['subset']==subset)
              for role in ['train','dev'] for subset in ['train-clean-100','train-clean-360']]
    stream=VerifiedSpeech(selected,inventory['repository'],inventory['revision'],hashes)
    records=[]
    for i,row in enumerate(selected):
        blob=stream.fetch(i)
        if stream[i].read()!=blob:
            raise ValueError('Cached byte mismatch')
        records.append(dict(id=row['id'],role=row['role'],subset=row['subset'],bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest()))
        print(records[-1],flush=True)
    OUT.write_text(json.dumps(dict(records=records,accessible_source_ids=len(hashes),mode_counts=stream.read_counts,
        archival_original=digest(ORIGINAL),transport=digest('baselines/spatialnet/verified_source.py'),
        scope='Four selected reads; the complete source-ID and tar SHA inventory is available. Each subsequently sampled FLAC is accepted only with matching original bytes.'),indent=2)+'\n')


if __name__=='__main__':
    main()
