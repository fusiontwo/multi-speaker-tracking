"""Check whether the published LOCATA recording count alone explains the static-score gap."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

import numpy as np
import requests


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
inputs = base/'evidence/inputs'
cache = root/'docs/phase-author-assets'
paper_url = 'https://raw.githubusercontent.com/mlresearch/v306/main/assets/dementyev26a/dementyev26a.pdf'
paper_sha = '8b40fc3dad005d053f78f32031bcbfe9c3d8e6b475c1ec9658b55e96db27084f'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def comparison(rows):
    result = []
    for split in ('dev','eval'):
        selected = [r for r in rows if r['source'].startswith(split+'/')]
        n = sum(r['evaluated_centers'] for r in selected)
        result.append((sum(r['external_vad_error_sum'] for r in selected)/n,
                       100*sum(r['external_vad_correct'] for r in selected)/n))
    return dict(MAE=statistics.mean(x for x,_ in result),Acc10=statistics.mean(y for _,y in result))


def main():
    cache.mkdir(exist_ok=True)
    pdf = cache/'pdf'
    if not pdf.exists():
        response = requests.get(paper_url,timeout=90)
        response.raise_for_status()
        assert hashlib.sha256(response.content).hexdigest()==paper_sha
        pdf.write_bytes(response.content)
    assert sha(pdf)==paper_sha
    text = subprocess.check_output(['pdftotext','-raw',pdf,'-'],text=True)
    assert 'containing 16 recordings for task 1 and 14 for task 2.' in text
    assert '7.44° 86.96 %' in text and 'non-overlapping audio frames where speech is detected' in text
    proof = read(inputs/'phase-locata-centroid-control.json')
    runs = [root/'outputs'/r['name']/'single-active-centroid-clock-diagnostic.json' for r in proof['runs']]
    assert [sha(p) for p in runs]==[r['scores']['single-active-centroid-clock']['sha256'] for r in proof['runs']]
    rows = read(runs[0])['per_recording']
    assert rows==read(runs[1])['per_recording'] and comparison(rows)['MAE']==proof['runs'][0]['scores']['single-active-centroid-clock']['averages']['external_vad_37_class_MAE_deg']
    roster = [r['source'] for r in rows]
    assert Counter(Path(p).parts[1] for p in roster)=={'task1':16,'task2':15}
    candidates = [p for p in roster if '/task2/' in p]
    assets = {row['file']:row['sha256'] for row in read(root/'data/locata/manifest.json')}
    sensitivity = []
    for p in candidates:
        folder = (root/'data/locata'/p).parent
        tracks = []
        for path in sorted(folder.glob('VAD_benchmark2_*.txt')):
            digest = sha(path)
            assert assets[str(path.relative_to(root/'data/locata'))]==digest
            mask = np.loadtxt(path,skiprows=1,dtype=np.int8)
            assert mask.max()==1 and mask.min()==0
            tracks.append(dict(source=path.stem.removeprefix('VAD_benchmark2_'),sha256=digest,active_samples=int(mask.sum())))
        assert len(tracks) in (2,3,4)
        result = comparison([r for r in rows if r['source']!=p])
        sensitivity.append(dict(omitted=p,source_tracks=tracks,remaining_recordings=30,diagnostic=result))
    targets = {'MAE':7.44,'Acc10':86.96}
    counts = {k:sum(abs(r['diagnostic'][k]-v)<=0.10 for r in sensitivity) for k,v in targets.items()}
    counts['both'] = sum(all(abs(r['diagnostic'][k]-v)<=0.10 for k,v in targets.items()) for r in sensitivity)
    result = dict(paper=paper_url,paper_sha256=paper_sha,paper_tasks=[16,14],available_tasks=[16,15],
                  split_weighting='equal dev and eval; one valid active source at window center',
                  available_task2_active_tracks=Counter(len(r['source_tracks']) for r in sensitivity),
                  published=targets,absolute_tolerance=.10,candidate_counts_within_tolerance=counts,
                  scope='Exhaustive exclusion diagnostic, without changing the mask or choosing a subset for evaluation.',
                  canonical_inputs_sha256=[sha(p) for p in runs],leave_one_out=sensitivity)
    (inputs/'phase-static-roster-control.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['available_task2_active_tracks'],counts)


if __name__=='__main__':
    main()
