"""Inventory actual captures and hash original inputs/results/final sources."""
import csv,hashlib,json
from common import R,dump

def main():
    rows=[]
    for p in sorted((R/'results').glob('*/run.json')):
        j=json.loads(p.read_text());raw=__import__('pathlib').Path(j.get('raw',''))
        if not raw.is_file():continue
        m=json.loads((raw.parents[1]/'metadata.json').read_text());label=p.parent.name;notes=[]
        if label.startswith('native_') and j.get('errors'):notes.append('Historical drain cleanup error preserved; audio submission and detection are separately reported.')
        if label=='usbfs_pair_32k':notes.append('Readback gate aborted before any PCM payload; background recording only.')
        rows.append(dict(experiment=label,kind='physical engineering diagnostic',recording=str(raw),duration_s=m['duration_seconds'],frames_per_channel=m['frames'],channels=m['channels'],sample_rate=m['sample_rate'],result=str(p),notes='; '.join(notes)))
    with (R/'experiments/experiment_manifest.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    files=[]
    for folder in ['src','src_revisions','bin','vendor','data','results','plots']:
        for p in sorted((R/folder).rglob('*')):
            if not p.is_file() or '__pycache__' in p.parts or p.name=='READY':continue
            if p.suffix=='.wav' and any(x in p.parts for x in ['mono','playback']):continue
            h=hashlib.sha256()
            with p.open('rb') as f:
                for b in iter(lambda:f.read(1048576),b''):h.update(b)
            files.append(dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest()))
    with (R/'experiments/artifact_hashes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['path','bytes','sha256']);w.writeheader();w.writerows(files)
    print('Physical capture records',len(rows),'hashed artifacts',len(files))

if __name__=='__main__':main()
