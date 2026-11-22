"""Preserve the exact native FLAC and DNS inputs that would otherwise disappear on reboot."""
import argparse
from pathlib import Path
import json,shutil
from evaluation.io import digest,read_jsonl
from scripts.serial_experiments import save

BASE=Path('results/metrics/four_model_validation/patse')
ARCHIVE=Path('data_external/four_model_patse_sources')
RAM=Path('/dev/shm/four_model_patse')

def copy_verified(source,dest,expected):
    if not dest.exists():
        if digest(source)!=expected:raise ValueError('Changed source '+str(source))
        dest.parent.mkdir(exist_ok=True,parents=True)
        temp=dest.with_suffix(dest.suffix+'.tmp');shutil.copyfile(source,temp);temp.replace(dest)
    if digest(dest)!=expected:raise ValueError('Changed copy '+str(dest))

def main(mode):
    if mode=='restore':
        manifest=json.loads((BASE/'source_cache.json').read_text())
        for rel,p in manifest['sources'].items():
            copy_verified(Path(p['stored']),RAM/rel,p['sha256'])
        return
    ids=set(sum(json.loads((BASE/'plan.json').read_text())['rooms'].values(),[]))
    rows=[r for r in read_jsonl('data_external/patse_simulation/scenes.jsonl') if r['session'] in ids]
    paths={p.name:p for root in [Path('/dev/shm/multispeaker_spatialnet_first_epoch'),RAM,*Path('data_external/spatialnet_original/audio_cache').iterdir()] for p in root.glob('*.flac')}
    out={}
    for r in rows:
        for sp in r['speakers']:
            for e in sp['events']:
                p=Path(e['path']);rel=p.name
                if rel in out:continue
                source=p if p.is_file() else paths[rel]
                dest=ARCHIVE/rel if source.is_relative_to('/dev/shm') else source
                copy_verified(source,dest,e['sha256'])
                out[rel]=dict(stored=str(dest),sha256=e['sha256'])
        h=json.loads((BASE/(r['session']+'_render.json')).read_text())['noise_sha256']
        rel='noise/'+h+'.wav';copy_verified(RAM/rel,ARCHIVE/rel,h)
        out[rel]=dict(stored=str(ARCHIVE/rel),sha256=h)
    save(BASE/'source_cache.json',dict(plan=digest(BASE/'plan.json'),sources=out,locally_archived_bytes=sum(p.stat().st_size for p in ARCHIVE.rglob('*') if p.is_file())))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['preserve','restore']);main(ap.parse_args().stage)
