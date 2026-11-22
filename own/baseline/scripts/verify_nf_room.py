"""Replay the published room generator from original solo samples and compare every PCM file."""
import gzip
import json
from pathlib import Path
from evaluation.io import digest
from experiments.mca_near_field_render import OUT,ROOT,render
from scripts.serial_experiments import save


def main():
    parent=OUT/'rounds/0000/0000.json';prior=json.loads(parent.read_text())
    source=json.loads((ROOT/'catalog.json').read_text())['sources']
    src={r['utterance_id']:r for r in source}
    checks={}
    for uid,_ in prior['inputs']:
        r=src[uid];p=ROOT/'source_receipts'/(r['sha256']+'.json')
        checks[uid]=json.loads(p.read_text())['clips'][uid]
    scene=json.loads(gzip.decompress((ROOT/'rounds/0000.json.gz').read_bytes()))[0]
    again=render(scene,0,0,src,checks,False)
    for key in ['waveform_sha256','room_parameters','samples','inputs','early_sum_residual_norm_ratio']:
        if prior[key]!=again[key]:raise ValueError('Cold native replay differs: '+key)
    save(OUT/'original_replay.json',dict(parent_sha256=digest(parent),files=again['waveform_sha256'],samples=again['samples'],
        seconds=again['wall_s'],room=again['room_parameters'],build_sha256=digest('results/logs/jsalt_nf_build.json'),
        scope='Separately launched original simulator subprocess after recompiling the preserved RIR library. All mixture and early-image byte hashes matched.'))


if __name__=='__main__':
    main()
