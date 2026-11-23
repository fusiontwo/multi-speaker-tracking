"""Rerun organizer ASR on the first and last paired crop of a frozen independent meeting."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.io import digest, read_jsonl
from experiments.notsofar_adapted_separation import native_asr, HASH


def main(output):
    base=Path('results/metrics/baseline_qualification/mca_spatial_repair/MTG_32264')
    protocol=json.loads((base/'protocol.json').read_text())
    cases=[]
    for side in ('raw','separated'):
        directory=base/'rttm_asr'/side
        rows=read_jsonl(directory/'inputs.jsonl')
        for idx in (0,len(rows)-1):
            row=rows[idx]
            archived=json.loads((directory/f'recognized_{idx}.json').read_text())
            assert archived['wav_sha256']==digest(row['file'])
            cases.append((side,idx,row,archived))
    with TemporaryDirectory(dir='/dev/shm') as tmp:
        files=[Path(row['file']) for _,_,row,_ in cases]
        speakers=[row['speaker'] for _,_,row,_ in cases]
        native_asr(files,speakers,Path(tmp),'MTG_32264_mc_plaza_0',protocol)
        results=[]
        for j,(side,idx,row,archived) in enumerate(cases):
            words=json.loads((Path(tmp)/f'recognized_{j}.json').read_text())['words']
            assert words==archived['words'],(side,idx)
            results.append(dict(side=side,crop=idx,wav_sha256=row['sha256'],word_timings=words))
    output.write_text(json.dumps(dict(asr=HASH,crops=results),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    main(p.parse_args().output)
