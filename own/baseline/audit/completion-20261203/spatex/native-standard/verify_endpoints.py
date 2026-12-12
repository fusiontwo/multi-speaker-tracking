"""Read the native scene-level returns, independently reaggregate the four matched arms."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
COR=ROOT/'audit/spatex-full-pair-training/direction/corrected'

def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    standard=Path(read(HERE/'result.json')['receipt'])
    run=COR/read(COR/'status.json')['attempt']
    roster=read(COR/'preflight.json')['groups']['heldout']['rows']
    expected=read(standard)['endpoints']
    assert len({r['mix'] for r in roster})==len(roster)==16
    report={}
    for arm,metrics in expected.items():
        src=standard if arm=='standard' else run/f'eval-{arm}-heldout/done.json'
        record=read(src)
        scenes=[]
        for row,meta in zip(record['rows'],roster,strict=True):
            assert row['dataset_index']==meta['i'] and row['mix']==meta['mix']
            assert meta['power'][0]!=meta['power'][1]
            quiet=min(range(2),key=meta['power'].__getitem__)
            targets=[]
            for i in range(2):
                cue=row['cues'][str(i)]
                assert cue['cue']==meta['cue_hashes'][i]
                values=cue['si_snr']
                assert all(math.isfinite(v) for v in values)
                assert math.isclose(values[i]-row['baseline'][i],cue['si_snri'][i],abs_tol=1e-8)
                targets.append(dict(preferred=values[i]>values[1-i],target=values[i],interferer=values[1-i],
                                    third=values[2],gain=cue['si_snri'][i]))
            scenes.append(dict(scene=meta['i'],mixture=row['mix'],quiet_target=quiet,requests=targets,
                               quiet=targets[quiet]['preferred'],joint=all(t['preferred'] for t in targets)))
        counts={key:sum(row[key] for row in scenes) for key in ('quiet','joint')}
        assert counts=={key:metrics['requested'][key] for key in counts}
        for i,key in enumerate(('normal','switched')):
            assert sum(row['requests'][i]['preferred'] for row in scenes)==metrics['requested'][key]
        assert metrics['zero']['joint']==0
        report[arm]=dict(measurement_sha256=digest(src),weights_sha256=record['weights_sha256'],
                         counts=counts, mean_requested_si_snr=[mean(s['requests'][i]['target'] for s in scenes) for i in range(2)],
                         mean_interferer_si_snr=[mean(s['requests'][i]['interferer'] for s in scenes) for i in range(2)],
                         scenes=scenes)
    assert report['release85']['counts']=={'quiet':15,'joint':15}
    paired={}
    for measure in ('quiet','joint'):
        tally={}
        for before,after in zip(report['paired']['scenes'],report['corrected']['scenes'],strict=True):
            assert before['mixture']==after['mixture']
            label=f"{int(before[measure])} to {int(after[measure])}"
            tally.setdefault(label,[]).append(before['scene'])
        paired[measure]=tally
    result=dict(arms=report,paired_to_corrected=paired,evaluator_sha256=digest(Path(__file__)),
                roster_sha256=digest(COR/'preflight.json'))
    out=HERE/'four-arm-readback.json'
    tmp=out.with_suffix('.pending')
    tmp.write_text(json.dumps(result,indent=1)+'\n')
    tmp.replace(out)
    print({m:{k:len(v) for k,v in t.items()} for m,t in paired.items()})

if __name__=='__main__':
    main()
