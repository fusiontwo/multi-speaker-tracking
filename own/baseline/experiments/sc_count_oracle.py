"""Post-hoc count intervention using the unchanged original NME CLI.

Only --num_clusters changes. Audio, VAD, x-vectors, cosine scores, automatic
neighbor selection and sklearn random_state remain identical. The reference
count is explicitly oracle information; this is not an inference-time policy.
"""
from pathlib import Path
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from evaluation.io import digest, read_jsonl, write_jsonl

ROOT=Path('results/metrics/sc_count_oracle')
SOURCE=Path('vendor/espnet_libricss/diarization')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run'])
    args=parser.parse_args()
    if args.mode=='prepare':
        ROOT.mkdir(parents=True,exist_ok=False)
        sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
        plan=[]
        for split in ['dev','test']:
            parent=Path(f'results/metrics/espnet_libricss_sc_{split}')
            for i,item in enumerate(json.loads((parent/'input_plan.json').read_text())):
                source=parent/f'{i:03d}'
                count=len({u['speaker'] for u in sessions[item['session']]['utterances']})
                assert count==8
                paths=['scores.ark','reco2utt','absolute_segments','labels','prediction.rttm','metadata.json']
                plan.append(dict(split=split,index=i,input=item,oracle_count=count,source=str(source),
                    source_hashes={p:digest(source/p) for p in paths}))
        assert len(plan)==60
        (ROOT/'plan.json').write_text(json.dumps(plan,indent=2))
        (ROOT/'protocol.json').write_text(json.dumps(dict(
            created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            design='Post-hoc count-only intervention on all 60 recordings; no selection by oracle outcomes',
            change='Original CLI --num_clusters receives GT count8; all other settings unchanged',
            hypothesis='Test whether seven-cluster complete speaker misses disappear with correct count; report any remaining misses and new damage',
            conditioning='oracle_count',deployment_policy=False,
            mapping='Independent optimal session mappings per clustering; IDs have no correspondence across reclustering; these are reference coverage changes, not fixed-ID recovery',
            unchanged_count_control='Recordings with original count8 must have byte-identical labels and RTTM',
            scoring_protocol_sha256=digest('configs/evaluation.json'),plan_sha256=digest(ROOT/'plan.json'),
            source_hashes={str(p):digest(p) for p in [Path(__file__),SOURCE/'spec_clust.py',SOURCE/'make_rttm.py']},
            full_MCA_reproduction=False),indent=2))
        print('Frozen count-only oracle intervention on 60 recordings.')
        return
    protocol=json.loads((ROOT/'protocol.json').read_text())
    assert digest(ROOT/'plan.json')==protocol['plan_sha256']
    for p,h in protocol['source_hashes'].items():assert digest(p)==h
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONHASHSEED':'2026'}
    all_predictions={'dev':[],'test':[]}
    for e in json.loads((ROOT/'plan.json').read_text()):
        source=Path(e['source']);out=ROOT/e['split']/f"{e['index']:03d}"
        out.mkdir(parents=True,exist_ok=False)
        for p,h in e['source_hashes'].items():assert digest(source/p)==h
        commands=[
            [sys.executable,str(SOURCE/'spec_clust.py'),'--num_clusters',str(e['oracle_count']),
             f'ark:{source}/scores.ark',str(source/'reco2utt'),str(out/'labels')],
            [sys.executable,str(SOURCE/'make_rttm.py'),'--rttm-channel','1',
             str(source/'absolute_segments'),str(out/'labels'),str(out/'prediction.rttm')]]
        logs=[]
        for i,command in enumerate(commands):
            begin=time.perf_counter()
            with (out/f'command_{i}.log').open('w') as f:
                result=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT)
            logs.append(dict(command=command,returncode=result.returncode,seconds=time.perf_counter()-begin))
            (out/'commands.json').write_text(json.dumps(logs,indent=2))
            if result.returncode:raise RuntimeError(f'Original command failed: {out}')
        prior=json.loads((source/'metadata.json').read_text())
        same_count=prior['estimated_speakers']==e['oracle_count']
        if same_count:
            assert (source/'labels').read_bytes()==(out/'labels').read_bytes()
            assert (source/'prediction.rttm').read_bytes()==(out/'prediction.rttm').read_bytes()
        turns=[]
        for line in (out/'prediction.rttm').read_text().splitlines():
            r=line.split();turns.append(dict(speaker=r[7],start=float(r[3]),end=float(r[3])+float(r[4])))
        assert len({s['speaker'] for s in turns})==e['oracle_count']
        pred=dict(dataset=e['input']['dataset'],session=e['input']['session'],recording=e['input']['recording'],
            baseline='SC_oracle_count_only',status='completed',run_id=str(out),conditioning='oracle_count',
            checkpoint_sha256=prior['checkpoint_sha256'],experiment_profile='Original NME count-only intervention, post-hoc diagnostic',segments=turns)
        (out/'prediction.json').write_text(json.dumps(pred,indent=2))
        meta=dict(entry=e,protocol_sha256=digest(ROOT/'protocol.json'),initial_count=prior['estimated_speakers'],
            oracle_count=e['oracle_count'],unchanged_count_control=same_count,
            identical_labels_if_count_unchanged=same_count,clustering_and_rttm_seconds=sum(x['seconds'] for x in logs),
            original_initialization_seconds=prior['seconds'],
            artifact_hashes={p:digest(out/p) for p in ['labels','prediction.rttm','prediction.json','commands.json']})
        (out/'run.json').write_text(json.dumps(meta,indent=2))
        all_predictions[e['split']].append(pred)
        write_jsonl(ROOT/e['split']/'predictions.jsonl',all_predictions[e['split']])
        print(json.dumps({'completed':str(out),'count_before':prior['estimated_speakers'],'count_after':8,'identical_control':same_count}),flush=True)
    (ROOT/'completion.json').write_text(json.dumps(dict(recordings=60,protocol_sha256=digest(ROOT/'protocol.json'),status='completed_oracle_diagnostic'),indent=2))


if __name__=='__main__':main()
