"""Completion checks, compute accounting, review audio and final provenance."""
import shutil
import sys
from collections import Counter
from common import *
from spatial import measured_mvdr
from report_results import csv_out


def main():
    scene_list=read(OUT/'synthetic/scenes.json');scenes={s['id']:s for s in scene_list}
    e1=[read(p) for p in (OUT/'e1').glob('yeti_*.json')]
    gt=[read(p) for p in (OUT/'e2').glob('yeti_*.json')]
    e3=[read(p) for p in (OUT/'e3').glob('*__*.json')]
    assert len(e1)==19*17 and len(gt)==19*2
    expected=sum(5 if s.get('b_output') is not None else 3 for s in scene_list)
    assert len(e3)==expected==1006
    assert all((OUT/'e3_diarization'/f"{s['id']}.json").exists() for s in scene_list)
    for row in e1+gt:
        m=row['metrics'];assert m['errors']==m['substitutions']+m['deletions']+m['insertions']
        assert m['n_words']==m['hits']+m['substitutions']+m['deletions']
    for row in e3:
        assert row['scene'] in scenes and np.isfinite(row['cpwer']['cpwer'])
        if row['target']:assert 0<=row['target']['token_recall']<=1
    costs=[]
    costs.append(dict(stage='E1 all 323 inputs',asr_seconds=sum(x['asr']['seconds'] for x in e1),
                      vad_seconds=sum(x['vad_seconds'] for x in e1),enhancement_seconds=0.,diarization_seconds=0.))
    costs.append(dict(stage='E2 38 GT diagnostics',asr_seconds=sum(x['asr']['seconds'] for x in gt),
                      vad_seconds=0.,enhancement_seconds=sum(x['enhancement_seconds'] for x in gt),diarization_seconds=0.))
    for method in ('pred_raw','pred_gss16'):
        data=[read(p) for p in (OUT/'e2').glob(method+'_[0-9]*.json')]
        costs.append(dict(stage='E2 '+method,asr_seconds=sum(x['asr']['seconds'] for x in data),
                          vad_seconds=0.,enhancement_seconds=sum(x['enhancement_seconds'] for x in data),diarization_seconds=0.))
    costs.append(dict(stage='Shared continuous real + source diarization',asr_seconds=0.,vad_seconds=0.,enhancement_seconds=0.,
                      diarization_seconds=sum(read(OUT/name/'full.json')['seconds'] for name in ('diarization','source_diarization'))))
    for method in sorted({r['action'] for r in e3}):
        data=[r for r in e3 if r['action']==method]
        costs.append(dict(stage='E3 '+method,asr_seconds=sum(x['asr_seconds'] for x in data),
                          vad_seconds=sum(x['vad_seconds'] for x in data),enhancement_seconds=sum(x['enhancement_seconds'] for x in data),
                          diarization_seconds=sum(x['diarization_seconds'] for x in data)))
    for row in costs:row['measured_seconds']=sum(v for k,v in row.items() if k.endswith('_seconds'))
    model_loads={str(p.relative_to(OUT)):read(p).get('load_seconds') for p in OUT.glob('*/model.json')}
    sources=read(OUT/'synthetic/sources.json')
    totals={k:sum(r[k] for r in costs) for k in ('asr_seconds','vad_seconds','enhancement_seconds','diarization_seconds','measured_seconds')}
    dump(OUT/'compute_cost.json',dict(stages=costs,total=totals,model_loads=model_loads,
        calibration_seconds=sum(s['calibration']['seconds'] for s in sources.values()),
        timing_scope='Measured stage time, not end-to-end job wall time. Shared diarization counted once. Includes VAD actually repeated per synthetic action.',
        excluded='File I/O/preparation/plotting, initial Silero model setup (not timed), test/provenance work and review-audio re-rendering.',
        hardware='One NVIDIA RTX 5080; no concurrent GPU inference during measured runs; 4 inference threads.'))
    csv_out(OUT/'tables/compute_cost.csv',costs)
    # Describe strict-WER deletions without changing the locked reference normalization.
    import jiwer
    deleted=[]
    for action in ('dry','mic_01'):
        counter=Counter()
        for row in e1:
            if row['action']!=action or not row['clean_reference']:continue
            s=row['metrics'];tokens=s['reference'].split();a=jiwer.process_words(s['reference'],s['hypothesis'])
            for chunk in a.alignments[0]:
                if chunk.type=='delete':counter.update(tokens[chunk.ref_start_idx:chunk.ref_end_idx])
        deleted.extend(dict(action=action,token=k,deletions=v) for k,v in counter.most_common())
    csv_out(OUT/'tables/deleted_token_frequencies.csv',deleted)
    # A small independently re-rendered listening pack. Original JSON ASR is not recomputed.
    bykey={(r['scene'],r['action']):r for r in e3}
    candidates=[]
    for r in e3:
        if r['condition']!='overlap' or r['action']!='oracle_target_mvdr16':continue
        baseline=bykey[r['scene'],'mic01'];strong=bykey[r['scene'],'pred_gss16']
        if r['target']['lexical_recovered'] and not baseline['target']['lexical_recovered']:
            candidates.append((not strong['target']['lexical_recovered'],-r['level_db'],r))
    candidates.sort(key=lambda t:(t[0],t[1]),reverse=True)
    pack=OUT/'review_audio';pack.mkdir(exist_ok=True);chosen=[];seen=set()
    for _,_,r in candidates:
        if r['b_output'] in seen:continue
        seen.add(r['b_output']);scene=scenes[r['scene']];source=sources[str(r['b_output'])]
        x=audio(scene['audio']);rtf=np.load(source['calibration']['path'])['rtf'];y,_=measured_mvdr(x,rtf)
        entries=[]
        for name,z in [('mixture_mic01',x[:,0]),('oracle_target_mvdr16',y),('isolated_target',audio(source['audio'])[:,0])]:
            listen,gain=asr_input(z);path=pack/f"{scene['id']}__{name}.wav";sf.write(path,listen,SR,subtype='FLOAT')
            entries.append(dict(path=str(path.relative_to(OUT)),mono_listening_gain=gain))
        chosen.append(dict(scene=scene['id'],target=r['target']['text'],a_output=r['a_output'],b_output=r['b_output'],
                           level_db=r['level_db'],onset=r['onset'],files=entries,
                           mic01_text=[t['text'] for t in bykey[r['scene'],'mic01']['outputs']],
                           pred_gss16_text=[t['text'] for t in bykey[r['scene'],'pred_gss16']['outputs']],
                           oracle_mvdr_text=[t['text'] for t in r['outputs']],
                           note='Review audio individually level-normalized after processing; compare recognition, not raw loudness. Oracle known-target diagnostic.'))
        if len(chosen)>=5:break
    dump(pack/'index.json',chosen)
    snapshot=OUT/'executed_code/final';snapshot.mkdir(exist_ok=True)
    for p in Path(__file__).parent.iterdir():
        if p.is_file() and p.suffix in ('.py','.sh','.txt'):shutil.copy2(p,snapshot/p.name)
    provenance=dict(code_sha256={str(p.relative_to(ROOT)):sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
                    original_gt_sha256={str(p.relative_to(RUN)):sha(p) for p in (RUN/'ground_truth').iterdir() if p.is_file()},
                    input_control_sha256={str(p.relative_to(OUT)):sha(p) for p in (OUT/'inputs').glob('*.wav')},
                    protocol_sha256=sha(OUT/'protocol.json'),synthetic_manifest_sha256=sha(OUT/'synthetic/scenes.json'),
                    model_hash_location='audit.json and each diarization/model.json',
                    source='Rev Earnings-21, YETI Q3 2020, file 4385388, revision c05ab6fd8b4b627d123c922a22a39e993dd37635')
    dump(OUT/'provenance.json',provenance)
    dump(OUT/'completion.json',dict(passed=True,e1_outputs=len(e1),e2_gt_outputs=len(gt),
        e2_predicted_raw_segments=len(list((OUT/'e2').glob('pred_raw_[0-9]*.json'))),
        e2_predicted_gss_segments=len(list((OUT/'e2').glob('pred_gss16_[0-9]*.json'))),
        synthetic_scenes=len(scene_list),synthetic_actions=len(e3),review_cases=len(chosen),
        raw_recording_modified=False,new_model_training=False,
        validation='All expected outputs and finite scores present; paired metric identities checked. PCM/mixing audits are in audit.json and synthetic/validity.json.'))
    print(json.dumps(dict(completion=read(OUT/'completion.json'),cost=totals),indent=2))


if __name__=='__main__':main()
