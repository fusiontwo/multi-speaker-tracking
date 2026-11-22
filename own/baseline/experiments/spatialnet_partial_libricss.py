"""Original oracle-boundary Kaldi WER on one prespecified utterance per held-out recording."""
from pathlib import Path
import json
import time
import numpy as np
import soundfile as sf
import torch
from baselines.spatialnet.system import SpatialSystem
from baselines.spatialnet.continuous import stitch
from baselines.spatialnet.training import atomic_save
from evaluation.io import digest,read_jsonl,write_jsonl
from evaluation.libricss_original_asr import original_inputs,decode,score_grid

M=Path('results/metrics');RUN=M/'spatialnet_full_source_local'
OUT=M/'spatialnet_eight_updates_libricss'


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--updates',type=int,choices=[8,100],default=8)
    updates=parser.parse_args().updates
    out_dir=OUT if updates==8 else M/'spatialnet_first_periodic_libricss'
    out_dir.mkdir(exist_ok=True)
    frozen=out_dir/'model.pt'
    if not frozen.exists():
        ck=torch.load(RUN/'latest.pt',weights_only=True,map_location='cpu')
        if ck['updates']!=updates or ck['protocol_sha256']!=digest(RUN/'protocol.json'):raise ValueError('Expected exact registered optimizer update')
        atomic_save(dict(kind='spatialnet_full_source_partial_update',updates=updates,config=json.loads((RUN/'protocol.json').read_text())['config'],
            state_dict=ck['state_dict'],training_protocol_sha256=ck['protocol_sha256']),frozen)
    saved=torch.load(frozen,weights_only=True,map_location='cpu')
    if saved['updates']!=updates:raise ValueError('Unexpected partial checkpoint')
    raw=M/'libricss_original_asr_test/predictions.jsonl'
    settings=json.loads((M/'libricss_original_asr_dev/summary.json').read_text())['corrected_dev_min']
    grid={k:settings[k] for k in ('lmwt','word_insertion_penalty')}
    inputs=[r for r in original_inputs('test') if r['utterance_id'].endswith('_utterance_0')]
    if len(inputs)!=54 or len({r['session'] for r in inputs})!=54:raise ValueError('Expected one native utterance in all 54 test recordings')
    protocol=dict(inputs={r['utterance_id']:r['audio_sha256'] for r in inputs},grid=grid,weights_sha256=digest(frozen),
        training=digest(RUN/'protocol.json'),seed=2026,selection='First original annotated utterance in each of the 54 test recordings. Original seven physical channels, full-band two-stream output, lower word error stream selected using the evaluation reference as in the paper. The LM setting was determined on the separate raw session0 development data.',
        raw_control=digest(raw),scope=f'{updates} local optimization updates on the verified full original LibriSpeech source pool. The original LibriCSS task uses its published oracle utterance boundaries. The stratified subset, partial training and dev choice limit paper comparisons.',
        script_sha256=digest(__file__))
    if updates==100:
        registration=Path('configs/spatialnet_first_periodic_test.json')
        earlier=json.loads((OUT/'summary.json').read_text())
        if json.loads(registration.read_text())['comparison_protocol_sha256']!=earlier['protocol_sha256']:
            raise ValueError('Earlier evaluation conditions differ')
        protocol['registration_sha256']=digest(registration)
    lock=out_dir/'protocol.json'
    if lock.exists():
        prior=json.loads(lock.read_text())
        historical_hash='5979c5f31b63f0a83fe64eb3e4a9a3aea8fbb1a5dd1d9d411da6c9d30866108c'
        if updates==8 and prior.get('script_sha256')==historical_hash:
            previous_scope='Eight local optimization updates'+protocol['scope'].split('local optimization updates',1)[1]
            if prior!=dict(protocol,script_sha256=historical_hash,scope=previous_scope):
                raise ValueError('Changed original eight-update experiment')
        elif prior!=protocol:raise ValueError('Changed frozen conditions')
        if (out_dir/'summary.json').exists():
            receipt=json.loads((out_dir/'summary.json').read_text())
            if receipt['protocol_sha256']!=digest(lock) or receipt['paired_sha256']!=digest(out_dir/'paired_utterances.jsonl'):
                raise ValueError('Completed evaluation hash mismatch')
            return
    else:
        lock.write_text(json.dumps(protocol,indent=2)+'\n')
    torch.set_num_threads(2);torch.manual_seed(2026)
    model=SpatialSystem(saved['config']);model.load_state_dict(saved['state_dict'],strict=True);model.cuda().eval()
    work=out_dir/'waves';work.mkdir(exist_ok=True)
    rows=[];tracks=[]
    for i,r in enumerate(inputs):
        tick=time.perf_counter()
        if digest(r['path'])!=r['audio_sha256']:raise ValueError('Changed original seven-channel utterance')
        wave,rate=sf.read(r['path'],dtype='float32',always_2d=True)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():out,chunks=stitch(torch.from_numpy(wave.T).cuda(),model,sample_rate=rate)
        torch.cuda.synchronize()
        tracks.append(dict(utterance_id=r['utterance_id'],seconds=time.perf_counter()-tick,peak_bytes=torch.cuda.max_memory_allocated(),chunks=chunks))
        for stream,v in enumerate(out):
            path=work/f'{i:03d}_{stream}.wav';sf.write(path,v.cpu().numpy(),rate,subtype='FLOAT')
            rows.append(dict(r,decode_id=r['utterance_id']+f'_{stream}',path=str(path),channel=0,separated_sha256=digest(path)))
    write_jsonl(out_dir/'streams.jsonl',rows);write_jsonl(out_dir/'separation.jsonl',tracks)
    del model;torch.cuda.empty_cache()
    hypotheses,receipt=decode(rows,Path('/dev/shm/multispeaker_libricss_asr/AM'),out_dir/'asr','cpu')
    sel=[h for h in hypotheses if all(h[k]==v for k,v in grid.items())]
    if len(sel)!=1:raise ValueError('Frozen development grid unavailable')
    scored=score_grid(inputs,sel,2)[0]
    original={v['utterance_id']:v for v in read_jsonl(raw)}
    paired=[]
    for s,r in zip(scored['utterances'],inputs):
        base=original[s['utterance_id']]
        if (base['reference'],base['reference_words'])!=(s['reference'],s['reference_words']):raise ValueError('Different original control transcript')
        paired.append(dict(**s,session=r['session'],parent='session'+r['session'].split('session')[1].split('_')[0],
            raw_errors=base['word_errors'],raw_hypothesis=base['hypothesis']))
    write_jsonl(out_dir/'paired_utterances.jsonl',paired)
    values={}
    for row in paired:values.setdefault(row['parent'],np.zeros(3));values[row['parent']]+=np.array([row['raw_errors'],row['word_errors'],row['reference_words']])
    v=np.stack(list(values.values()));boot=v[np.random.default_rng(2026).integers(0,len(v),(2000,len(v)))].sum(1)
    totals=v.sum(0);s=dict(recordings=54,parent_sessions=len(v),optimizer_updates=updates,reference_words=int(totals[2]),
        raw_word_errors=int(totals[0]),separated_word_errors=int(totals[1]),raw_WER=totals[0]/totals[2],separated_oracle_stream_WER=totals[1]/totals[2],
        delta_WER_parent_CI95=np.quantile((boot[:,1]-boot[:,0])/boot[:,2],[.025,.975]).tolist(),
        exact_recoveries=sum(r['raw_errors']>0 and r['word_errors']==0 for r in paired),
        newly_damaged=sum(r['raw_errors']==0 and r['word_errors']>0 for r in paired),
        original_ASR=receipt,paired_sha256=digest(out_dir/'paired_utterances.jsonl'),protocol_sha256=digest(lock))
    (out_dir/'summary.json').write_text(json.dumps(s,indent=2)+'\n');print({k:v for k,v in s.items() if k!='original_ASR'},flush=True)


if __name__=='__main__':main()
