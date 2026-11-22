"""Run a real two-pass, reference-free selection on previously unprocessed source utterances."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from baselines.spatialnet.continuous import stitch
from baselines.spatialnet.system import SpatialSystem
from evaluation import libricss_original_asr as native
from evaluation.io import digest, read_jsonl, write_jsonl

M = Path('results/metrics')
OUT = M/'spatialnet_selective_asr'
CONFIG = Path('configs/spatialnet_selective_asr.json')
ASSETS = Path('/dev/shm/multispeaker_libricss_asr/AM')
WEIGHTS = M/'spatialnet_first_periodic_libricss/model.pt'


def confidence(lattice, output, settings):
    bin_dir = native.KALDI
    native.pipeline([
        [str(bin_dir/'lattice-scale'),f"--inv-acoustic-scale={settings['lmwt']}",'ark:'+str(lattice),'ark:-'],
        [str(bin_dir/'lattice-add-penalty'),f"--word-ins-penalty={settings['word_insertion_penalty']}",'ark:-','ark:-'],
        [str(bin_dir/'lattice-confidence'),'ark:-','ark,t:'+str(output)]
    ], output.with_suffix('.log'))
    rows = [v.split() for v in output.read_text().splitlines()]
    result = {k:float(value) for k,value in rows}
    if len(result)!=len(rows) or not all(np.isfinite(v) and v>=0 for v in result.values()):
        raise ValueError('Invalid Kaldi sentence gap')
    return result


def prepare():
    OUT.mkdir(exist_ok=True)
    cfg = json.loads(CONFIG.read_text())
    dev = M/'libricss_original_asr_dev'
    best=json.loads((dev/'summary.json').read_text())['corrected_dev_min']
    settings={k:best[k] for k in ('lmwt','word_insertion_penalty')}
    gap=confidence(dev/'asr/rescored.ark',OUT/'dev_confidence.txt',settings)
    if len(gap)!=544:raise ValueError('Original development lattices incomplete')
    sessions=[s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss']
    used={u['source_utterance_id'] for s in sessions if s['split']=='dev' for u in s['utterances']}
    tests=sorted((s for s in sessions if s['split']=='test'),key=lambda s:s['session'])
    used.update(s['utterances'][0]['source_utterance_id'] for s in tests)
    inventory={r['manifest_utterance_id']:r for r in read_jsonl(M/'libricss_original_asr_test/inputs.jsonl')}
    inputs=[]
    for s in tests:
        u=next(u for u in s['utterances'][1:] if u['source_utterance_id'] not in used)
        used.add(u['source_utterance_id'])
        row=inventory[u['utterance_id']]
        inputs.append(dict(utterance_id=row['utterance_id'],decode_id=row['utterance_id'],path=row['path'],
                           audio_sha256=row['audio_sha256'],frames=row['frames'],source=u['source_utterance_id'],
                           session=s['session'],parent=s['leakage_group'],channel=0))
    if len(inputs)!=54 or len({r['source'] for r in inputs})!=54:raise ValueError('Incomplete disjoint cohort')
    plan=dict(config_sha256=digest(CONFIG),weight_sha256=digest(WEIGHTS),grid=settings,
              threshold=float(np.quantile(list(gap.values()),cfg['quantile_dev'])),inputs=inputs,
              dev_lattice_sha256=digest(dev/'asr/rescored.ark'),dev_confidence_sha256=digest(OUT/'dev_confidence.txt'),
              kaldi_confidence_sha256=digest(native.KALDI/'lattice-confidence'),source_sha256=digest(__file__))
    target=OUT/'development_and_inputs.json'
    if target.exists() and json.loads(target.read_text())!=plan:raise ValueError('Frozen development plan differs')
    target.write_text(json.dumps(plan,indent=2)+'\n')


def recognize(rows, folder, settings):
    # The common author wrapper evaluates the complete grid by default. In this new
    # process only the original development-selected grid point is needed.
    with patch.object(native,'GRID',[(settings['lmwt'],settings['word_insertion_penalty'])]):
        outputs,_=native.decode(rows,ASSETS,folder,'cpu')
    gaps=confidence(folder/'rescored.ark',folder/'sentence_gap.txt',settings)
    if set(outputs[0]['hypotheses'])!=set(gaps):raise ValueError('Confidence and transcript keys differ')
    return {k:dict(text=words,margin=gaps[k]) for k,words in outputs[0]['hypotheses'].items()}


def run(output):
    plan=json.loads((OUT/'development_and_inputs.json').read_text())
    if digest(CONFIG)!=plan['config_sha256'] or digest(WEIGHTS)!=plan['weight_sha256'] or digest(__file__)!=plan['source_sha256']:
        raise ValueError('Changed registered assets')
    if output.exists():raise ValueError('Use a fresh run directory to measure cold batch wall time')
    output.mkdir()
    rows=plan['inputs']
    tick=perf_counter()
    for row in rows:
        if digest(row['path'])!=row['audio_sha256']:raise ValueError('Changed input WAV')
    base=recognize(rows,output/'raw_asr',plan['grid'])
    first=perf_counter()-tick
    candidates=[r for r in rows if base[r['utterance_id']]['margin']<=plan['threshold']]
    second=perf_counter();t_sep=0.;proposal={}
    if candidates:
        t=perf_counter()
        saved=torch.load(WEIGHTS,map_location='cpu',weights_only=True)
        model=SpatialSystem(saved['config']);model.load_state_dict(saved['state_dict'],strict=True);model.eval()
        torch.set_num_threads(2)
        to_decode=[]
        for r in candidates:
            wave,rate=sf.read(r['path'],dtype='float32',always_2d=True)
            if rate!=16000 or wave.shape!=(r['frames'],7):raise ValueError('Incompatible original audio header')
            with torch.inference_mode():
                streams,_=stitch(torch.from_numpy(wave.T),model,sample_rate=rate)
            for i,signal in enumerate(streams):
                name=r['utterance_id']+'_'+str(i);wav=output/(name+'.wav')
                sf.write(wav,signal.numpy(),rate,subtype='FLOAT')
                to_decode.append(dict(decode_id=name,path=str(wav),channel=0))
        t_sep=perf_counter()-t
        proposal=recognize(to_decode,output/'candidate_asr',plan['grid'])
    traces=[]
    for r in rows:
        key=r['utterance_id']; native_raw=base[key]
        options={'raw':native_raw}
        options.update({str(i):proposal[key+'_'+str(i)] for i in range(2) if key+'_'+str(i) in proposal})
        chosen=max(options,key=lambda k:options[k]['margin'])
        traces.append(dict(utterance_id=key,parent=r['parent'],input_sha256=r['audio_sha256'],choices=options,
                           selected=chosen,transcript=options[chosen]['text'],raw=native_raw['text']))
    ledger=output/'frozen_outputs.jsonl';write_jsonl(ledger,traces)
    elapsed=perf_counter()-tick
    seconds=sum(r['frames']/16000 for r in rows)
    result=dict(inputs=len(rows),triggered=len(candidates),source_seconds=seconds,raw_wall_s=first,
                separation_including_load_s=t_sep,conditional_wall_s=perf_counter()-second,whole_wall_s=elapsed,
                cohort_RTF=elapsed/seconds,device='CPU',gpu_model_bytes=0,grid_points_executed_per_decode=1,
                output_sha256=digest(ledger),plan_sha256=digest(OUT/'development_and_inputs.json'),
                time_scope='Cold cohort batch from local WAV integrity check through selected transcript persistence; includes both ASR loads, native lattice computations, row selection and intermediate writes. Corpus registration, prior development threshold and reference scoring excluded. Raw phase includes confidence. Original waveform boundaries supplied.')
    (output/'measured.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--run-dir',default=str(OUT/'measured_run'))
    a=p.parse_args()
    if a.action=='prepare':prepare()
    else:run(Path(a.run_dir))


if __name__=='__main__':main()
