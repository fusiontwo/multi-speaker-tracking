"""Score each available raw CPU waveform against its corresponding published SPATEX scene."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np
import torch

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
evidence=base/'evidence/inputs'
sys.path.insert(0,str(root/'src/spatex'))
from src.training.dataset import SavedTSETestset
from src.training.network_TACDeFTAN2 import metrics
from src.training.external_baseline_common import reference_channel_paper_metrics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


@torch.inference_mode()
def main(count):
    work=root/'outputs/spatex-recovered-seed'
    old=read(evidence/'spatex-recovered-table-comparison.json')
    report={}
    for subset in ('1_4ch_fixed','3_var_match'):
        pilot=old['subsets'][subset]
        match=pilot['microphones']
        manifest=work/(subset+'-500-inputs.json')
        assert sha(manifest)==match['inputs_sha256']
        keys=read(manifest)['sha256']
        blob=subprocess.check_output(['git','-C',root/'src/spatex','show',old['author_commit']+
                                      ':results/per_scene/pact_full/'+subset+'.csv'])
        assert hashlib.sha256(blob).hexdigest()==pilot['author_csv_sha256']
        author={r['sample_id']:r for r in csv.DictReader(blob.decode().splitlines())}
        scenes=work/'data/seg_2s'/subset
        data=SavedTSETestset(str(scenes),num_samples=count,max_n_mics=8)
        folder=work/'table-cpu'/subset/('1' if count==1 else '500')
        command=read(folder/'command.json')
        assert sys.executable==command['python'] and command['input_hash_manifest']==sha(work/(subset+f'-{folder.name}-inputs.json'))
        if count>1:
            validated=read(evidence/'spatex-recovered-signals-pilot.json')[subset]
            assert validated['fully_matched_native_csv_metrics']==7
        result={}
        for i in range(count):
            uid=f'{i:06}'
            paths=[scenes/'meta'/(uid+'.json')]+[scenes/r/(uid+'.wav') for r in ('target','enrollment','mixture')]
            assert [sha(p) for p in paths]==keys[uid]
            sample=data[i]
            assert sample['metadata']['sample_id']==uid
            wave=folder/'waveforms'/(uid+'.npz')
            with np.load(wave,allow_pickle=False) as f:
                prediction=torch.from_numpy(f['output'])
            n=prediction.shape[0]
            assert n==sample['metadata']['n_valid_mics'] and prediction.shape[1]==16000
            pred=torch.nn.functional.pad(prediction,(0,0,0,8-n)).unsqueeze(0)
            mix=sample['mixture'].unsqueeze(0)
            gt=sample['target'].unsqueeze(0)
            measured=metrics(mix,pred,gt,mic_mask=sample['mic_mask'].unsqueeze(0))
            measured.update(reference_channel_paper_metrics(mix,pred,gt))
            scores={}
            for k in pilot['pilot_after']:
                value=float(measured[k][0])
                if count==1:
                    assert value==pilot['pilot_after'][k]['reproduced']
                scores[k]=dict(published=float(author[uid][k]),reproduced=value,delta=value-float(author[uid][k]))
            result[uid]=dict(raw_wave_sha256=sha(wave),metrics=scores)
        report[subset]=dict(count=count,raw_command_sha256=sha(folder/'command.json'),
                            fully_matched_native_csv_metrics=7 if count==1 else None,rows=result,
                            mean_absolute_scene_difference={k:statistics.mean(abs(r['metrics'][k]['delta']) for r in result.values())
                                                            for k in pilot['pilot_after']})
        print(subset,count,report[subset]['mean_absolute_scene_difference'],flush=True)
    path=evidence/('spatex-recovered-signals-'+('pilot' if count==1 else str(count))+'.json')
    path.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count',type=int,choices=(1,16),required=True)
    main(parser.parse_args().count)
