"""Check observation of the MOSS language head against a real EOS and a budget stop."""
import hashlib
import json
import os
from pathlib import Path
import sys

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
sys.path.insert(0,str(base/'recipes'))
from moss import ReleaseDecoder


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    folder=root/'outputs/moss-podcast-stop-control'
    prior=read(base/'evidence/inputs/moss-podcast-stop-control.json')['controls']['before_stop']
    original=folder/'before_stop.json'
    clip=folder/'before_stop.flac'
    assert sha(original)==prior['prediction_sha256'] and sha(clip)==prior['clip_sha256']
    control=read(original)
    decoder=ReleaseDecoder(device='cpu')
    runs={}
    for name,budget in [('budget',1),('natural_eos',control['generation']['max_new_tokens'])]:
        result=decoder.transcribe(clip,budget,'timestamps',expected_waveform=prior['waveform'],trace_terminal_logits=True)
        timing=result['generation']['observed']
        trace=timing['terminal_forward']
        assert result['input_sha256']==control['input_sha256'] and trace['calls']==timing['generated_tokens']
        assert trace['argmax_id']==trace['emitted_token_id']==timing['last_token_id']
        at_eos=timing['last_token_id'] in timing['eos_token_ids']
        assert at_eos==(name=='natural_eos')
        if at_eos:
            assert result['raw_text']==control['raw_text'] and result['segments']==control['segments']
            assert all(timing[key]==value for key,value in control['generation']['observed'].items())
        runs[name]=dict(generation=result['generation'],raw_text_sha256=hashlib.sha256(result['raw_text'].encode()).hexdigest())
    evidence=dict(scope='Same original podcast excerpt and official greedy checkpoint, final unprocessed forward logits.',
                  original_audio_sha256=sha(clip),unobserved_prediction_sha256=sha(original),
                  verified_waveform=prior['waveform'],runtime=result['runtime'],threads=os.environ.get('OMP_NUM_THREADS'),runs=runs)
    (base/'evidence/inputs/moss-terminal-forward-pilot.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print([(k,v['generation']['observed']['terminal_forward']['calls'],
            v['generation']['observed']['terminal_forward']['emitted_probability']) for k,v in runs.items()])


if __name__=='__main__':
    main()
