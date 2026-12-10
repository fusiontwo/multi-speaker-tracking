"""Isolate the published instruction on the one Movies recording that exhausted its token budget."""
import hashlib
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

import torch
from moss import ReleaseDecoder

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
evidence = base/'evidence/inputs'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path,value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    pending.replace(path)


def appendix(text):
    for pattern in (r'\s*\(.*?\)', r'<.*?>', r'\[(?!S\d+\]).*?\]'):
        text = re.sub(pattern, '', text)
    return text


def main():
    errors = read(evidence/'moss-movies-error-counts.json')
    outlier, = errors['references']['timed']['capped']
    name = outlier['sample']
    wav = root/'data/moss-movies/validation'/name
    assert sha(wav) == outlier['audio_sha256']
    ref_path = wav.parent.parent/'metadata.jsonl'
    ref, = [row['transcription'] for line in ref_path.read_text().splitlines()
            if (row := json.loads(line))['file_name'] == name]
    source = root/'src/sglang-eval'
    key = 'benchmarks/metrics/transcribe_diarize_metrics.py'
    assert sha(source/key) == read(base/'locks/moss-scorer.json')['files'][key]
    sys.path.insert(0,str(source))
    from benchmarks.metrics import transcribe_diarize_metrics as scorer

    run = root/'outputs/moss-movies-paper'/(wav.stem+'.json')
    peer = root/'outputs/moss-movies-independent'/run.name
    first, second = read(run), read(peer)
    assert sha(run) == outlier['prediction_sha256'] and first['raw_text'] == second['raw_text']
    baseline = second['generation']['observed']
    assert baseline['generated_tokens'] == baseline['max_new_tokens'] == errors['token_cap']
    assert baseline['last_token_id'] not in baseline['eos_token_ids']
    captured = read(evidence/'moss-movies-prefix-current.json')
    assert first['generation']['prompt'] == second['generation']['prompt'] == 'movies'
    assert first['input_sha256'] == second['input_sha256'] == captured['audio_sha256'] == sha(wav)
    assert first['runtime']['python'] == sys.executable
    decoder = ReleaseDecoder(first['runtime']['device'])
    assert first['runtime']['checkpoint'] == decoder.runtime['checkpoint']
    assert str(decoder.device) == first['runtime']['device'] and str(decoder.dtype) == first['runtime']['dtype']
    assert all(decoder.runtime[k] == first['runtime'][k] for k in ('torch','transformers'))
    assert decoder.prompts['movies'] != decoder.prompts['timestamps']
    check = {}
    original = decoder.model.generate
    def observe(**kwargs):
        tensor = kwargs['input_features'].detach().cpu().contiguous()
        check['input_features_sha256'] = hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()
        assert check['input_features_sha256'] == captured['inputs']['input_features']['sha256']
        return original(**kwargs)
    with patch.object(decoder.model,'generate',side_effect=observe):
        result = decoder.transcribe(wav,baseline['max_new_tokens'],prompt_name='timestamps')
    output = root/'outputs/moss-movies-prompt-control'
    output.mkdir(exist_ok=True)
    raw = output/run.name
    if raw.exists():
        assert read(raw)['raw_text'] == result['raw_text']
    else:
        write(raw,result)
    actual = result['generation']['observed']
    assert actual['audio_placeholder_tokens'] == baseline['audio_placeholder_tokens']
    assert actual['audio_feature_lengths'] == baseline['audio_feature_lengths']
    assert actual['max_new_tokens'] == baseline['max_new_tokens'] and actual['eos_token_ids'] == baseline['eos_token_ids']
    fields = ('checkpoint','dtype','device','torch','transformers')
    assert all(first['runtime'][k] == result['runtime'][k] for k in fields)
    assert result['generation']['do_sample'] is False and first['generation']['do_sample'] is False
    scores=[]
    for pred in [first,result]:
        ref_text, hypothesis = appendix(ref), appendix(pred['raw_text'])
        cer = scorer._char_stats(scorer.clean_no_speaker(ref_text),scorer.clean_no_speaker(hypothesis))
        cp = scorer.cp_cer_stats(ref_text,hypothesis)
        assert cp.valid
        scores.append(dict(cer_errors=cer.errors,cer_chars=cer.ref_chars,cp_errors=cp.errors,cp_chars=cp.ref_chars))
    assert all(scores[0][k]==outlier[k] for k in scores[0])
    report=dict(scope='Single capped recording selected before the control. Both prompts are in the paper. Only the Movies instruction belongs to the Movies benchmark.',
                recording=name,raw_sha256=sha(wav),metadata_sha256=sha(ref_path),source_scorer_sha256=sha(source/key),
                checkpoint=decoder.runtime['checkpoint'],predictions_sha256=[sha(run),sha(peer),sha(raw)],
                frontend=check,baseline=baseline,alternative=actual,scores=scores,
                prompts_sha256=[first['generation']['prompt_sha256'],result['generation']['prompt_sha256']],
                ended_in_eos=[baseline['last_token_id'] in baseline['eos_token_ids'],actual['last_token_id'] in actual['eos_token_ids']])
    write(evidence/'moss-movies-capped-prompt-control.json',report)
    print(name,report['ended_in_eos'],scores,flush=True)


if __name__=='__main__':
    main()
