"""Compare the logical serving prompt with Hugging Face inputs from original Movies audio."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor
from moss_transcribe_diarize.inference_utils import build_transcription_messages, prepare_inputs


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
evidence = base/'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ids_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype='<i8').tobytes()).hexdigest()


def serving_helpers():
    # These three published helper bodies and their single constant can execute without loading a GPU scheduler.
    lock=read(evidence/'moss-serving-ci-sources.json')
    rel='sglang_omni/models/moss_transcribe_diarize/request_builders.py'
    path=root/'src'/('sglang-omni-'+lock['revision'][:12])/rel
    assert sha(path)==lock['implementation'][rel]
    tree=ast.parse(path.read_bytes())
    names={'render_prompt','prompt_token_parts','audio_feature_lengths_from_waveform'}
    nodes=[n for n in tree.body if (
        isinstance(n,ast.ImportFrom) and n.module=='__future__'
        or isinstance(n,ast.FunctionDef) and n.name in names
        or isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='_WHISPER_ENCODER_STRIDE')]
    assert len(nodes)==5
    functions={'torch':torch}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),functions)
    return functions,lock['revision'],sha(path)


def main(pilot):
    helpers,revision,source_hash=serving_helpers()
    directory=root/'data/moss-movies/validation'
    reference=read(evidence/'moss-movies-features-cpu.json')
    roster=[json.loads(line) for line in (directory/'metadata.jsonl').read_text().splitlines()]
    assert len(roster)==len(reference['rows'])==800
    processor=AutoProcessor.from_pretrained(root/'models/moss',trust_remote_code=True,local_files_only=True)
    prompt=read(base/'locks/moss-paper-prompts.json')['prompts']['movies']
    text=helpers['render_prompt'](processor,prompt)
    prefix,suffix=helpers['prompt_token_parts'](text,processor.tokenizer,processor.audio_token)
    expected_prefix=read(evidence/'moss-movies-prefix-current.json')
    result={}
    if not pilot:
        check=read(evidence/'moss-movies-serving-tokens-pilot.json')
        assert check['serving_source_sha256']==source_hash and check['rendered_prompt_sha256']==hashlib.sha256(text.encode()).hexdigest()
        result.update(check['rows'])
    for i,(row,ref) in enumerate(zip(roster,reference['rows'],strict=True)):
        if pilot and i not in (0,145):
            continue
        path=directory/row['file_name']
        assert ref['id']==path.stem and ref['raw_sha256']==sha(path)
        if path.stem in result:
            assert result[path.stem]['source_sha256']==ref['raw_sha256']
            continue
        info=sf.info(path)
        assert info.frames==ref['frames'] and info.samplerate==16000
        messages=build_transcription_messages(str(path),prompt=prompt)
        native=prepare_inputs(processor,messages,device=torch.device('cpu'))
        release=native['input_ids'][0].tolist()
        lengths=helpers['audio_feature_lengths_from_waveform'](processor,info.frames)
        audio_span=processor._audio_span_ids(int(lengths.sum().item()))
        serving=[*prefix,*audio_span,*suffix]
        assert len(release)==ref['prompt_tokens']
        if i==145:
            assert ids_hash(release)==expected_prefix['inputs']['input_ids']['sha256']
        result[path.stem]=dict(source_sha256=ref['raw_sha256'],hf_ids_sha256=ids_hash(release),
                               serving_logical_ids_sha256=ids_hash(serving),hf_tokens=len(release),serving_tokens=len(serving),
                               equal=release==serving,hf_lengths=native['audio_feature_lengths'].tolist(),serving_lengths=lengths.tolist())
    assert len(result)==(2 if pilot else 800)
    report=dict(serving_revision=revision,serving_source_sha256=source_hash,
                rendered_prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                scope='Logical prompt before the serving backend substitutes its per-audio internal cache ID. Encoder and decoder execution are separate.',
                recordings=len(result),logical_ids=sum(r['hf_tokens'] for r in result.values()),
                different_prompts=sum(not r['equal'] for r in result.values()),
                different_chunk_lengths=sum(r['hf_lengths']!=r['serving_lengths'] for r in result.values()),rows=result)
    path=evidence/('moss-movies-serving-tokens'+('-pilot' if pilot else '')+'.json')
    temporary=path.with_suffix('.pending')
    temporary.write_text(json.dumps(report,indent=2)+'\n')
    temporary.replace(path)
    print(report['recordings'],report['logical_ids'],report['different_prompts'],report['different_chunk_lengths'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args().pilot)
