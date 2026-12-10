"""Exercise pinned vLLM request checks and MOSS preprocessing on the complete original Podcast WAVs."""
from __future__ import annotations
import argparse
import ast
import asyncio
import hashlib
import io
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

from fastapi import UploadFile
import numpy as np
import soundfile
import torch
from transformers import AutoProcessor

from prepare_moss_vllm_sources import base, root, destination, model_source


def read(path):
    return json.loads(path.read_bytes())


def sha(value):
    return hashlib.sha256(value).hexdigest()


def tensor_hash(value):
    return sha(memoryview(value.contiguous().numpy()).cast('B'))


def pinned_functions(lock, processor):
    # Execute source verbatim, loading only the CPU functions reached for mono 16 kHz WAV.
    # vLLM's CUDA engine and the HTTP transport are not imported in this diagnostic.
    scope = dict(io=io, soundfile=soundfile, np=np, torch=torch, os=os, math=math,
                 TextPrompt=dict, SpeechToTextConfig=SimpleNamespace,
                 cached_processor_from_config=lambda _:processor, KiB_bytes=1024, MiB_bytes=1024**2)
    def nodes(path):
        source=(destination/path).read_bytes()
        assert sha(source)==lock['files'][path]['sha256']
        return ast.parse(source).body

    def load(path, names, cls=None):
        body=nodes(path)
        if cls:
            body=next(n for n in body if isinstance(n,ast.ClassDef) and n.name==cls).body
        selected=[]
        for node in body:
            if getattr(node,'name',None) in names:
                selected.append(node)
            elif isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in names:
                selected.append(node)
        assert len(selected)==len(names), (path,names)
        exec(compile(ast.Module(body=selected,type_ignores=[]),path,'exec'),scope)

    env_path='vllm/envs.py'
    table=next(n.value for n in nodes(env_path) if isinstance(n,ast.AnnAssign) and n.target.id=='environment_variables')
    defaults={}
    for key,value in zip(table.keys,table.values):
        if isinstance(key,ast.Constant) and key.value in ('VLLM_MAX_AUDIO_CLIP_FILESIZE_MB','VLLM_MAX_AUDIO_DECODE_DURATION_S'):
            assert key.value not in os.environ
            defaults[key.value]=eval(compile(ast.Expression(value),env_path,'eval'),scope)()
    assert len(defaults)==2
    scope['envs']=SimpleNamespace(**defaults)
    load('vllm/exceptions.py',{'VLLMValidationError'})
    load('vllm/entrypoints/speech_to_text/base/utils.py',{'read_upload_with_limit','_READ_CHUNK_SIZE'})
    load('vllm/multimodal/media/audio.py',{'load_audio','load_audio_soundfile'})
    load('vllm/multimodal/audio.py',{'get_audio_duration'})
    load('vllm/entrypoints/speech_to_text/base/serving.py',{'_decode_and_chunk_speech'},'SpeechToTextBaseServing')
    load(model_source,{'DEFAULT_MOSS_TRANSCRIBE_DIARIZE_PROMPT','AUDIO_PLACEHOLDER','WHISPER_ENCODER_STRIDE',
                       '_compute_total_audio_tokens','_add_vllm_audio_metadata'})
    load(model_source,{'get_generation_prompt','get_speech_to_text_config'},'MossTranscribeDiarizeForConditionalGeneration')
    config=scope['get_speech_to_text_config'].__func__(None,None,'transcribe')
    assert config.max_audio_clip_s is None and config.min_energy_split_window_size is None
    # Use the actual SpeechToTextConfig property; the config fields come from the model above.
    load('vllm/config/speech_to_text.py',{'allow_audio_chunking'},'SpeechToTextConfig')
    config.allow_audio_chunking=scope['allow_audio_chunking'].fget(config)
    assert not config.allow_audio_chunking
    return scope,config,defaults


async def compare(uid, expected, scope, config, limits, processor):
    path=root/'data/moss-google/validation'/uid
    size=path.stat().st_size
    with path.open('rb') as stream:
        upload=UploadFile(file=stream, size=size, filename=path.name)
        try:
            raw=await scope['read_upload_with_limit'](upload)
            size_error=None
        except scope['VLLMValidationError'] as error:
            assert error.parameter=='audio_filesize_mb' and stream.tell()==0
            size_error=str(error)
            raw=await scope['read_upload_with_limit'](upload,math.ceil(size/1024**2))
    assert sha(raw)==expected['audio_sha256']
    host=SimpleNamespace(asr_config=config,max_audio_decode_duration_s=limits['VLLM_MAX_AUDIO_DECODE_DURATION_S'])
    with soundfile.SoundFile(io.BytesIO(raw)) as file:
        assert (file.channels,file.samplerate,file.frames)==(1,config.sample_rate,expected['samples'])
    try:
        waves,duration=scope['_decode_and_chunk_speech'](host,raw)
        duration_error=None
    except ValueError as error:
        assert 'Audio exceeds maximum allowed duration' in str(error)
        duration_error=str(error)
        host.max_audio_decode_duration_s=math.ceil(expected['samples']/config.sample_rate)
        waves,duration=scope['_decode_and_chunk_speech'](host,raw)
    wave,=waves
    del raw
    assert wave.shape==(expected['samples'],) and duration==expected['samples']/config.sample_rate
    params=SimpleNamespace(stt_config=config, request_prompt='',audio=wave)
    engine_prompt=scope['get_generation_prompt'].__func__(None,params)
    forwarded,rate=engine_prompt['multi_modal_data']['audio']
    assert forwarded is wave and rate==config.sample_rate
    text=engine_prompt['prompt']
    # The pinned context calls hf_processor(**data, return_tensors='pt') before its dtype cast.
    data=processor(text=text,audio=[forwarded],return_tensors='pt')
    data=scope['_add_vllm_audio_metadata'](data,1)
    features=data['input_features']
    assert features.dtype==torch.float32
    ids,mel=tensor_hash(data['input_ids']),tensor_hash(features)
    tokens,=data['audio_token_lengths'].tolist()
    chunks,=data['audio_chunk_counts'].tolist()
    assert tokens==scope['_compute_total_audio_tokens'](len(wave),processor.feature_extractor,processor.audio_merge_size)
    return dict(audio_sha256=expected['audio_sha256'],bytes=size,seconds=duration,default_upload_error=size_error,
                default_duration_error=duration_error,service_audio_inputs=len(waves),chunks=chunks,audio_tokens=tokens,
                prompt_sha256=sha(text.encode()),ids_sha256=ids,fp32_mel_sha256=mel,
                ids_identical_to_hf_and_sgl=all(ids==h for h in expected['logical_ids_sha256']),
                features_identical_to_hf_and_sgl=all(mel==h for h in expected['feature_sha256']),
                chunk_lengths_identical=data['audio_feature_lengths'].tolist()==expected['native_chunk_lengths'])


async def main(pilot):
    proofs=base/'evidence/inputs'
    source_lock=base/'locks/moss-vllm-sources.json'
    original=proofs/'moss-podcast-native-request-full.json'
    processor=AutoProcessor.from_pretrained(root/'models/moss',trust_remote_code=True,local_files_only=True)
    scope,config,limits=pinned_functions(read(source_lock),processor)
    assert scope['DEFAULT_MOSS_TRANSCRIBE_DIARIZE_PROMPT']==read(base/'locks/moss-paper-prompts.json')['prompts']['timestamps']
    header=dict(source_lock_sha256=sha(source_lock.read_bytes()),source_comparison_sha256=sha(original.read_bytes()),limits=limits,
                sample_rate=config.sample_rate, max_clip_s=config.max_audio_clip_s)
    reference=read(original)['rows']
    pilot_path=proofs/'moss-vllm-podcast-frontend-pilot.json'
    target=pilot_path if pilot else proofs/'moss-vllm-podcast-frontend-full.json'
    rows={}
    if not pilot:
        saved=read(pilot_path)
        assert saved['header']==header
        rows.update(saved['rows'])
    for uid in (['audio/val_000010.wav','audio/val_000011.wav'] if pilot else sorted(reference)):
        if uid not in rows:
            rows[uid]=await compare(uid,reference[uid],scope,config,limits,processor)
            row=rows[uid]
            print(uid,row['seconds'],row['ids_identical_to_hf_and_sgl'],row['features_identical_to_hf_and_sgl'],flush=True)
    result=dict(header=header,rows=rows,scope='Pinned vLLM upload, duration, mono WAV decode and model prompt functions plus the real HF processor and pinned audio metadata on CPU. Input admission checks tested separately; the longer inputs are admitted offline at their original size and duration. Hashes before the vLLM model dtype cast. No language-model decode or benchmark score.')
    if target.exists():
        assert read(target)==result
    else:
        tmp=target.with_suffix('.pending');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(target)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    asyncio.run(main(parser.parse_args().pilot))
