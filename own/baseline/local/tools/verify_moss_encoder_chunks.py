"""Run the released MOSS acoustic weights on original Podcast chunks and test encoder batch partitioning."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from moss_transcribe_diarize.inference_utils import build_transcription_messages, prepare_inputs

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
proofs = base/'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main(device):
    uid = 'audio/val_000011.wav'
    ref = read(proofs/'moss-podcast-native-request-full.json')['rows'][uid]
    audio = root/'data/moss-google/validation'/uid
    assert sha(audio)==ref['audio_sha256']
    models = root/'models/moss'
    lock = read(base/'locks/hub.json')['moss']
    weight = models/'model-00000-of-00001.safetensors'
    assert sha(weight)==lock['files'][weight.name]['sha256']
    processor = AutoProcessor.from_pretrained(models,trust_remote_code=True,local_files_only=True)
    prompt = read(base/'locks/moss-paper-prompts.json')['prompts']['timestamps']
    data = prepare_inputs(processor,build_transcription_messages(audio,prompt),device=torch.device('cpu'))
    mel = data['input_features']
    assert list(mel.shape)==ref['feature_shapes'][0] and digest(mel)==ref['feature_sha256'][0]
    assert data['audio_feature_lengths'].tolist()==ref['native_chunk_lengths']
    indices = [0,len(mel)-1]
    # Include one complete 30-second chunk and the actual padded final chunk.
    selected = mel[indices].to(device=device)
    lengths = data['audio_feature_lengths'][indices].to(device=device)
    assert lengths[0] > lengths[1] > 0
    model = AutoModelForCausalLM.from_pretrained(models,trust_remote_code=True,local_files_only=True,
                                                dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    backbone = model.model
    encoder = backbone.whisper_encoder.to(device)
    backbone.vq_adaptor.to(device)
    forward = encoder.forward
    trials=[]
    for width in [2,1]:
        hidden=[]
        calls=[]

        def observe(features, **kwargs):
            # Use the original Whisper forward at each width. Leave all time steps
            # and the original whole-audio merge/adaptor computation intact.
            for batch in features.split(width, dim=0):
                calls.append(list(batch.shape))
                state=forward(batch,**kwargs)
                hidden.append(state.last_hidden_state)
            return type(state)(last_hidden_state=torch.cat(hidden,dim=0))

        with torch.inference_mode(), patch.object(encoder,'forward',observe):
            output, = backbone.get_audio_features(selected,lengths)
        trials.append((torch.cat(hidden,dim=0).detach().cpu(),output.detach().cpu(),calls))
    result=dict(device=device,python=sys.executable,torch=torch.__version__,dtype='bfloat16',
                model_revision=lock['revision'],checkpoint_sha256=sha(weight),audio_sha256=sha(audio),
                index=indices,full_feature_sha256=digest(mel),compared_feature_sha256=digest(selected),
                token_lengths=lengths.tolist(),encoder_call_shapes=[t[2] for t in trials])
    for i,name in enumerate(('whisper','pre_lm')):
        first,second=trials[0][i],trials[1][i]
        assert first.shape==second.shape and torch.isfinite(first).all() and torch.isfinite(second).all()
        difference=(first.float()-second.float()).abs()
        result[name]=dict(shape=list(first.shape),sha256=[digest(first),digest(second)],
                          unequal_elements=int(torch.count_nonzero(difference)),
                          max_absolute_difference=float(difference.max()))
    result['scope']='Original checkpoint Transformers CPU or GPU acoustic encoder/adaptor only. First and last native chunks of one complete raw episode. No serving or end-to-end score.'
    dest=proofs/f'moss-podcast-encoder-partition-{device}.json'
    if dest.exists():
        assert read(dest)==result
    else:
        tmp=dest.with_suffix('.pending')
        tmp.write_text(json.dumps(result,indent=2)+'\n')
        tmp.replace(dest)
    print(result['encoder_call_shapes'],result['whisper'],result['pre_lm'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device',choices=['cpu','cuda'])
    main(parser.parse_args().device)
