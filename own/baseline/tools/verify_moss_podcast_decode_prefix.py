"""Locate the first visible serving difference and isolate feature extraction on the original Podcast WAV."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
from unittest.mock import patch

import torch
from transformers import AutoProcessor

from probe_moss_generation import ReleaseDecoder, build_transcription_messages, generate_transcription, prepare_inputs, tensor_record
from verify_moss_podcast_terminal_pair import base, inputs, read, root, sha

uid = 'audio/val_000011.wav'
hf_file = root/'outputs/moss-google-independent/val_000011.json'
server = root/'outputs/moss-native-serving-podcast11-movie-memory'
cpu_receipt = inputs/'moss-podcast11-first-text-difference.json'
cuda_receipt = inputs/'moss-podcast11-cuda-frontend-decode.json'


def ids_sha(ids):
    return hashlib.sha256(struct.pack(f'<{len(ids)}q', *ids)).hexdigest()


def write(path, value):
    if path.exists():
        assert read(path)==value, path
        return
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, indent=2)+'\n')
    pending.replace(path)


def compare_text():
    proof = read(inputs/'moss-podcast11-native-serving-coverage.json')
    assert sha(hf_file)==proof['hf_record_sha256'][1] and sha(server/'response.json')==proof['response_sha256']
    native, = (server/'observations').glob('*-generation.json')
    assert sha(native)==proof['observer_generation_sha256']
    recorded = read(native)
    tokenizer = AutoProcessor.from_pretrained(root/'models/moss', trust_remote_code=True, local_files_only=True).tokenizer
    ids = recorded['token_ids']
    assert ids_sha(ids)==recorded['token_ids_i64le_sha256']
    sgl_text = read(server/'response.json')['text']
    hf = read(hf_file)
    assert tokenizer.decode(ids, skip_special_tokens=True).strip()==sgl_text
    shared = len(os.path.commonprefix([sgl_text,hf['raw_text']]))
    assert shared==proof['actual_text_prefix_chars']
    # Capture only through the first visible disagreement. Retokenization of
    # generated text can choose different boundaries from the emitted tokens.
    for n in range(1,len(ids)+1):
        prefix = tokenizer.decode(ids[:n],skip_special_tokens=True)
        assert sgl_text.startswith(prefix)
        if len(prefix)>shared:
            break
    assert prefix[:shared]==hf['raw_text'][:shared] and prefix[shared]!=hf['raw_text'][shared]
    reconstructions = {}
    for backend, text, original in [('sglang',sgl_text,recorded['token_ids_i64le_sha256']),
                                     ('transformers',hf['raw_text'],hf['generation']['observed']['generated_ids_i64le_sha256'])]:
        retraced = tokenizer.encode(text,add_special_tokens=False)+[tokenizer.eos_token_id]
        reconstructions[backend] = dict(emitted_sha256=original, retokenized_sha256=ids_sha(retraced),
                                        retokenized_count=len(retraced), same_ids=ids_sha(retraced)==original)
    result = dict(file=uid, original_audio_sha256=proof['raw_sha256'], source_receipt_sha256=sha(inputs/'moss-podcast11-native-serving-coverage.json'),
                  native_generated_ids_sha256=ids_sha(ids), common_text_chars=shared, prefix_native_ids=ids[:n],
                  prefix_budget=n, published_tokenizer_sha256=sha(root/'models/moss/tokenizer.json'),
                  first_text_difference=[hf['raw_text'][shared-10:shared+10],sgl_text[shared-10:shared+10]],
                  reencoding=reconstructions)
    write(cpu_receipt,result)
    return result


def generate_prefix():
    proof = compare_text()
    if cuda_receipt.exists():
        existing = read(cuda_receipt)
        assert existing['text_control_sha256']==sha(cpu_receipt)
        return
    cuda = torch.device('cuda')
    audio = root/'data/moss-google/validation'/uid
    assert sha(audio)==proof['original_audio_sha256']
    frontend = read(inputs/'moss-podcast-native-request-full.json')['rows'][uid]
    decoder = ReleaseDecoder('cuda')
    messages = build_transcription_messages(audio, prompt=decoder.prompts['timestamps'])
    cpu = prepare_inputs(decoder.processor, messages, device=torch.device('cpu'))
    cpu_features = cpu['input_features']
    assert tensor_record(cpu_features)['sha256']==frontend['feature_sha256'][0]
    assert tensor_record(cpu['input_ids'])['sha256']==frontend['logical_ids_sha256'][0]
    assert cpu['audio_feature_lengths'].tolist()==frontend['native_chunk_lengths']
    native = proof['prefix_native_ids']
    generate = decoder.model.generate
    evidence = {}
    for mode in ('official_cuda','serving_features'):
        record = {}
        def inspect(**kwargs):
            mel = kwargs['input_features']
            record['direct_inputs'] = {k:tensor_record(v) for k,v in kwargs.items() if torch.is_tensor(v)}
            for k in ('input_ids','attention_mask','audio_feature_lengths','audio_chunk_mapping'):
                assert torch.equal(cpu[k],kwargs[k].detach().cpu())
            direct = mel.detach().cpu()
            record['feature_changes_fp32'] = int(torch.count_nonzero(direct!=cpu_features))
            record['feature_changes_bf16'] = int(torch.count_nonzero(direct.bfloat16()!=cpu_features.bfloat16()))
            record['feature_elements'] = direct.numel()
            if mode=='serving_features':
                assert record['direct_inputs']==evidence['official_cuda']['direct_inputs']
                kwargs['input_features'] = cpu_features.to(mel.device)
            # Read the tensor actually received by the Whisper encoder after
            # the released model has applied its dtype conversion.
            def encoder_input(module, args):
                assert 'whisper_input' not in record
                record['whisper_input'] = tensor_record(args[0])
            with decoder.model.model.whisper_encoder.register_forward_pre_hook(encoder_input):
                output = generate(**kwargs)
            record['ids'] = output[0,kwargs['input_ids'].shape[1]:].tolist()
            return output
        with patch.object(decoder.model,'generate',inspect):
            result = generate_transcription(decoder.model,decoder.processor,messages,max_new_tokens=len(native),
                                            do_sample=False,device=cuda,dtype=decoder.dtype)
        assert len(record['ids'])==result['generated_tokens']==len(native)
        record['decoded_text'] = result['text']
        record['first_token_difference_from_sglang_zero_based'] = next(
            (i for i,(a,b) in enumerate(zip(record['ids'],native,strict=True)) if a!=b),None)
        evidence[mode] = record
    assert read(hf_file)['raw_text'].startswith(evidence['official_cuda']['decoded_text'])
    direct_ids, substituted_ids = (row['ids'] for row in evidence.values())
    result = dict(file=uid, audio_sha256=sha(audio), checkpoint=decoder.runtime['checkpoint'],
                  text_control_sha256=sha(cpu_receipt), cpu_sglang_features_sha256=frontend['feature_sha256'][0],
                  prefix_tokens=len(native), gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  first_token_difference_from_feature_substitution_zero_based=next(
                      (i for i,(a,b) in enumerate(zip(direct_ids,substituted_ids,strict=True)) if a!=b),None),
                  runs=evidence, scope='Full original audio, greedy decode through the previously observed first text disagreement. Only the pre-encoder Mel tensor is substituted for the second run. This observes a prefix and does not score the corpus or establish the cause of EOS.')
    write(cuda_receipt,result)
    print([(name,row['first_token_difference_from_sglang_zero_based'],row['feature_changes_bf16']) for name,row in evidence.items()],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('text','cuda'))
    if parser.parse_args().stage=='text':
        print(compare_text()['prefix_budget'])
    else:
        generate_prefix()
