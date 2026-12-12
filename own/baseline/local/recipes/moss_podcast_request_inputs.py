"""Compare the collaborator's native request builder with the release frontend on complete Podcast WAVs."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
from transformers import AutoProcessor
from sglang_omni.models.moss_transcribe_diarize import request_builders, stages
from sglang_omni.proto.request import OmniRequest, StagePayload

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
inputs = base / 'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def publish(path, result):
    if path.is_file():
        assert read(path) == result
        return
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(result, indent=2) + '\n')
    tmp.replace(path)


def compare(builder, processor, path, ref, budget):
    raw = path.read_bytes()
    assert checksum(raw) == ref['audio_sha256']
    # The published long CI sends no custom prompt and explicitly requests 65,536 tokens.
    request = OmniRequest(inputs={'audio_bytes': raw},
                          params={'temperature': 0.0, 'max_new_tokens': budget})
    item = builder(StagePayload(request_id=path.stem, request=request, data={}))
    mm, = item.req.multimodal_inputs.mm_items
    ids = item.input_ids.cpu().numpy().astype('<i8', copy=True)
    masked = np.zeros(len(ids), dtype=bool)
    for start, end in mm.offsets:
        assert 0 <= start <= end < len(ids) and not masked[start:end+1].any()
        masked[start:end+1] = True
    assert (ids[masked] == mm.pad_value).all() and not (ids[~masked] == mm.pad_value).any()
    ids[masked] = processor.audio_token_id
    lengths = mm.model_specific_data['audio_feature_lengths'].tolist()
    features = mm.feature.cpu().contiguous().numpy()
    assert features.dtype == np.float32 and item.max_new_tokens == budget and item.temperature == 0
    expected_lengths = [375] * (ref['chunks']-1) + [ref['last_chunk_audio_tokens']]
    expected_shape = ref['cpu_full_frontend_shape']
    ids_hash = checksum(ids.tobytes())
    feature_hash = checksum(memoryview(features).cast('B'))
    return dict(audio_sha256=ref['audio_sha256'], samples=ref['frames'], chunks=len(lengths),
                feature_shapes=[list(features.shape),expected_shape],
                feature_sha256=[feature_hash,ref['cpu_full_frontend_sha256']],
                identical_features=list(features.shape)==expected_shape and feature_hash==ref['cpu_full_frontend_sha256'],
                native_ids=len(ids), hf_ids=ref['expanded_prompt_tokens'],
                logical_ids_sha256=[ids_hash,ref['full_input_ids_sha256']],
                identical_prompt_ids=ids_hash==ref['full_input_ids_sha256'],
                audio_placeholders=int(masked.sum()), native_chunk_lengths=lengths,
                identical_chunk_lengths=lengths==expected_lengths and int(masked.sum())==ref['audio_tokens'],
                requested_output_tokens=item.max_new_tokens)


def main(pilot):
    git_lock = read(inputs / 'moss-serving-ci-sources.json')
    for module in (stages, request_builders):
        path = Path(module.__file__)
        assert checksum(path.read_bytes()) == git_lock['implementation']['sglang_omni/models/moss_transcribe_diarize/'+path.name]
    release = read(base / 'locks/moss-google.json')
    origins = {r['rfilename'].removeprefix('validation/'):r['lfs']['sha256']
               for r in release['files'] if r['rfilename'].endswith('.wav')}
    front = inputs / 'moss-podcast-frontends.json'
    reference = read(front)
    assert len(origins)==25 and reference['rows'].keys()==origins.keys() and release['sha']==reference['dataset_revision']
    ci = read(inputs / 'moss-serving-comparison.json')['cohorts']['google']
    budget = ci['ci_requested_max_new_tokens']
    assert budget == ci['raw_requested_max_new_tokens'] == 65536
    prompt = read(base / 'locks/moss-paper-prompts.json')['prompts']['timestamps']
    assert request_builders.DEFAULT_TRANSCRIBE_DIARIZE_PROMPT == prompt
    checkpoint = root / 'models/moss'
    context = read(checkpoint / 'config.json')['text_config']['max_position_embeddings']
    with stages.missing_additional_chat_templates_compat():
        proc = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True)
    build, _ = request_builders.make_moss_transcribe_diarize_scheduler_adapters(proc, proc.tokenizer, budget, context)
    identity = dict(revision=git_lock['revision'], dataset_revision=release['sha'], python=sys.executable,
                    packages={k:importlib.metadata.version(k) for k in ('torch','transformers','sglang','sglang-omni','soundfile')},
                    hf_frontend_receipt_sha256=checksum(front.read_bytes()), prompt_sha256=checksum(prompt.encode()),
                    checkpoint=read(base / 'locks/hub.json')['moss']['revision'], context=context)
    fixed = ['audio/val_000010.wav','audio/val_000011.wav']
    keys = fixed if pilot else sorted(origins)
    stage = root / 'outputs/moss-podcast-native-request-inputs'
    stage.mkdir(exist_ok=True)
    rows = {}
    for uid in keys:
        path = root / 'data/moss-google/validation' / uid
        ref = reference['rows'][uid]
        assert origins[uid]==ref['audio_sha256']
        target = stage / (path.stem+'.json')
        if target.is_file():
            saved = read(target)
            with path.open('rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==ref['audio_sha256']
            assert saved['identity']==identity and saved['row']['audio_sha256']==ref['audio_sha256']
            row = saved['row']
        else:
            row = compare(build,proc,path,ref,budget)
            publish(target,dict(identity=identity,row=row))
        rows[uid] = row
        print(uid,row['chunks'],row['identical_features'],row['identical_prompt_ids'],flush=True)
    totals = {k:sum(r[k] for r in rows.values()) for k in ('chunks','native_ids','identical_features','identical_prompt_ids','identical_chunk_lengths')}
    publish(inputs/('moss-podcast-native-request-'+('pilot' if pilot else 'full')+'.json'),
            dict(**identity,rows=rows,totals=totals,
                 scope='CPU request preprocessing from complete original WAVs. Prompt comparison restores logical audio IDs after SGLang request-cache padding. No encoder, text generation or corpus score.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args().pilot)
