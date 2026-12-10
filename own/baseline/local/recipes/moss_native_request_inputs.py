"""Exercise the unmodified SGLang request builder with the Movies FLAC bytes and paper prompt."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import AutoProcessor
from sglang_omni.models.moss_transcribe_diarize import request_builders, stages
from sglang_omni.proto.request import OmniRequest, StagePayload


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
evidence = base/'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def sha(value):
    return hashlib.sha256(value).hexdigest()


def run(pilot):
    source = read(evidence/'moss-serving-ci-sources.json')
    for module in (stages,request_builders):
        path = Path(module.__file__)
        name = 'sglang_omni/models/moss_transcribe_diarize/'+path.name
        assert sha(path.read_bytes()) == source['implementation'][name]
    reference = read(evidence/'moss-movies-serving-tokens.json')['rows']
    feature_reference = {r['id']:r for r in read(evidence/'moss-movies-features-cpu.json')['rows']}
    directory = root/'data/moss-movies/validation'
    roster = {Path(row['file_name']).stem:directory/row['file_name'] for row in
              (json.loads(line) for line in (directory/'metadata.jsonl').read_text().splitlines())}
    assert roster.keys() == reference.keys()
    prompt = read(base/'locks/moss-paper-prompts.json')['prompts']['movies']
    if not pilot:
        verified = read(evidence/'moss-native-request-input-pilot.json')
        assert verified['python'] == sys.executable and verified['revision'] == source['revision']
    with stages.missing_additional_chat_templates_compat():
        processor = AutoProcessor.from_pretrained(root/'models/moss',trust_remote_code=True, local_files_only=True)
    build, _ = request_builders.make_moss_transcribe_diarize_scheduler_adapters(
        processor,processor.tokenizer,max_new_tokens=5120,context_length=4096)
    audio_id = processor.audio_token_id
    rows = {} if pilot else dict(verified['rows'])
    receipts = root/'outputs/moss-native-request-inputs'
    receipts.mkdir(exist_ok=True)
    for uid in (['val_000000','val_000145'] if pilot else sorted(reference)):
        ref = reference[uid]
        path = roster[uid]
        raw = path.read_bytes()
        assert sha(raw) == ref['source_sha256'] == feature_reference[uid]['raw_sha256']
        if uid in rows:
            assert rows[uid]['raw_sha256'] == ref['source_sha256']
            continue
        receipt = receipts/(uid+'.json')
        if receipt.is_file():
            previous = read(receipt)
            assert previous['python'] == sys.executable and previous['revision'] == source['revision']
            assert previous['row']['raw_sha256'] == ref['source_sha256']
            rows[uid] = previous['row']
            continue
        payload = StagePayload(request_id=uid,request=OmniRequest(inputs={'audio_bytes':raw,'prompt':prompt},
                               params={'temperature':0.0,'max_new_tokens':96}),data={})
        item = build(payload)
        mm, = item.req.multimodal_inputs.mm_items
        ids = item.input_ids.cpu().numpy().astype('<i8',copy=True)
        padded_digest = sha(ids.tobytes())
        spans = np.zeros(len(ids),dtype=bool)
        for start,end in mm.offsets:
            spans[start:end+1] = True
        assert np.all(ids[spans] == mm.pad_value) and not np.any(ids[~spans] == mm.pad_value)
        ids[spans] = audio_id
        lengths = mm.model_specific_data['audio_feature_lengths'].tolist()
        features = mm.feature.detach().cpu().contiguous().numpy()
        assert len(ids) == ref['hf_tokens'] and item.max_new_tokens == 96 and item.temperature == 0
        rows[uid] = dict(raw_sha256=sha(raw),logical_ids=len(ids),audio_placeholders=int(spans.sum()),
                         cache_padded_ids_sha256=padded_digest,logical_ids_sha256=sha(ids.tobytes()),
                         same_logical_ids=sha(ids.tobytes())==ref['hf_ids_sha256'],lengths=lengths,
                         same_lengths=lengths==ref['hf_lengths'],shape=list(features.shape),
                         feature_sha256=sha(features.tobytes()),
                         previous_feature_sha256=feature_reference[uid]['serving_reference_sha256'],
                         same_features=sha(features.tobytes())==feature_reference[uid]['serving_reference_sha256'])
        pending = receipt.with_suffix('.pending')
        pending.write_text(json.dumps(dict(python=sys.executable,revision=source['revision'],row=rows[uid]))+'\n')
        pending.replace(receipt)
    result = dict(revision=source['revision'],python=sys.executable,
                  packages={k:importlib.metadata.version(k) for k in ['torch','transformers','sglang','sglang-omni','torchaudio','soundfile']},
                  recordings=len(rows), logical_ids=sum(r['logical_ids'] for r in rows.values()),
                  different_id_sequences=sum(not r['same_logical_ids'] for r in rows.values()),
                  different_lengths=sum(not r['same_lengths'] for r in rows.values()),
                  different_features=sum(not r['same_features'] for r in rows.values()),rows=rows)
    out = evidence/('moss-native-request-input-'+('pilot' if pilot else 'movies')+'.json')
    tmp = out.with_suffix('.pending')
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(out)
    print({k:v for k,v in result.items() if k!='rows'},flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    run(parser.parse_args().pilot)
