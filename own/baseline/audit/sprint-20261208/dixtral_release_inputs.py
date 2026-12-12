"""Bind the scored SDM manifest and failed recording to the publisher's WAVs and released recipe."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from typing import NamedTuple


class Source(NamedTuple):
    repository: str
    revision: str
    file: str


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = ROOT/'.artifacts'
CORPUS = ART/'outputs/dixtral-asr-torch210-nsf-primary'
PUBLISHER = HERE.parent/'reaudit-diarizen/out/nsf/paths_info.jsonl'
SOURCES = [
    Source('mt-asr-data-prep','276833f793b77a1e2f25f2509adfcf31a64f57c4','dataset_scripts/prepare_notsofar.sh'),
    Source('lhotse-butf','7d6fc89c0eff347c050d653d9b9ed5acd4027290','lhotse/recipes/notsofar1.py'),
    Source('dixtral','5f5a57f1b99cea3d5cb3bedd80f0efd470b0e453','src/data/local_datasets.py'),
    Source('dixtral','5f5a57f1b99cea3d5cb3bedd80f0efd470b0e453','src/train.py'),
]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    source_files = {}
    for repo, revision, file in SOURCES:
        checkout = ART/'src'/repo
        published = subprocess.check_output(['git','-C',str(checkout),'show',f'{revision}:{file}'])
        assert (checkout/file).read_bytes() == published
        source_files[f'{repo}/{file}'] = dict(revision=revision, sha256=hashlib.sha256(published).hexdigest())
    release = {v['path']:v for line in PUBLISHER.read_text().splitlines() for v in json.loads(line)}
    archive = json.loads((CORPUS/'score.json').read_bytes())
    frontend = json.loads((HERE/'dixtral-frontend.json').read_bytes())
    ids, focus = {}, {}
    for group in archive['groups']:
        attempt = CORPUS/group['attempt']
        ref = attempt/'reference.jsonl.gz'
        assert sha(ref) == json.loads((attempt/'runtime.json').read_bytes())['inputs']
        for cut in map(json.loads,gzip.decompress(ref.read_bytes()).splitlines()):
            rec = cut['recording']
            assert cut['channel'] == 0 and cut['type'] == 'MonoCut' and cut['start'] == 0
            assert rec['sampling_rate'] == 16000 and abs(cut['duration']*16000-rec['num_samples']) <= 1
            assert not rec.get('transforms') and not cut.get('transforms')
            src, = rec['sources']
            assert src['type'] == 'file' and src['channels'] == [0]
            wav = Path(src['source'])
            rel = wav.relative_to((ART/'data/nsf-audio').resolve())
            assert str(rel).startswith('benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG/')
            assert wav.name == 'ch0.wav' and wav.parent.name.startswith('sc_')
            assert rec['id'] not in ids and rec['id'] == f'sdm_{wav.parents[1].name}_{wav.parent.name}'
            digest = sha(wav)
            assert digest == release[str(rel)]['lfs']['oid'] and wav.stat().st_size == release[str(rel)]['size']
            ids[rec['id']] = digest
            if cut['id'] in frontend:
                trace = frontend[cut['id']]
                assert digest == trace['wav_sha256'] and len(trace['chunks']) == 12
                assert all(r['feature_max_error'] == 0 for r in trace['chunks'])
                focus[cut['id']] = dict(wav=str(rel), sha256=digest, feature_windows_bit_exact=12)
    assert len(ids) == archive['cuts'] == 160 and focus.keys() == frontend.keys()
    result = dict(release='microsoft/NOTSOFAR@ba8fd0f034ce185fe4d24f47e53b4b8194795f07', lfs_receipt=sha(PUBLISHER),
                  scored_manifest=archive['manifest_sha256'], recordings=len(ids), all_scored_wavs_equal_lfs=True,
                  channel_zero_full_without_transform=len(ids), recording_digest=hashlib.sha256(
                    json.dumps(ids,sort_keys=True).encode()).hexdigest(), paired_recordings=focus, source_files=source_files)
    out = HERE/'dixtral-release-inputs.json'
    temp = out.with_suffix('.pending')
    temp.write_text(json.dumps(result,indent=2)+'\n')
    temp.replace(out)


if __name__ == '__main__':
    main()
