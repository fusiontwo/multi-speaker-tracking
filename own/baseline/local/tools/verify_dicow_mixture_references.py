"""Compare every scored Libri mixture turn with the DiCoW authors' EMMA references."""
from argparse import ArgumentParser
from collections import Counter
from decimal import Decimal
from functools import lru_cache
import hashlib
import json
import sys

from lhotse import CutSet
from dicow_runs import base, conditions, reference_path, root
from fetch_reference_assets import acquire

parser = ArgumentParser()
parser.add_argument('--pilot', action='store_true', help='Compare the first scored mixture in each split.')
args = parser.parse_args()
for release in ('emma', 'emma-scorer'):
    acquire(release)
source = root/'src/ts-asr'
sys.path[:0] = [str(source), str(source/'src')]
from txt_norm import get_text_norm
from utils.general import get_cut_recording_id, supervisions_to_seglst
normalize = lru_cache(maxsize=None)(get_text_norm('whisper_nsf'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


report = {}
for _, suffix, expected, _, _, stem in conditions:
    if suffix.startswith('lsmix-'):
        amount = suffix.split('-')[1]
        prefix = f'test-clean-{amount}mix-'
        dataset = f'librispeechmix_test-clean-{amount}mix'
    elif suffix.startswith('libri'):
        source, variant = suffix.split('-')
        amount = source.removeprefix('libri')
        prefix = variant + '_'
        dataset = f'{source}mix_{variant}'
    else:
        continue
    manifest = reference_path(stem)
    reference = root/'docs/emma'/(dataset+'.json')
    aligned = root/'docs/emma-scorer/references/single_channel_real_diar'/reference.name
    assert reference.read_bytes() == aligned.read_bytes()
    references = {}
    for r in json.loads(reference.read_bytes(), parse_float=Decimal):
        references.setdefault(r['session_id'], []).append((r['speaker'], r['words'], r['start_time'], r['end_time']))
    cutset = CutSet.from_file(manifest)
    ids = {cut.id for cut in cutset}
    assert len(ids) == len(references) == expected and {prefix+k for k in ids} == references.keys()
    counts = Counter()
    mismatches = []
    for cut in cutset:
        official = references[prefix+cut.id]
        native = supervisions_to_seglst(cut.supervisions, get_cut_recording_id(cut))
        local = [(s['speaker'], s['words'], s['start_time'], s['end_time']) for s in native]
        assert len(official) == len(local) == int(amount)
        counts['sessions'] += 1
        counts['turns'] += len(local)
        diffs = {}
        for name, key in (
            ('speaker_time', lambda sp, text, a, b: (sp, a, b)),
            ('speaker_time_verbatim', lambda sp, text, a, b: (sp, text, a, b)),
            ('speaker_time_normalized', lambda sp, text, a, b: (sp, normalize(text), a, b)),
        ):
            pub = Counter(key(*row) for row in official)
            raw = Counter(key(*row) for row in local)
            counts[name] += (pub & raw).total()
            if pub != raw:
                diffs[name] = dict(official_only=list((pub-raw).elements()), local_only=list((raw-pub).elements()))
        if diffs:
            mismatches.append(dict(cut=cut.id, differences=diffs))
        if args.pilot:
            break
    report[suffix] = dict(expected_sessions=expected, comparisons=dict(counts), different_sessions=len(mismatches),
                          first_differences=mismatches[:4], cutset_sha256=digest(manifest),
                          oracle_reference_sha256=digest(reference), diarizen_reference_sha256=digest(aligned))
    print(suffix, counts, 'sessions with differences', len(mismatches), flush=True)
dest = base/'evidence/inputs'/('dicow-mixture-emma-references'+('-pilot' if args.pilot else '')+'.json')
dest.write_text(json.dumps(report, indent=2, default=str)+'\n')
