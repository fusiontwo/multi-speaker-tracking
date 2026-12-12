"""Compare independently produced, released DiariZen RAMC predictions on hash-bound inputs."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from urllib.request import urlopen
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = (ROOT / '.artifacts').resolve()
REV = '6d92776a51c744b3c5c2238f38259150b0b68063'
REPO = 'aircaps/AirCaps-Diarization-Benchmark'
REMOTE = f'https://raw.githubusercontent.com/{REPO}/{REV}/'
WORK = ART / 'outputs/diarizen-v2-ramc/external-audit-6d92776'
hash256 = lambda data: hashlib.sha256(data).hexdigest()


def raw_url(url):
    with urlopen(url, timeout=30) as response:
        data = response.read(3_000_001)
    assert 0 < len(data) <= 3_000_000
    return data


def store(path, data):
    if path.exists() and path.read_bytes() == data:
        return
    tmp = path.with_suffix(path.suffix + '.pending')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def remote_file(name):
    path = WORK / name.replace('/', '--')
    if not path.exists():
        store(path, raw_url(REMOTE + name))
    return path.read_bytes()


def participant_reference(source, uid):
    out = []
    for line in source.decode().splitlines():
        match = re.match(r'\[([\d.]+),\s*([\d.]+)\]\s+(\S+)', line)
        if not match:
            continue
        start, end = map(float, match.group(1, 2))
        speaker = match[3]
        if speaker != 'G00000000' and end > start:
            out.append(f'SPEAKER {uid} 1 {start:.3f} {end-start:.3f} <NA> <NA> {speaker} <NA> <NA>\n')
    return ''.join(out).encode()


def partition(data, uid):
    from collections import defaultdict
    from decimal import Decimal
    groups = defaultdict(list)
    for line in data.decode().splitlines():
        entry = line.split()
        assert len(entry) == 10 and entry[0:3] == ['SPEAKER', uid, '1']
        groups[entry[7]].append((Decimal(entry[3]), Decimal(entry[4])))
    return sorted(sorted(v) for v in groups.values())


def activity_difference(left, right, end=None):
    from collections import defaultdict
    from functools import lru_cache

    events = defaultdict(list)
    for side, groups in enumerate((left, right)):
        for speaker, spans in enumerate(groups):
            for start, duration in spans:
                t0 = start * 10**9
                t1 = (start + duration) * 10**9
                assert int(t0) == t0 and int(t1) == t1 and t1 > t0 >= 0, (side, speaker, start, duration)
                if end is not None:
                    t1 = min(t1,end)
                    if t0 >= t1:
                        continue
                events[int(t0)].append((side, speaker, 1))
                events[int(t1)].append((side, speaker, -1))
    active = [defaultdict(int), defaultdict(int)]
    common = [[0] * len(right) for _ in left]
    count_changed = count_abs = possible = 0
    previous = 0
    for now, changes in sorted(events.items()):
        span = now - previous
        a, b = (set(group) for group in active)
        if len(a) != len(b):
            count_changed += span
            count_abs += span * abs(len(a) - len(b))
        possible += span * min(len(a), len(b))
        for i in a:
            for j in b:
                common[i][j] += span
        for side, speaker, change in changes:
            active[side][speaker] += change
            assert active[side][speaker] >= 0
            if not active[side][speaker]:
                del active[side][speaker]
        previous = now
    assert not any(active) and max(len(left),len(right)) < 12

    @lru_cache(None)
    def matched(i, used):
        if i == len(left):
            return 0
        scores = [matched(i+1, used)]
        scores.extend(overlap + matched(i+1,used | (1 << j))
                      for j, overlap in enumerate(common[i]) if overlap and not used & (1 << j))
        return max(scores)

    confusion = possible - matched(0, 0)
    assert confusion >= 0
    return dict(local_speakers=len(left), external_speakers=len(right),
                count_changed_ns=count_changed, absolute_count_difference_speaker_ns=count_abs,
                assignment_difference_speaker_ns=confusion)


def activity_controls():
    from decimal import Decimal as D
    a=[[(D('0'),D('.010'))],[(D('.010'),D('.010'))]]
    split=[[(D('0'),D('.020'))]]
    short=[a[0],[(D('.011'),D('.009'))]]
    def counts(b):
        r=activity_difference(a,b)
        return (r['count_changed_ns'],r['absolute_count_difference_speaker_ns'],r['assignment_difference_speaker_ns'])
    assert counts(a)==counts(a[::-1])==(0,0,0)
    assert counts(split)==(0,0,10_000_000) and counts(short)==(1_000_000,1_000_000,0)
    clipped=activity_difference(a,short,10_000_000)
    assert not clipped['count_changed_ns'] and not clipped['assignment_difference_speaker_ns']


def git_object(data):
    return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()


def main(provenance_only=False):
    if not provenance_only:
        WORK.mkdir(exist_ok=True)
    def published_file(name):
        return raw_url(REMOTE+name) if provenance_only else remote_file(name)
    local = json.loads((ART / 'data/diarization-benchmarks/ramc/manifest.json').read_bytes())
    origin = json.loads((ART / 'data/ramc/origin.json').read_bytes())['files']
    hub = json.loads((ROOT / 'locks/hub.json').read_bytes())
    source = published_file('runners/setup_assets.py').decode()
    runner = published_file('runners/diarizen.py').decode()
    for name in ('diarizen-v2', 'embedding'):
        assert hub[name]['revision'] in source
    assert 'pipe.embedding_batch_size=128' in runner
    manifest = json.loads(published_file('datasets/manifest.json'))
    external = {r['id']: r for r in manifest if r['dataset'] == 'ramc'}
    preds = WORK / 'predictions'
    listing = WORK / 'git-blobs.json'
    listing_data=listing.read_bytes() if listing.is_file() else raw_url(f'https://api.github.com/repos/{REPO}/contents/outputs/rttm/diarizen/ramc?ref={REV}')
    if not provenance_only:
        preds.mkdir(exist_ok=True)
        store(listing,listing_data)
    blobs = {Path(r['name']).stem: r['sha'] for r in json.loads(listing_data) if r['type'] == 'file' and r['name'].endswith('.rttm')}
    uids = sorted(external)
    assert len(uids) == len(local) == 43 and set(uids) == set(blobs) == {r['uid'] for r in local}
    local_by_id = {r['uid']: r for r in local}
    sets = {key: [] for key in ('A', 'B', 'external')}
    rows = {}
    all_ref, all_uem = [], []
    activity_controls()
    from decimal import Decimal
    local_runs = {}
    for side, name in [('A', 'diarizen-v2-ramc'), ('B', 'diarizen-v2-independent-ramc')]:
        folder = ART / 'outputs' / name
        local_runs[side] = {r['uri']: r for r in json.loads((folder / 'recordings.json').read_bytes())}
        sets[side] = [folder / (uid + '.rttm') for uid in uids]
    for i, uid in enumerate(uids):
        row, ext = local_by_id[uid], external[uid]
        assert row['original_wav_sha256'] == origin[uid+'.wav'] == ext['audio_sha256']
        assert abs(row['frames']/16000 - ext['duration']) < .00051
        transcript = (ART / 'data/ramc/transcripts' / (uid+'.txt')).read_bytes()
        assert hash256(transcript) == row['original_txt_sha256']
        ref = participant_reference(transcript, uid)
        uem = f"{uid} 1 0.000 {ext['duration']:.3f}\n".encode()
        assert hash256(ref) == ext['rttm_sha256'] and hash256(uem) == ext['uem_sha256']
        all_ref.append(ref)
        all_uem.append(uem)
        path = preds / (uid+'.rttm')
        data_by_side={key:sets[key][i].read_bytes() for key in ('A','B')}
        data=next((v for v in data_by_side.values() if git_object(v)==blobs[uid]),None)
        if data is None:
            data=path.read_bytes() if path.is_file() else raw_url(REMOTE+'outputs/rttm/diarizen/ramc/'+path.name)
        assert git_object(data)==blobs[uid]
        if not provenance_only:
            store(path,data)
        data_by_side['external']=data
        sets['external'].append(path)
        partitions = {}
        digest = {}
        for key,pred in data_by_side.items():
            digest[key] = hash256(pred)
            if key != 'external':
                src = local_runs[key][uid]
                assert src['input_sha256'] == row['sha256'] and src['output_sha256'] == digest[key]
            partitions[key] = partition(pred, uid)
        if i == 0:
            renamed = []
            for line in data.decode().splitlines():
                fields = line.split()
                fields[7] = 'renamed_' + fields[7]
                renamed.append(' '.join(fields))
            assert partition(('\n'.join(renamed)+'\n').encode(), uid) == partitions['external']
        physical_end=Decimal(row['frames'])*10**9/16000
        uem_end=Decimal(uem.decode().split()[-1])*10**9
        assert physical_end==int(physical_end) and uem_end==int(uem_end)
        scopes={'raw':None,'waveform':int(physical_end),'published_uem':int(uem_end)}
        comparison={scope:activity_difference(partitions['A'],partitions['external'],end)
                    for scope,end in scopes.items()}
        rows[uid] = dict(audio_sha256=ext['audio_sha256'], ref_sha256=hash256(ref), uem_sha256=hash256(uem),
                         hypothesis_sha256=digest, external_blob=blobs[uid], local_AB_partition=partitions['A']==partitions['B'],
                         local_external_partition=partitions['A']==partitions['external'],
                         activity_difference=comparison, waveform_end_ns=int(physical_end),uem_end_ns=int(uem_end))
        delta=comparison['raw']
        if rows[uid]['local_external_partition']:
            assert not (delta['count_changed_ns'] or delta['assignment_difference_speaker_ns'])
    if provenance_only:
        result=dict(commit=REV, checkpoint=hub['diarizen-v2']['revision'],embedding=hub['embedding']['revision'],
                    runner_sha256=hash256(runner.encode()),listing_sha256=hash256(listing_data),external_batch=128,
                    files=len(rows),rows=rows,AB_identical=sum(r['hypothesis_sha256']['A']==r['hypothesis_sha256']['B'] for r in rows.values()),
                    A_external_identical=sum(r['hypothesis_sha256']['A']==r['hypothesis_sha256']['external'] for r in rows.values()),
                    A_external_same_partition=sum(r['local_external_partition'] for r in rows.values()),
                    reference_sha256=hash256(b''.join(all_ref)),uem_sha256=hash256(b''.join(all_uem)))
        store(HERE/'ramc-external-provenance.json',(json.dumps(result,indent=1)+'\n').encode())
        print({k:v for k,v in result.items() if k not in ('rows','listing_sha256','runner_sha256')})
        return
    sys.path.insert(0, str(ROOT / 'tools'))
    import diarizen_aishell_error_components as scorer
    from scorelib.uem import load_uem
    ref_file, uem_file = WORK/'external.ref.rttm', WORK/'full.uem'
    store(ref_file, b''.join(all_ref))
    store(uem_file, b''.join(all_uem))
    uem = load_uem(str(uem_file))
    scores = {}
    historical = ART/'data/ramc-speaker-reference/rttm'
    for ref_type, reference in [('external_millisecond', ref_file), ('historical_participants', historical)]:
        for side, paths in sets.items():
            key = ref_type+'_'+side
            # The existing audited helper normally synthesizes a UEM. Supply the published one to both arms.
            with patch.object(scorer, 'gen_uem', return_value=uem):
                counts = scorer.components(reference, paths, WORK/(key+'.nist.txt'))
            assert set(counts) == set(uids)|{'ALL'}
            total = counts['ALL']
            der = 100 * sum(total[k] for k in ('miss', 'false_alarm', 'confusion')) / total['reference']
            scores[key] = dict(DER=der, components_us=total, per_meeting=counts)
    published, = [r for r in json.loads(remote_file('results/verification.json'))['cells']
                  if r['model']=='DiariZen Large v2' and r['dataset']=='ramc' and r['origin']=='rescored']
    result = dict(commit=REV, hypothesis='H-DZ-RAMC-EXT', checkpoint=hub['diarizen-v2']['revision'],
                  embedding=hub['embedding']['revision'], external_batch=128, files=len(rows), rows=rows, scores=scores,
                  published=published, native_minus_external_scorer_pp=scores['external_millisecond_external']['DER']-published['recomputed'],
                  same_physical_host_verified=False, verification_inputs={p.name:hash256(p.read_bytes())
                  for p in [HERE/'overnight-registration.md',Path(__file__),listing,ref_file,uem_file,historical]})
    store(HERE/'ramc-external.json', (json.dumps(result, indent=1)+'\n').encode())


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--provenance-only',action='store_true')
    main(parser.parse_args().provenance_only)
