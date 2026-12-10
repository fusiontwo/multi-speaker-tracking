"""Audit public references and recording lists against previously published per-file reports."""
import hashlib
import json
from pathlib import Path
import subprocess
from uuid import UUID

from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate, GreedyDiarizationErrorRate
import requests


BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()


def blob(repo, revision, name):
    api = requests.get(f'https://api.github.com/repos/{repo}/contents/{name}', params={'ref': revision}, timeout=30)
    api.raise_for_status()
    entry = api.json()
    dest = ROOT / 'docs' / (revision[:8] + '-' + Path(name).name)
    if not dest.exists():
        result = requests.get(f'https://raw.githubusercontent.com/{repo}/{revision}/{name}', timeout=30)
        result.raise_for_status()
        dest.write_bytes(result.content)
    raw = dest.read_bytes()
    assert hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() == entry['sha']
    return dest, dict(repository=repo, revision=revision, path=name, sha256=hashlib.sha256(raw).hexdigest())


def scored_rows(path):
    rows = {}
    for line in path.read_text().splitlines()[3:]:
        fields = line.split()
        if fields:
            assert len(fields) == 11 and fields[0] not in rows
            rows[fields[0]] = [float(x) for x in fields[1:]]
    return rows


def repere():
    checkout = ROOT / 'src/repere'
    origin = json.loads((BASE / 'locks/sources.json').read_text())['repere']
    inputs = {}
    paths = {}
    for ext in ('uem', 'mdtm'):
        filename = f'REPERE/data/speaker/phase2.tst.{ext}'
        raw = subprocess.check_output(['git', '-C', checkout, 'show', origin['commit'] + ':' + filename])
        paths[ext] = checkout / filename
        assert paths[ext].read_bytes() == raw
        inputs[ext] = dict(repository=origin['url'], revision=origin['commit'], path=filename, sha256=hashlib.sha256(raw).hexdigest())
    for ext in ('rttm', 'eval'):
        paths[ext], inputs[ext] = blob('pyannote/hf-speaker-diarization-3.1',
            '0c6d72ac70c2dca2b11b236f5ca3d54d0c133109', f'reproducible_research/REPERE.SpeakerDiarization.Benchmark.test.{ext}')
    ref = {}
    for line in paths['mdtm'].read_text().splitlines():
        uid, ch, start, duration, kind, _, track, speaker = line.split()
        assert kind == 'speaker' and ch == '1'
        if uid not in ref:
            ref[uid] = Annotation(uri=uid)
        ref[uid][Segment(float(start), float(start) + float(duration)), track] = speaker
    uems = load_uem(paths['uem'])
    hyps = load_rttm(paths['rttm'])
    published = scored_rows(paths['eval'])
    total = published.pop('TOTAL')
    assert set(ref) == set(uems) and set(hyps) == set(published) <= set(uems)
    omitted = sorted(set(uems) - set(published))
    metric = GreedyDiarizationErrorRate(collar=0., skip_overlap=False)
    fields = [('DER_percent', 'diarization error rate', 0), ('ref_s','total',1), ('correct_s','correct',2),
              ('fa_s','false alarm',4), ('miss_s','missed detection',6), ('confusion_s','confusion',8)]
    duplicate_tracks = []
    without_duplicates = GreedyDiarizationErrorRate(collar=0., skip_overlap=False)
    optimal_speaker_mapping = DiarizationErrorRate(collar=0., skip_overlap=False)
    files = []
    for uid in sorted(published):
        result = metric(ref[uid], hyps[uid], uem=uems[uid], detailed=True)
        delta = {key: result[name] * (100 if col == 0 else 1) - published[uid][col] for key,name,col in fields}
        unique = Annotation(uri=uid)
        seen = set()
        for segment, track, speaker in ref[uid].itertracks(yield_label=True):
            if (segment, speaker) in seen:
                duplicate_tracks.append(dict(uid=uid, start=segment.start, end=segment.end, speaker=speaker))
                continue
            seen.add((segment, speaker))
            unique[segment, track] = speaker
        cleaned = without_duplicates(unique, hyps[uid], uem=uems[uid], detailed=True)
        clean_delta = {key:cleaned[name]*(100 if col == 0 else 1)-published[uid][col] for key,name,col in fields}
        optimal = optimal_speaker_mapping(unique, hyps[uid], uem=uems[uid], detailed=True)
        optimal_delta = {key:optimal[name]*(100 if col == 0 else 1)-published[uid][col] for key,name,col in fields}
        files.append(dict(uid=uid, annotated_wall_s=uems[uid].duration(), speech_s=result['total'],
                          delta_all_tracks=delta, delta_unique_speaker_intervals=clean_delta, delta_unique_hungarian=optimal_delta))
    return dict(sources=inputs, plugin_recordings=len(uems), omitted_from_legacy_scoring=omitted,
                recordings=len(files), annotated_wall_s=sum(v['annotated_wall_s'] for v in files),
                total_speech_s=sum(v['speech_s'] for v in files), legacy_reported_DER=total[0],
                legacy_rescored_DER=100*abs(metric), max_abs_per_file={k:max(abs(v['delta_all_tracks'][k]) for v in files) for k,_,_ in fields},
                exact_duplicate_annotations=duplicate_tracks, unique_intervals_legacy_DER=100*abs(without_duplicates),
                unique_intervals_max_abs={k:max(abs(v['delta_unique_speaker_intervals'][k]) for v in files) for k,_,_ in fields},
                unique_intervals_hungarian_DER=100*abs(optimal_speaker_mapping),
                unique_hungarian_max_abs={k:max(abs(v['delta_unique_hungarian'][k]) for v in files) for k,_,_ in fields},
                per_file=files, community_inference=False)


def ego4d():
    clips, challenge = blob('EGO4D/audio-visual', 'da19e63569758186bacfca4f53d92b211f6e373a',
                            'diarization/audio-only/data_preparation/clips_val.txt')
    report, paper = blob('FrenchKrab/IS2023-powerset-diarization', '6e87578f24891d5b61e0dcd0e5ab4a085a65e251',
                         'eval/powerset/pretrained/Ego4D.SpeakerDiarization.Benchmark.development.eval')
    reference = [str(UUID(uid)) for uid in clips.read_text().split()]
    published = scored_rows(report)
    total = published.pop('TOTAL')
    assert len(reference) == len(set(reference)) == len(published) == 50 and set(reference) == set(published)
    return dict(sources=[challenge,paper], clips=len(reference), ordered_rosters_match=reference==list(published),
                legacy_reference_speech_s=total[1], clip_ids=reference, raw_audio_available=False,
                required_annotations='v1/annotations/av_val.json', community_inference=False)


if __name__ == '__main__':
    result = {'REPERE_phase2':repere(), 'Ego4D_v1_val':ego4d()}
    (BASE / 'evidence/inputs/community-repere-ego4d-protocols.json').write_text(json.dumps(result,indent=2)+'\n')
    for key, item in result.items():
        print(key, {k:v for k,v in item.items() if k not in ('sources','per_file','clip_ids')})
