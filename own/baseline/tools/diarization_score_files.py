"""Locate the protocol-verified scorer output used for both acceptance and repeats."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re


def verify_nemo_logged_score(folder, log):
    """Check the first corpus score printed by the original raw-audio entry point."""
    score = json.loads((folder / 'score.json').read_text())
    marker = f"Evaluating the model on the {score['recordings']} audio segments..."
    prefix, marker_found, evaluation = log.partition(marker)
    assert marker_found and 'No saved prediction tensors found' in prefix
    pattern = (r'Cumulative Results for collar 0\.0 sec and ignore_overlap False:\s*'
               r'\| FA: ([\d.]+) \| MISS: ([\d.]+) \| CER: ([\d.]+) \| DER: ([\d.]+) '
               r'\| Spk\. Count Acc\. ([\d.]+) \| Spk\. Count MAE: ([\d.]+)')
    match = re.search(pattern, evaluation)
    assert match, f'Missing native score in {folder.name}'
    keys = ('false_alarm_percent', 'miss_percent', 'confusion_percent', 'DER_percent',
            'SCA_percent', 'speaker_count_MAE')
    for key, printed in zip(keys, match.groups(), strict=True):
        scale = 1 if key == 'speaker_count_MAE' else 100
        assert abs(float(printed) - score[key] / scale) <= .000050001, (folder.name, key, printed, score[key])


def verify_community_report(folder, measured, receipt):
    protocol = folder/'protocol'
    registry = (protocol/'database.yml').read_bytes()
    assert hashlib.sha256(registry).hexdigest() == receipt['registry_sha256']
    assert hashlib.sha256((protocol/'test.uem').read_bytes()).hexdigest() == receipt['uem_sha256']
    exported = folder / measured['official_csv']
    assert hashlib.sha256(exported.read_bytes()).hexdigest() == measured['csv_sha256']
    records = json.loads((folder / 'recordings.json').read_text())
    uris = {r['uri'] for r in records}
    assert len(uris) == len(records) == receipt['records']
    assert set((protocol/'test.lst').read_text().splitlines()) == uris
    if receipt['mode']=='aishell4':
        import yaml
        declaration = yaml.safe_load(registry)['Protocols']['Evalaishell4']['SpeakerDiarization']['Benchmark']['test']
        assert declaration['channel'] == receipt['audio_channel'] == 0
        assert all(r['audio_channel']==0 for r in records)
        route_file = folder / 'microphone1-transport.json'
        if route_file.is_file():
            route = json.loads(route_file.read_bytes())
            opened = json.loads((folder/'microphone1-open-files.json').read_bytes())
            native = {r['uri']:r for r in records}
            assert route['registry_sha256'] == receipt['registry_sha256']
            assert route['initial_protocol_sha256'] == hashlib.sha256((folder/'protocol.json').read_bytes()).hexdigest()
            rendered = set(route['routed'])
            original = set(route['original_encoding'])
            assert rendered == opened.keys() == route['verified_pcm'].keys()
            assert original.isdisjoint(rendered) and original | rendered == native.keys()
            for uid in rendered:
                entry = route['verified_pcm'][uid]
                assert entry['source_sha256'] == native[uid]['input_sha256']
                assert (protocol/'audio'/(uid+'.flac')).resolve() == Path(entry['waveform']) == Path(opened[uid]['open_file'])
                with Path(entry['waveform']).open('rb') as stream:
                    assert hashlib.file_digest(stream, 'sha256').hexdigest() == entry['wav_sha256']
    with exported.open(newline='') as stream:
        rows = csv.reader(stream)
        fields, units = next(rows), next(rows)
        headings = list(zip(fields, units))
        der = headings.index(('diarization error rate', '%'))
        duration = headings.index(('total', ''))
        errors = [headings.index((name, '')) for name in ('false alarm', 'missed detection', 'confusion')]
        assert next(rows)[0] == 'item'
        rows = list(rows)
    assert len(rows) == len(uris) + 1 and {row[0] for row in rows} == uris | {'TOTAL'}
    total, = (row for row in rows if row[0] == 'TOTAL')
    for index in [duration, *errors]:
        value = math.fsum(float(row[index]) for row in rows if row[0] != 'TOTAL')
        assert math.isclose(float(total[index]), value, rel_tol=1e-10, abs_tol=1e-8)
    computed = 100 * sum(float(total[i]) for i in errors) / float(total[duration])
    assert math.isclose(computed, float(total[der]), abs_tol=1e-8, rel_tol=1e-10)
    assert math.isclose(float(total[der]), measured['DER_percent'], abs_tol=1e-10, rel_tol=0)


def community_score_file(folder):
    score = folder / 'score.json'
    if not score.is_file():
        return None
    measured = json.loads(score.read_text())
    if measured.get('scorer') != 'DiarizationErrorRate' or measured.get('in_memory') is not True:
        return None
    receipt = json.loads((folder / 'protocol.json').read_text())
    assert not receipt['pilot'] and receipt['source_commit'] == measured['source_commit']
    assert receipt['num_speakers'] == 'auto' and not receipt['optimize']
    verify_community_report(folder, measured, receipt)
    return score


def diarizen_score_file(folder, channel, baseline):
    score = folder / 'dscore.txt'
    if not score.is_file():
        return None
    precise = folder / 'dscore-precise.txt'
    if precise.is_file():
        score = precise
    if channel == 'nsf':
        origin = json.loads((baseline / 'evidence/inputs/diarizen-nsf-reference.json').read_text())
        assert origin['training_normalized_exact'] == origin['training_speaker_partition_exact'] == 526
        official = json.loads((baseline/'evidence/inputs/diarizen-nsf-challenge-eval.json').read_text())
        assert official['scored_rttm_sha256'] == origin['test_rttm_sha256'] and official['all_mapped_turns_identical']
        assert official['meetings'] == 80 and official['recordings'] == len(official['rows']) == 160
        assert {r['uid']:r['scored_rttm_sha256'] for r in official['rows']} == {r['uid']:r['sha256'] for r in origin['test']}
        corrected = folder / 'dscore-nsf-chime.txt'
        if corrected.is_file():
            return corrected
        receipt = folder / 'reference.sha256.json'
        if not receipt.is_file():
            return None
        assert json.loads(receipt.read_text())['sha256'] == origin['test_rttm_sha256']
    return score
