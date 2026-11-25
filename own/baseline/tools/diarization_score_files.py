"""Locate the protocol-verified scorer output used for both acceptance and repeats."""
import hashlib
import json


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
    exported = folder / measured['official_csv']
    assert hashlib.sha256(exported.read_bytes()).hexdigest() == measured['csv_sha256']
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
        corrected = folder / 'dscore-nsf-chime.txt'
        if corrected.is_file():
            return corrected
        receipt = folder / 'reference.sha256.json'
        if not receipt.is_file():
            return None
        assert json.loads(receipt.read_text())['sha256'] == origin['test_rttm_sha256']
    return score
