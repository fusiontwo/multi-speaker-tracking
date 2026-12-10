"""Which direct official-implementation check (tools/dicow_official_tree_check.py with the release torch 2.7.0 environment and
the untouched commit) belongs to a DiCoW condition, and its result. Used by tools/reproduce.py --freeze,
tools/remaining_conditions.py and tools/acceptance_test.py."""
import json
from pathlib import Path

base = Path(__file__).resolve().parents[1]
CORPORA = {'AMI SDM': 'ami-sdm', 'AMI IHM-mix': 'ami-ihm', 'NOTSOFAR-1': 'nsf', 'LibriSpeechMix 1': 'lsmix-1', 'LibriSpeechMix 2': 'lsmix-2',
           'LibriSpeechMix 3': 'lsmix-3', 'Libri2Mix both': 'libri2-both', 'Libri2Mix clean': 'libri2-clean', 'Libri3Mix both': 'libri3-both',
           'Libri3Mix clean': 'libri3-clean'}


def check_name(dataset, condition):
    corpus = next((v for k, v in CORPORA.items() if dataset.startswith(k)), None)
    return corpus and f"torch270-{corpus}-{'diar' if 'DiariZen' in condition else 'oracle'}"


def check_result(dataset, condition):
    """dict(name, evidence, identical) or dict(name, evidence=None) while the check has not run."""
    name = check_name(dataset, condition)
    evidence = base/'evidence/inputs'/f'dicow-official-tree-{name}.json'
    if not name or not evidence.is_file():
        return dict(name=name, evidence=None, identical=None)
    data = json.loads(evidence.read_bytes())
    same, total = data['byte_identical_hypothesis_and_reference_files']
    return dict(name=name, evidence=str(evidence.relative_to(base)), files=[same, total],
                identical=same == total and not data['sessions_with_different_error_counts'])
