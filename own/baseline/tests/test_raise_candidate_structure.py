import importlib
from pathlib import Path

parse=importlib.import_module('baselines.raise.structured_candidates').parse


def test_json_and_python_literals_preserve_exact_descriptions():
    for text in ['["A bell", "A motor"]', "['A bell', 'A motor']",'```json\n["A bell", "A motor"]\n```']:
        assert parse(text,2,['Bell','Motor'])==(['A bell','A motor'],None)


def test_named_descriptions_require_complete_choice_order():
    text="[{'sound': 'bell', 'description': 'short ring'}, {'sound': 'motor', 'description': 'steady hum'}]"
    assert parse(text,2,['Bell','Motor'])==(['short ring','steady hum'],None)
    assert parse(text,2,['Motor','Bell'])[1]=='candidate_object_order_or_identity'
    assert parse(text,3,['Bell','Motor','Bird'])[1]=='candidate_count_or_type'


def test_code_is_not_executed(tmp_path):
    marker=tmp_path/'marker'
    raw=f"[__import__('pathlib').Path({str(marker)!r}).write_text('executed'), 'bell']"
    assert parse(raw,2,['A','B'])[1]=='invalid_candidate_structure'
    assert not marker.exists()


def test_no_guessing_missing_or_ambiguous_candidate():
    for raw in ['["bell"]','["bell", null]',"[{'sound':'bell'},'motor']",'["bell", "NONE"]',
                '["bell", "motor"] This means A.', '{"A":"bell","B":"motor"}']:
        assert parse(raw,2,['Bell','Motor'])[0] is None
