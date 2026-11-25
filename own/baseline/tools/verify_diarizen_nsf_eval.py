"""Compare every scored NOTSOFAR turn against the challenge's native evaluation annotation converter."""
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess
import sys

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
source = root/'src/chime-utils'
sys.path.insert(0,str(source))
from chime_utils.dgen.notsofar1 import normalize_notsofar1_annotation
from chime_utils.dgen.utils import get_mappings
from chime_utils.text_norm import get_txt_norm


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


release = json.loads((base/'evidence/inputs/nsf-microsoft-origin.json').read_text())
files = {item['path']:item['sha256'] for item in release['files']}
reference = json.loads((base/'evidence/inputs/diarizen-nsf-reference.json').read_text())
code = 'chime_utils/dgen/notsofar1.py'
commit = subprocess.check_output(['git','-C',source,'rev-parse','HEAD'],text=True).strip()
assert commit==reference['source']
assert hashlib.sha256(subprocess.check_output(['git','-C',source,'show',f'{commit}:{code}'])).hexdigest()==sha(source/code)
maps = get_mappings('chime8')
sessions = maps['sessions_map']['notsofar1']
speakers = maps['spk_map']['notsofar1']
normalize = get_txt_norm('chime8')
truth = root/'data/diarizen-nsf-reference'
assert sha(truth/'rttm')==reference['test_rttm_sha256']
checked = []
for record in reference['test']:
    uid = record['uid']
    meeting, device = uid.split('_sc_')
    session = sessions[f'{meeting}_{device}_sc']
    folder = 'benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG/'+meeting
    raw = folder+'/gt_transcription.json'
    wave = folder+'/sc_'+device+'/ch0.wav'
    dataset = root/'data/nsf-audio'
    assert sha(dataset/raw)==files[raw] and sha(dataset/wave)==files[wave]
    original, normalized = normalize_notsofar1_annotation(json.loads((dataset/raw).read_text()),session,normalize,speakers)
    native = Counter((Decimal(turn['start_time']),Decimal(turn['end_time']),turn['speaker']) for turn in normalized)
    path = truth/(uid+'.rttm')
    assert sha(path)==record['sha256']
    scored = Counter()
    for line in path.read_text().splitlines():
        fields = line.split()
        assert fields[1]==uid
        start, duration = map(Decimal,fields[3:5])
        scored[start,start+duration,speakers[fields[7]]] += 1
    assert scored==native and len(normalized)==record['normalized'] and len(original)==record['original']
    checked.append(dict(uid=uid,challenge_id=session,source_json_sha256=files[raw],audio_sha256=files[wave],
                        scored_rttm_sha256=record['sha256'],raw_turns=len(original),evaluation_turns=len(normalized),
                        speakers=len({speaker for _,_,speaker in native})))
assert len(checked)==len({r['challenge_id'] for r in checked})==160
report = dict(challenge_commit=commit,converter_sha256=sha(source/code),mappings_sha256=sha(source/'chime_utils/dgen/c8map.json'),
              microsoft_repo=release['repo'],microsoft_revision=release['revision'],scored_rttm_sha256=sha(truth/'rttm'),
              meetings=len({r['uid'].split('_sc_')[0] for r in checked}),recordings=len(checked),
              evaluation_turns=sum(r['evaluation_turns'] for r in checked),all_mapped_turns_identical=True,rows=checked)
(base/'evidence/inputs/diarizen-nsf-challenge-eval.json').write_text(json.dumps(report,indent=2)+'\n')
print(report['meetings'],report['recordings'],report['evaluation_turns'])
