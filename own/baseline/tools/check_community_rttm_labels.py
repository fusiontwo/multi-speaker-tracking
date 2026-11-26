"""Export distinct benchmark speakers to RTTM and isolate label loss from time rounding."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import zlib

from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base/'recipes'))
from community_native_trace import distinct_rttm_labels

root = (base/'.artifacts').resolve()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--corpus',choices=('msdwild','alimeeting'),default='msdwild')
parser.add_argument('--recording', help='Validate one recording before the full split.')
args = parser.parse_args()
folder = root/'outputs'/('community-benchmark-'+args.corpus)
name = 'community-alimeeting-full-native' if args.corpus=='alimeeting' else 'community-msdwild-native-trace'
trace = json.loads((base/'evidence/inputs'/(name+'.json')).read_bytes())
data = {r['uri']: r for r in trace['rows']}
records = json.loads((folder/'recordings.json').read_bytes())
if args.corpus=='msdwild':
    official = json.loads((base/'locks/msdwild-official.json').read_bytes())['files']
    references = {r['uid']:r['sha256'] for r in json.loads((base/'evidence/inputs/msdwild-reference-releases.json').read_bytes())['rows']}
    assert len(data)==490
else:
    source = json.loads((base/'evidence/inputs/alimeeting-microphone1.json').read_bytes())
    assert source['channel']==0
    official={Path(k).stem:v for k,v in source['files'].items()}
    author_rttm=root/'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AliMeeting/rttm'
    part=defaultdict(list)
    for line in author_rttm.read_bytes().splitlines(keepends=True):
        part[line.split()[1].decode()].append(line)
    references={k:hashlib.sha256(b''.join(v)).hexdigest() for k,v in part.items()}
    assert len(data)==20
assert len(records)==len(data) and set(data)==set(official)==set(references)
old = root/'outputs'/('community-'+args.corpus)
old_runs = {r['uri']: r for r in json.loads((old/'recordings.json').read_bytes())}
assert old_runs.keys() == data.keys()
regions = load_uem(folder/'protocol/test.uem')
destination = root/'outputs'/('community-'+args.corpus+'-speaker-export')
destination.mkdir(exist_ok=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def turns(path):
    labels = defaultdict(list)
    for line in path.read_text().splitlines():
        fields = line.split()
        labels[fields[7]].append((fields[3], fields[4]))
    return sorted(sorted(times) for times in labels.values())


with_types = DiarizationErrorRate()
after_string_conversion = DiarizationErrorRate()
original = DiarizationErrorRate()
released = DiarizationErrorRate()
rows = {}
for rec in records:
    uid = rec['uri']
    if args.recording and args.recording != uid:
        continue
    audio = Path(rec['source']).read_bytes()
    if args.corpus=='msdwild':
        assert len(audio)==official[uid]['bytes'] and f'{zlib.crc32(audio):08x}'==official[uid]['crc32']
    else:
        import soundfile as sf
        pcm,sr=sf.read(rec['source'],dtype='int16')
        assert sr==16000 and pcm.shape==(official[uid]['frames'],)
        assert hashlib.sha256(pcm.astype('<i2',copy=False).tobytes()).hexdigest()==official[uid]['selected_pcm_sha256']
    assert hashlib.sha256(audio).hexdigest() == rec['input_sha256'] == old_runs[uid]['input_sha256']
    ref = folder/'protocol/truth'/(uid+'.rttm')
    assert sha(ref)==rec['reference_sha256']==references[uid]
    truth = load_rttm(ref)[uid]
    detail = folder/'native-details'/(uid+'.json')
    assert sha(detail) == data[uid]['trace_sha256']
    stored = json.loads(detail.read_bytes())
    exact = Annotation(uri=uid)
    for start, end, track, label in stored['segments']:
        exact[Segment(start, end), track] = label
    native = original(truth, exact, uem=regions[uid], detailed=True)
    assert native == data[uid]['native_components']
    labels = exact.labels()
    collision = len(labels) != len(set(map(str, labels)))
    rttm = folder/rec['observation_file']
    assert rttm.read_text() == exact.to_rttm()
    lost = exact.rename_labels(mapping={label: str(label) for label in labels})
    collapsed = after_string_conversion(truth, lost, uem=regions[uid], detailed=True)
    fixed = destination/(uid+'.rttm')
    # RTTM represents every label as text. Assign a distinct text ID to every label when needed.
    output = distinct_rttm_labels(exact)
    fixed.write_text(output.to_rttm())
    reread = load_rttm(fixed)[uid] if fixed.stat().st_size else Annotation(uri=uid)
    assert len(reread.labels()) == len(labels)
    fixed_score = with_types(truth, reread, uem=regions[uid], detailed=True)
    prior = old/(uid+'.rttm')
    serialized = load_rttm(rttm)[uid] if rttm.stat().st_size else Annotation(uri=uid)
    raw_score = released(truth, serialized, uem=regions[uid], detailed=True)
    assert raw_score == data[uid]['rttm_components']
    assert sha(prior) == old_runs[uid]['output_sha256']
    rows[uid] = dict(typed_labels=labels, label_collision=collision, input_sha256=rec['input_sha256'],
                     native_rttm_sha256=sha(rttm),
                     exported_rttm_sha256=sha(fixed), direct_rttm_sha256=sha(prior),
                     matches_direct_timelines=turns(prior)==turns(fixed),
                     native=native, collapsed_labels_full_precision=collapsed,
                     serialized=raw_score, distinct_labels_serialized=fixed_score)
    if args.corpus=='msdwild':
        rows[uid]['published_wav_crc32']=official[uid]['crc32']
    else:
        rows[uid]['published_wav_sha256']=official[uid]['original_wav_sha256']
assert len(rows) == (1 if args.recording else len(data))
values = dict(native=100*abs(original), collapsed_labels_full_precision=100*abs(after_string_conversion),
              serialized=100*abs(released), distinct_labels_serialized=100*abs(with_types))
if not args.recording:
    assert math.isclose(values['native'], trace['DER_percent'], abs_tol=1e-10, rel_tol=0)
    assert math.isclose(values['serialized'], trace['serialized_rttm_DER_percent'], abs_tol=1e-10, rel_tol=0)
report = dict(recordings=len(rows), collisions=sum(r['label_collision'] for r in rows.values()),
              matches_direct_timelines=sum(r['matches_direct_timelines'] for r in rows.values()),
              DER_percent=values, rows=rows)
name = 'community-'+args.corpus+'-rttm-labels' + ('-'+args.recording if args.recording else '') + '.json'
(base/'evidence/inputs'/name).write_text(json.dumps(report, indent=2)+'\n')
print({k:v for k,v in report.items() if k!='rows'}, flush=True)
