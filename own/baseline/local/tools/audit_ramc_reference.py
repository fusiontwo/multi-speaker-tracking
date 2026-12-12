"""Check the dataset publisher's RTTM against the two speakers specified by DiariZen Table I."""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
corpus = root/'data/diarization-benchmarks/ramc'
diagnostic = root/'data/ramc-speaker-reference'
parser = argparse.ArgumentParser()
parser.add_argument('--score',type=Path,help='Completed raw-audio run to evaluate under both label conventions.')
parser.add_argument('--pilot',action='store_true',help='Compare the first recording only.')
args = parser.parse_args()
manifest = json.loads((corpus/'manifest.json').read_text())
rows = {r['uid']:r for r in manifest}
assert len(rows) == 43
if not args.score:
    diagnostic.mkdir(exist_ok=True)
    summary = {}
    labels = Counter()
    total_duration = Decimal(0)
    with tarfile.open(root/'data/ramc/test.tar.gz','r|gz') as archive:
        for member in archive:
            file = Path(member.name)
            if not member.isfile() or file.suffix != '.txt' or file.stem not in rows:
                continue
            uid = file.stem
            transcript = archive.extractfile(member).read()
            row = rows[uid]
            assert hashlib.sha256(transcript).hexdigest() == row['original_txt_sha256']
            original = Path(row['ref']).read_bytes()
            assert hashlib.sha256(original).hexdigest() == row['reference_sha256']
            segments = original.splitlines(keepends=True)
            turns = transcript.decode().splitlines()
            assert len(segments) == len(turns)
            participants = set()
            unknown = Counter()
            duration = Decimal(0)
            selected = []
            for segment,line in zip(segments,turns):
                source = line.split('\t',4)
                start,end = source[0][1:-1].split(',')
                fields = segment.decode().split()
                assert fields[1]==uid and fields[7]==source[1] and fields[3]==start
                assert fields[4]==str(round(float(end)-float(start),2))
                if fields[7]=='G00000000':
                    label = source[3].strip()
                    unknown[label if re.fullmatch(r'\[[^\]]+\]',label) else 'OTHER'] += 1
                    duration += Decimal(fields[4])
                else:
                    participants.add(fields[7])
                    selected.append(segment)
            assert len(participants)==2 and unknown
            out = b''.join(selected)
            (diagnostic/(uid+'.rttm')).write_bytes(out)
            labels.update(unknown)
            total_duration += duration
            summary[uid] = dict(participants=sorted(participants), original_text_sha256=row['original_txt_sha256'],
                                publisher_rttm_sha256=row['reference_sha256'],participant_rttm_sha256=hashlib.sha256(out).hexdigest(),
                                placeholder_labels=unknown, placeholder_summed_duration_s=float(duration))
    assert set(summary) == set(rows)
    combined = b''.join((diagnostic/(uid+'.rttm')).read_bytes() for uid in sorted(rows))
    (diagnostic/'rttm').write_bytes(combined)
    report = dict(placeholder='G00000000', recordings=len(rows), total_placeholder_segments=sum(labels.values()),
                  summed_duration_s=float(total_duration), placeholder_labels=labels,
                  publisher_rttm_sha256=hashlib.sha256((corpus/'rttm').read_bytes()).hexdigest(),
                  participant_rttm_sha256=hashlib.sha256(combined).hexdigest(), rows=summary)
    (base/'evidence/inputs/ramc-placeholder.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k!='rows'})
else:
    run = args.score.resolve()
    records = {v['uri']:v for v in json.loads((run/'recordings.json').read_text())}
    if args.pilot:
        uids = [sorted(rows)[0]]
    else:
        assert set(records)==set(rows)
        uids = sorted(rows)
    hypotheses = [run/(uid+'.rttm') for uid in uids]
    for uid,path in zip(uids,hypotheses):
        assert records[uid]['input_sha256']==rows[uid]['sha256'] and hashlib.sha256(path.read_bytes()).hexdigest()==records[uid]['output_sha256']
    scores = {}
    tag = 'first' if args.pilot else 'full'
    sys.path.insert(0,str(root/'src/diarizen/dscore'))
    from scorelib.rttm import load_rttm
    from scorelib.uem import gen_uem, write_uem
    original_turns = [turn for uid in uids for turn in load_rttm(corpus/(uid+'.rttm'))[0]]
    predicted_turns = [turn for path in hypotheses for turn in load_rttm(path)[0]]
    original_uem = gen_uem(original_turns,predicted_turns)
    participant_uem = gen_uem([t for t in original_turns if t.speaker_id!='G00000000'],predicted_turns)
    changed = [uid for uid in uids if original_uem[uid]!=participant_uem[uid]]
    uem_path = run/f'ramc-{tag}-common.uem'
    write_uem(uem_path,original_uem,n_digits=15)
    for name,folder in [('publisher',corpus),('participants',diagnostic)]:
        reference = folder/(uids[0]+'.rttm' if args.pilot else 'rttm')
        command = [sys.executable,str(root/'src/diarizen/dscore/score.py'),'-r',str(reference),'-s',*map(str,hypotheses),'-u,--uem',str(uem_path),'--collar','0','--n_digits','15']
        text = subprocess.check_output(command,text=True)
        (run/f'ramc-{tag}-{name}.txt').write_text(text)
        der = float(re.search(r'^\*+ OVERALL \*+\s+([\d.]+)',text,re.M)[1])
        scores[name] = dict(DER_percent=der,reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),score_sha256=hashlib.sha256(text.encode()).hexdigest())
    detail = dict(run=run.name,pilot=args.pilot,recordings=len(uids),shared_uem_sha256=hashlib.sha256(uem_path.read_bytes()).hexdigest(),
                  files_whose_automatic_uem_would_change=changed,scores=scores)
    (base/'evidence/inputs'/f'{run.name}-label-control-{tag}.json').write_text(json.dumps(detail,indent=2)+'\n')
    print(detail)
