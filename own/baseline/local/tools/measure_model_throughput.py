"""Collect measured throughput and its timing boundaries on the reproduction machine."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
out=root/'outputs'
logs=root/'logs'
evidence=base/'evidence'
inputs=evidence/'inputs'


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def duration(clock):
    seconds=0
    for unit in clock.split(':'):seconds=60*seconds+int(unit)
    return seconds


def write_table():
    table=[]
    def add(model,corpus,device,count,unit,seconds,scope,source):
        assert count>0 and seconds>0
        table.append(dict(model=model,condition=corpus,device=device,completed_timed_items=count,unit=unit,
                          observed_seconds=round(seconds,6),items_per_hour=round(3600*count/seconds,4),
                          timing_scope=scope,source=str(Path('.artifacts')/source.relative_to(root) if source.is_relative_to(root) else source.relative_to(base)),
                          source_sha256=sha(source)))
    yml,=(out/'community-benchmark-ihm').glob('*.yml')
    wall=float(re.search(r'^total_processing_time: (\S+)$',yml.read_text(),re.M)[1])
    assert 'NVIDIA GeForce RTX 5080' in yml.read_text() and len(read(yml.parent/'recordings.json'))==16
    add('community','AMI IHM full test','RTX 5080',16,'recording',wall,'Official benchmark total processing time',yml)
    src=out/'diarizen-nsf/recordings.json'
    records=read(src)
    assert len(records)==160 and len({r['uri'] for r in records})==160
    add('diarizen','NOTSOFAR-1 SC, two-overlap release','RTX 5080',len(records),'recording',sum(r['seconds'] for r in records),
        'Sum of per-recording inference timers',src)
    src=inputs/'dicow-mixture-runtime-estimate.json'
    records=read(src)
    groups=records['groups']
    for label,g in [('earlier', [r for r in groups if r['start']<records['shared_from']]),
                    ('shared GPU',[r for r in groups if r['start']>=records['shared_from']])]:
        add('dicow','LibriSpeechMix 1 speaker, '+label,'RTX 5080',32*len(g),'speaker request',
            sum(r['seconds'] for r in g),'Timed completed 32-request native groups',src)
    src=logs/'nemo-nsf-sc-0.32.log'
    match,=re.findall(r'Inference profile: audio=([\d.]+)s, model_forward=([\d.]+)s',src.read_text())
    assert len((out/'nemo-nsf-sc-0.32/audio.jsonl').read_text().splitlines())==160
    add('nemotron','NOTSOFAR-1 SC, 0.32 s','RTX 5080',160,'recording',float(match[1]),
        'Official model-forward profiler, %.2f s of original audio, excludes external scoring'%float(match[0]),src)
    src=logs/'lseend-native-test.log'
    clocks=re.findall(r'Testing DataLoader 0: *100%[^\r\n]*?16/16 \[([\d:]+)<',src.read_text())
    assert clocks and len(set(clocks))==1
    add('lseend','AMI test, Lightning','CPU',16,'recording',duration(clocks[0]),'Official Lightning test progress timer',src)
    # Use original completion timestamps only for runs without an elapsed-time counter.
    # Preserve the first observation so restoring result files later cannot change the measured interval.
    boundary_file=inputs/'raw-output-completion-clocks.json'
    saved=read(boundary_file) if boundary_file.is_file() else {}
    def between(model,corpus,device,folder,names,manifest):
        if model not in saved:
            stamp=[(folder/name).stat().st_mtime_ns for name in names]
            assert all(y>x for x,y in zip(stamp,stamp[1:]))
            saved[model]=dict(first=names[0],last=names[-1],first_mtime_ns=stamp[0],last_mtime_ns=stamp[-1],
                              manifest_sha256=sha(manifest),first_sha256=sha(folder/names[0]),last_sha256=sha(folder/names[-1]),
                              files=len(names),ordered_timestamp_sha256=hashlib.sha256(json.dumps(list(zip(names,stamp))).encode()).hexdigest())
        r=saved[model]
        assert (r['first'],r['last'],r['files'])==(names[0],names[-1],len(names)) and sha(manifest)==r['manifest_sha256']
        assert sha(folder/names[0])==r['first_sha256'] and sha(folder/names[-1])==r['last_sha256']
        add(model,corpus,device,len(names)-1,'recording',(r['last_mtime_ns']-r['first_mtime_ns'])/1e9,
            'Wall time between first and last saved outputs in this ordered interval, includes concurrent work and I/O',manifest)
    folder=out/'moss-movies-paper'
    between('moss','Movies, validation files 000002 through 000799','RTX 5080',folder,
            [f'val_{i:06}.json' for i in range(2,800)],folder/'score.json')
    folder=out/'phase-rsl-fractional-independent'
    between('phasecoder','RSL2019 test, independent raw run','CPU',folder,[r['output'] for r in read(folder/'recordings.json')],folder/'recordings.json')
    if not boundary_file.exists():boundary_file.write_text(json.dumps(saved,indent=2)+'\n')
    src=logs/'spatex-figure2-cuda-+0.log'
    clocks=re.findall(r'offset=\+0: *100%[^\r\n]*?500/500 \[([\d:]+)<',src.read_text())
    assert clocks and len(set(clocks))==1
    add('spatex','Figure 2, zero offset, regenerated fixed scenes','RTX 5080',500,'scene',duration(clocks[0]),
        'Saved-waveform evaluation progress timer on regenerated scenes',src)
    src=logs/'spatex-recovered-3_var_match-table-cuda-full.log'
    receipt=out/'spatex-recovered-seed/table-cuda/3_var_match/500/completed.json'
    if receipt.exists():
        run=read(receipt)
        assert len(run['waveforms'])==500 and sha(receipt.parent/run['csv'])==run['csv_sha256']
        clocks=re.findall(r'250/250 \[([\d:]+)<',src.read_text())
        assert clocks and len(set(clocks))==1
        add('spatex','Matched 2–8 microphones, recovered seed, native table','RTX 5080',500,'scene',duration(clocks[0]),
            '250 native two-scene forward and scoring batches, excludes initialization and queue time',src)
    src=inputs/'dixtral-native-qa-paired-132.json'
    pairs=read(src)
    assert pairs['questions']==132 and pairs['differing_questions']==0
    for role,mode in [('primary','staged'),('independent','native')]:
        g=[r[role] for r in pairs['groups'] if len(r[role]['batch_starts'])==16]
        assert len(g)==2
        add('dixtral','NSF-QA, four-question batches, '+mode,'RTX 5080',128,'question',sum(r['seconds'] for r in g),
            'Two 64-question generation groups, excludes model loading and queue time',src)
    src=inputs/'arraydps-measured-time-20261127.json'
    for group in read(src)['tables']:
        trials=group['completed_receipts']
        add('arraydps',f"Spatialized WSJ0, Table {group['table']}",'RTX 5080',len(trials),'diffusion trial',
            sum(r['seconds'] for r in trials),'Completed 400-step primary trials, excludes queue and scoring',src)
    assert len({r['model'] for r in table})==10
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=table[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(table)
    dest=evidence/'model-throughput.csv'
    dest.write_text(buf.getvalue())
    print(dest,len(table))


if __name__=='__main__':
    write_table()
