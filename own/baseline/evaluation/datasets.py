"""Read-only adapters for the actual local releases; no legacy chunk manifest reuse."""
from pathlib import Path
import argparse, csv, json, re
from collections import Counter,defaultdict
import soundfile as sf
from .io import write_jsonl,digest
ROOTS={
 'libricss':'/home/yereum/proj/multi-speaker/own/data/libricss',
 'mcorec':'/home/yereum/proj/multi-speaker/own/data/mcorec',
 'notsofar':'/home/yereum/proj/multi-speaker/own/data/notsofar',
 'wolf':'/home/yereum/proj/multi-speaker/wolf-dataset'}

def recording(paths, rid, evidence=None):
    infos=[sf.info(p) for p in paths]
    if len({(i.frames,i.samplerate) for i in infos})!=1:raise ValueError('mismatched channels')
    return dict(recording=rid,audio_paths=[str(p) for p in paths],sample_rate=infos[0].samplerate,
        channels=sum(i.channels for i in infos),frames=infos[0].frames,duration=infos[0].duration,
        channel_order=[f'{Path(p).name}:{c}' for p,i in zip(paths,infos) for c in range(i.channels)],
        synchronization_evidence=evidence or 'interleaved PCM in one audio file',
        microphone_positions_m=None,source_positions=None,doa_deg=None,snr_db=None,rt60_s=None)

def utterance(spk,start,end,text,source,uid,**kw):
    start,end=float(start),float(end)
    if not 0<=start<end:raise ValueError(f'Invalid interval in {source}: {start}, {end}')
    return dict(utterance_id=uid,speaker=str(spk),start=start,end=end,duration=end-start,
        text=text,annotation_source=str(source),**kw)

def libricss(root,issues):
    for p in sorted((root/'raw/for_release').glob('*/*/transcription/meeting_info.txt')):
        folder=p.parent.parent; sid=folder.name; group=re.search(r'session(\d+)',sid).group(1)
        uts=[]
        for idx,row in enumerate(csv.DictReader(p.open(),delimiter='\t')):
            uts.append(utterance(row['speaker'],row['start_time'],row['end_time'],row['transcription'],p,f'{sid}:{idx}',source_utterance_id=row['utterance_id']))
        rec=recording([folder/'record/raw_recording.wav'],'array')
        clean=folder/'clean/each_spk.wav'
        yield dict(dataset='libricss',session=sid,split='dev' if group=='0' else 'test',
            split_authority='release session 0 development convention; no training partition',leakage_group=f'libricss:session{group}',
            recordings=[rec],utterances=uts,uem=[[0,rec['duration']]],
            references={'clean_path':str(clean),'channel_speaker_map':None,'alignment_verified':False,
                        'note':'8 source channels are NOT microphone channels; clean-to-recorded delay and speaker mapping must be established before SI-SDR'},
            annotation_sha256=digest(p))

def timestamp(s):
    h,m,sec=s.strip().split(':');return 3600*int(h)+60*int(m)+float(sec)

def parse_vtt(p):
    out=[]
    for idx,block in enumerate(re.split(r'\n\s*\n',p.read_text())):
        lines=block.strip().splitlines()
        for i,line in enumerate(lines):
            if '-->' in line:
                a,b=line.split('-->');out.append(utterance(p.stem,timestamp(a),timestamp(b.strip().split()[0]),' '.join(lines[i+1:]),p,f'{p.stem}:{idx}'));break
    return out

def mcorec(root,issues):
    for p in sorted((root/'raw').glob('*/*/central_audio.wav')):
        folder=p.parent;origin=folder.parent.name;split={'train':'train','dev':'dev','eval':'test'}.get(origin)
        if split is None:raise ValueError(origin)
        uts=[u for f in sorted((folder/'labels').glob('*.vtt')) for u in parse_vtt(f)]
        meta=json.loads((folder/'metadata.json').read_text()); intervals={tuple(x['central']['uem'][k] for k in ['start','end']) for x in meta.values()}
        if len(intervals)!=1:
            issues.append(dict(dataset='mcorec',session=folder.name,reason='nonidentical per-speaker UEM',details=sorted(intervals)));uem=None
        else:uem=[list(next(iter(intervals)))]
        rec=recording([p],'central')
        if not uts:issues.append(dict(dataset='mcorec',session=folder.name,reason='No local VTT labels; evaluation unavailable'))
        yield dict(dataset='mcorec',session=folder.name,split=split,split_authority=f'raw/{origin}',leakage_group='mcorec:'+folder.name,
            recordings=[rec],utterances=uts,uem=uem,references=None,
            annotation_sha256={f.name:digest(f) for f in sorted((folder/'labels').glob('*.vtt'))})

def notsofar(root,issues):
    for p in sorted((root/'raw/benchmark-datasets').glob('*/*/MTG/*/devices.json')):
        folder=p.parent;parts=p.parts;split=next((v for k,v in [('train_set','train'),('dev_set','dev'),('eval_set','test')] if k in parts),None)
        if split is None:raise ValueError(str(p))
        recs=[]
        for device in json.loads(p.read_text()):
            if device['is_close_talk']:continue
            paths=[folder/x for x in device['wav_file_names'].split(',')]
            rid=('mc_' if device['is_mc'] else 'sc_')+device['device_name']
            if not all(x.is_file() for x in paths):
                issues.append(dict(dataset='notsofar',session=folder.name,recording=rid,reason='missing channel file',missing=[str(x) for x in paths if not x.is_file()]));continue
            try:r=recording(paths,rid,'devices.json ordered channels of one released device; identical rate and sample count')
            except (ValueError,RuntimeError) as e:
                issues.append(dict(dataset='notsofar',session=folder.name,recording=rid,reason=str(e)));continue
            if r['channels']!=device['channels_num']:raise ValueError('declared channel count differs')
            recs.append(r)
        ann=folder/'gt_transcription.json';uts=[]
        if ann.exists():
            for idx,x in enumerate(json.loads(ann.read_text())):
                # Preserve even nonlexical annotations; scoring eligibility is explicit.
                uts.append(utterance(x['speaker_id'],x['start_time'],x['end_time'],x['text'],ann,f'{folder.name}:{idx}',
                    word_timing=x.get('word_timing'),close_talk_path=str(folder/x['ct_wav_file_name']),
                    annotation_kind='nonlexical' if not re.sub(r'<[^>]*>','',x['text']).strip() else 'lexical'))
        if not recs:issues.append(dict(dataset='notsofar',session=folder.name,reason='No complete distant device'))
        meta=json.loads((folder/'gt_meeting_metadata.json').read_text())
        yield dict(dataset='notsofar',session=folder.name,split=split,split_authority=str(p.relative_to(root).parents[2]),
            leakage_group='notsofar:'+folder.name,recordings=recs,utterances=uts,
            uem=[[0,min(r['duration'] for r in recs)]] if recs else None,
            references={'type':'close-talk, NOT anechoic source','clean_alignment_verified':False},
            metadata=meta,annotation_sha256=digest(ann) if ann.exists() else None)

def wolf(root,issues):
    for folder in sorted(root.glob('wolf_*')):
        if not folder.is_dir():continue
        recs=[recording([p],p.stem) for p in sorted((folder/'audio').glob('*.wav'))]
        filenames=[folder/'audio'/f'{folder.name}_array{i}.wav' for i in range(1,9)]
        if all(p.is_file() for p in filenames):
            headers=[sf.info(p) for p in filenames]
            if len({(h.frames,h.samplerate,h.channels,h.subtype) for h in headers})==1 and headers[0].channels==1 and headers[0].samplerate==48000:
                array=recording(filenames,'central_array_1_to_8','Hung & Chittaranjan ACM MM 2010, synchronized eight-microphone array; https://publications.idiap.ch/publications/show/1914')
                array['derived_view_of']=[p.stem for p in filenames]
                recs.append(array)
            else:
                issues.append(dict(dataset='wolf',session=folder.name,reason='Published array synchronization but mismatched local headers; array view unavailable.'))
        else:
            issues.append(dict(dataset='wolf',session=folder.name,reason='Incomplete eight-microphone array files.'))
        issues.append(dict(dataset='wolf',session=folder.name,reason='No verified local speaker/timing transcript, metric microphone coordinates or official split.'))
        yield dict(dataset='wolf',session=folder.name,split='unassigned',split_authority=None,leakage_group='wolf:'+folder.name,
            recordings=recs,utterances=[],uem=None,references=None)

def build(output='results/manifests'):
    issues=[];sessions=[]
    for key,adapter in [('libricss',libricss),('mcorec',mcorec),('notsofar',notsofar),('wolf',wolf)]:
        sessions.extend(adapter(Path(ROOTS[key]),issues))
    seen={}; ids=set()
    for s in sessions:
        key=s['leakage_group'];split=s['split'];sid=(s['dataset'],s['session'])
        if sid in ids:raise ValueError(f'duplicate session {sid}')
        ids.add(sid)
        if key in seen and seen[key]!=split:raise ValueError(f'Leakage: {key}')
        seen[key]=split
        for r in s['recordings']:
            for p in r['audio_paths']:
                k=str(Path(p).resolve())
                if k in seen and seen[k]!=split:raise ValueError(f'Audio leakage: {k}')
                seen[k]=split
        if s['uem']:
            bound=s['uem'][-1][1]
            outside=sum(u['end']>bound+.05 for u in s['utterances'])
            if outside:issues.append(dict(dataset=s['dataset'],session=s['session'],reason='annotation extends beyond UEM; scoring must clip',count=outside))
    write_jsonl(Path(output)/'sessions.jsonl',sessions);write_jsonl(Path(output)/'issues.jsonl',issues)
    summary=[]
    for ds in ROOTS:
        for split in ['train','dev','test','unassigned']:
            ss=[s for s in sessions if s['dataset']==ds and s['split']==split]
            if not ss:continue
            rr=[r for s in ss for r in s['recordings']]
            summary.append(dict(dataset=ds,split=split,sessions=len(ss),annotated_sessions=sum(bool(s['utterances']) for s in ss),
                recordings=len(rr),channels=dict(Counter(r['channels'] for r in rr)),sample_rates=dict(Counter(r['sample_rate'] for r in rr)),
                utterances=sum(len(s['utterances']) for s in ss),unique_session_audio_hours=sum(max((r['duration'] for r in s['recordings']),default=0) for s in ss)/3600,
                speaker_count_distribution=dict(Counter(len({u['speaker'] for u in s['utterances']}) for s in ss if s['utterances']))))
    Path(output,'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print('issues',len(issues))
    return sessions
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output',default='results/manifests');build(a.parse_args().output)
