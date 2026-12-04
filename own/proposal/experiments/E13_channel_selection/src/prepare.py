from study import *
import ast,subprocess
rig=ROOT.parents[1]/'uma16-data-gen';night=rig/'data/N01_2026-11-25';prog=json.loads((rig/'data/programs/Bmr031/program.json').read_text())
probe=json.loads((night/'probe-1/probe.json').read_text())
# Parse the independently archived calibration code; do not import hardware-control modules.
tree=ast.parse((rig/'recover16/qc.py').read_text())
pos=next(ast.literal_eval(n.value.args[0]) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(k,ast.Name) and k.id=='POS' for k in n.targets))
events=[(a,b,person['id'],lex) for person in prog['participants'] for a,b,lex in person['segments_s'] if b>a]
times=sorted({v for a,b,s,l in events for v in [a,b]});windows=[]
for a,b in zip(times,times[1:]):
    active={s for x,y,s,l in events if x<b and y>a}; lex={s for x,y,s,l in events if x<b and y>a and l}
    if len(active)==1 and active==lex:
        who=next(iter(active))
        if windows and windows[-1][2]==who and windows[-1][1]==a:windows[-1][1]=b
        else:windows.append([a,b,who])
windows=[dict(id=f'w{i:04}',start=a+.12,end=b-.12,speaker=s) for i,(a,b,s) in enumerate(windows) if b-a>=.6]
people=sorted({r['speaker'] for r in windows})
refs={r['id'] for s in people for r in [w for w in windows if w['speaker']==s][:3]}
for w in windows:
    w['phase']='calibration' if w['id'] in refs else ('development' if int(keyhash(w['id'])[:8],16)%4==0 else 'test')
    # Bound duration/compute; protect full source window separation across partitions.
    center=(w['start']+w['end'])/2;length=min(2,w['end']-w['start']);w['start']=center-length/2;w['end']=center+length/2
csv(pd.DataFrame(windows),out(13)/'private_source_windows.csv')
table=pd.DataFrame(windows)
csv(table[table.phase=='calibration'][['id','start','end','speaker']],out(13)/'uma_enrollment.csv')
csv(table[table.phase!='calibration'][['id','start','end']],out(13)/'uma_evaluation_audio.csv')
episodes={}; idmap={}
for ep in sorted((night/'episodes').iterdir()):
    meta=json.loads((ep/'episode.json').read_text());qc=json.loads((ep/'qc.json').read_text())
    if qc['verdict']!='pass' or meta['gains']:continue
    capture=[]
    for f in sorted(ep.glob('uma16-*.wv')):
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','a:0','-show_entries','stream=sample_rate,channels,duration_ts,time_base','-of','json',str(f)]))['streams'][0]
        assert (info['channels'],info['sample_rate'],info['time_base'])==(16,'16000','1/16000')
        capture.append((str(f),info['duration_ts']))
    assert sum(n for _,n in capture)==qc['capture_frames']
    mapping={s:p for s,p,_ in meta['ring']}
    sync={}
    for q in qc['slots']:
        participant=q['participant'];marks=next(r['markers_s'] for r in prog['participants'] if r['id']==participant)
        scale=(q['end']['frame']-q['start']['frame'])/(marks[1]-marks[0]); zero=q['start']['frame']-scale*marks[0]
        sync[participant]=[zero+scale*prog['content_start_s'],scale]
    # Use one common recording clock (no speaker label needed for extracting a test window).
    base,rate=np.median(list(sync.values()),axis=0)
    max_ms=max(max(abs(z-base),abs(z+prog['content_len_s']*k-base-prog['content_len_s']*rate))/16 for z,k in sync.values())
    episodes[ep.name]=dict(chunks=capture,start_frame=base,rate=rate,max_clock_deviation_ms=max_ms,slot_map=mapping,program_sha256=meta['program_sha256'])
    idmap=mapping
assert len(set(v['program_sha256'] for v in episodes.values()))==1
assert all(ep['slot_map']==idmap for ep in episodes.values())
angles={idmap[s]:probe['slot_az'][s] for s in idmap}
dump(dict(dataset='UMA-16 physical replay of ICSI Bmr031, one source meeting',coordinates_m=pos,channel_order='one-based 1–16 in ALSA interleaved stream, supplied probe geometry',azimuths=angles,source='recover16/qc.py POS; probe-1/probe.json, episode start/end sweeps',episodes=episodes,calibration_episode='A1',known_seat_mapping=True,sample_rate=16000,guard_s=.12),out(13)/'capture_config.json')
dump(dict(status='PARTIAL',expected_samples=len(windows),processed_samples=len(windows),failed_samples=0,verification_status='16 channels and exact frames checked for each archived capture, 8 QC passes, separate source-window partitions',blocker='',next_action='Benchmark channel masks and calibrated near-field SRP on the physical recordings'),out(13)/'prepare_status.json')
