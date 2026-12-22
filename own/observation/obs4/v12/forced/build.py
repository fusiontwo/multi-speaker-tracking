"""Use local FastMSS labels only where the official digital meeting/device and participant IDs match."""
from pathlib import Path
import hashlib,tarfile,json,wave
from collections import Counter
root=Path('v12/forced')
base=Path('../../baseline/.artifacts').absolute()
mapping=base/'src/chime-utils/chime_utils/dgen/c8map.json'
archive=base/'docs/nsf-forced.tar.gz'
archivelock=base.parent/'locks/nsf-forced.json'
metadata=Path('../../proposal/experiments/E01_dataset_audit/results/20261203T233924KST/source_metadata_cache')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lock(p,t):
    if p.exists():assert t==p.read_text(),p
    else:p.write_text(t)
def load(p):return json.loads(p.read_text())
files={'train':Path('v9/configs/train.json'),'dev':Path('v9/configs/dev.json'),'holdout':Path('v12/holdout/holdout.json')}
def build():
    refs=load(mapping)
    assert refs==load(base/'docs/chime8-map.json')
    assert sha(archive)==load(archivelock)['sha256']
    sessions=refs['sessions_map']['notsofar1']
    people=refs['spk_map']['notsofar1']
    with tarfile.open(archive) as stream:
        official={m.name:hashlib.sha256(stream.extractfile(m).read()).hexdigest() for m in stream if m.name.endswith('.rttm')}
    assert len(official)==1222
    report=[]; manifests={};inputs=[mapping,archive,archivelock,*files.values(),Path('v12/forced/build.py')]
    for name,path in files.items():
        records=load(path)
        final=[]
        sub='train_mc' if name=='holdout' else 'eval_mc'
        for r in records:
            meeting=r['id']; ref=Path(r['annot'])
            assert sha(ref)==r['refsha']
            d=ref.parent
            if not (d/'devices.json').is_file(): d=metadata.joinpath(*d.parts[-4:])
            devfile=d/'devices.json'
            inputs.append(devfile)
            plaza,=[v for v in load(devfile) if v['is_mc'] and v['device_name']=='plaza_0']
            assert plaza['channels_num']==7
            assert [str(Path(*Path(p).parts[-2:])) for p in r['paths']]==plaza['wav_file_names'].split(',')
            frames=set()
            for p in r['paths']:
                with wave.open(p,'rb') as w:
                    assert w.getframerate()==16000 and w.getnchannels()==1
                    frames.add(w.getnframes())
            assert len(frames)==1
            n=frames.pop()
            session='S'+meeting.split('_')[-1]+'107'
            mapped=sessions.get(meeting+'_plaza_0_mc')
            label=base/'data/nsf-forced'/sub/(session+'.rttm')
            record=dict(split=name,id=meeting,frames=n,expected=session,session_map=mapped)
            if not label.exists():
                assert sub+'/'+label.name not in official
                assert not list(label.parent.glob(session[:-3]+'*.rttm'))
                record.update(source='segment_fallback',reason='no MC RTTM for meeting in FastMSS archive')
                final.append(r)
            else:
                assert mapped==session
                assert sha(label)==official[sub+'/'+label.name]
                body=[l.split() for l in label.read_text().splitlines()]
                assert all(t[1]==session and t[0]=='SPEAKER' and float(t[3])>=0 and float(t[4])>0 for t in body)
                ids=sorted({t[7] for t in body})
                assert ids==sorted('notsofar1_'+people[a] for a in r['spk'])
                alternatives=sorted(label.parent.glob(session[:-3]+'*.rttm'))
                equal=all([l.split()[2:] for l in q.read_text().splitlines()]==[t[2:] for t in body] for q in alternatives)
                late=sum(float(t[3])+float(t[4])>n/16000+1e-8 for t in body)
                record.update(source='FastMSS_MC',identical_mc_intervals=equal,mc_sessions=len(alternatives),out_of_bounds=late)
                final.append(dict(r,annot=str(label),refsha=sha(label),spk=ids))
            report.append(record)
        assert [r['id'] for r in final]==[r['id'] for r in records]
        manifests[name]=final
        print(name,Counter(r['source'] for r in report if r['split']==name))
    print('out of bounds',[(r['id'],r['out_of_bounds']) for r in report if r.get('out_of_bounds')])
    for name,rows in manifests.items():lock(root/(name+'.json'),json.dumps(rows,indent=2)+'\n')
    lock(root/'coverage.json',json.dumps(report,indent=2)+'\n')
    lock(root/'manifest.sha256',''.join(f'{sha(p)}  {p}\n' for p in [root/(name+'.json') for name in [*files,'coverage']]))
    lock(root/'inputs.sha256',''.join(f'{sha(p)}  {p}\n' for p in inputs))
if __name__=='__main__':build()
