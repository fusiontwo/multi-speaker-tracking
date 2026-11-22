"""Test whether common gain restores the native three-microphone direction decisions."""
import argparse
from pathlib import Path
import sys

import numpy as np

from evaluation.io import digest
from experiments.rsl_channel_subsets import GEOM, HEADS, OUT, ROOT, inventory, predict, read, samples
from scripts.serial_experiments import save

DEST=OUT/'gain_interaction'
TRIPLETS=('123','124','134','234','1234')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--score',action='store_true')
    if parser.parse_args().score:
        summarize()
        return
    sys.path.insert(0,str(Path('vendor/phasecoder').resolve()))
    from baselines.phasecoder.checkpoint_compat import load_published_ocdbt
    from phasecoder_jax import phasecoder_model
    raw=OUT/'scores/summary.json';study=read(raw)
    layout=np.asarray(read(GEOM/'protocol.json')['physical_xyz_m'],dtype=np.float32)
    coords={key:phasecoder_model.arbitrary_mic_geometry_embeddings(layout[[int(i)-1 for i in key]]) for key in TRIPLETS}
    model,leaves=load_published_ocdbt('vendor/phasecoder/checkpoints/v1')
    if leaves!=95:raise ValueError('Missing native weights')
    DEST.mkdir(exist_ok=True)
    reg=DEST/'protocol.json'
    protocol=dict(raw_study_sha256=digest(raw),gain_control_sha256=digest(ROOT/'whole_test_directory.json'),code_sha256=digest(__file__),
        subsets=list(TRIPLETS),scope='Follow-up designed after observing raw-gain channel ablation. Apply the identical saved full-array gain to every subset. '
        'Evaluate every physical three-microphone subset and the four-microphone control, all 80 recordings, same original active frames and signed-angle rule.')
    if reg.exists() and read(reg)!=protocol:raise ValueError('Different interaction protocol')
    save(reg,protocol)
    receipts={}
    for member in sorted(inventory(),key=lambda row:row['path']):
        key=Path(member['path']).stem;base=ROOT/key;src=OUT/key;folder=DEST/key;folder.mkdir(exist_ok=True)
        orig=read(base/'complete.json');raw_rec=read(src/'complete.json')
        peak=next(v for v in orig['outputs'] if v['mode']=='common_peak')
        if orig['input_sha256']!=member['sha256'] or raw_rec['source_sha256']!=member['sha256'] or digest(base/'common_peak.npz')!=peak['sha256']:
            raise ValueError('Different microphone signal or common-gain reference')
        rec=folder/'complete.json'
        if rec.exists():
            done=read(rec)
            if done['protocol_sha256']!=digest(reg) or done['raw_receipt_sha256']!=digest(src/'complete.json') or any(digest(folder/p)!=sha for p,sha in done['files'].items()):
                raise ValueError('Stale recorded interaction')
        else:
            with np.load(base/'common_peak.npz') as z:
                active=np.flatnonzero(z['vad_fraction']>=.5);controls={h:z[h][active] for h in HEADS}
            pcm=samples(member,orig['microphone_columns'])
            frames=pcm[:orig['frames']*4000].reshape(-1,4000,4)
            scale=.9/max(abs(frames).max(),1e-12)
            if float(scale)!=peak['gain']:raise ValueError('Gain differs from native release evaluation')
            x=frames[active]*scale
            times={};hashes={}
            for subset in reversed(TRIPLETS):
                indices=tuple(int(i)-1 for i in subset)
                arrays,seconds=predict(model,coords[subset],x,indices,16)
                if subset=='1234' and any(not np.allclose(arrays[h],controls[h],rtol=1e-5,atol=2e-5) for h in HEADS):
                    raise ValueError('Changed original complete-array heads')
                file=folder/(subset+'.npz')
                np.savez_compressed(file,**arrays,frames=active);hashes[file.name]=digest(file)
                if subset=='1234' and not np.array_equal(arrays['azimuth'].argmax(1),controls['azimuth'].argmax(1)):
                    raise ValueError('Full-array direction changed')
                times[subset]=seconds
            done=dict(files=hashes,seconds=times,gain=float(scale),protocol_sha256=digest(reg),raw_receipt_sha256=digest(src/'complete.json'))
            save(rec,done)
        receipts[key]=digest(rec);print(key,len(receipts),flush=True)
    if len(receipts)!=study['recordings']:raise ValueError('Missing paired original recordings')
    save(DEST/'inference_complete.json',dict(receipts=receipts,protocol_sha256=digest(reg)))


def summarize():
    import pandas as pd
    from experiments.figures import plt,save as save_figure
    from experiments.rsl_channel_subset_scores import decisions
    reg=DEST/'protocol.json';protocol=read(reg);rows=[]
    ledger=read(DEST/'inference_complete.json');receipts=ledger['receipts']
    if ledger['protocol_sha256']!=digest(reg) or len(receipts)!=read(OUT/'scores/summary.json')['recordings']:
        raise ValueError('Incomplete native input gain study')
    for key,sha in receipts.items():
        folder=DEST/key;src=OUT/key;orig=read(ROOT/key/'complete.json');r=read(folder/'complete.json')
        if digest(folder/'complete.json')!=sha or digest(src/'complete.json')!=r['raw_receipt_sha256']:
            raise ValueError('Changed selected subset recording')
        raw_rec=read(src/'complete.json')
        for subset in TRIPLETS:
            fn=subset+'.npz'
            if digest(folder/fn)!=r['files'][fn] or digest(src/fn)!=raw_rec['outputs'][fn]:
                raise ValueError('Changed native subset output')
            with np.load(src/fn) as a,np.load(folder/fn) as b:
                if not np.array_equal(a['frames'],b['frames']):raise ValueError('Changed active time grid')
                _,old,_,old_no=decisions(a['azimuth'],orig['azimuth_deg'],10)
                _,new,_,new_no=decisions(b['azimuth'],orig['azimuth_deg'],10)
            rows.append(dict(recording=key,target_deg=orig['azimuth_deg'],distance_m=orig['distance_m'],condition=orig['tag'],
                subset=subset,active=len(old),raw_correct=int(old.sum()),scaled_correct=int(new.sum()),raw_abstained=int(old_no.sum()),
                scaled_abstained=int(new_no.sum()),gained=int((new&~old).sum()),lost=int((old&~new).sum()),seconds=r['seconds'][subset]))
    table=pd.DataFrame(rows);p=DEST/'recording_scores.csv';table.to_csv(p,index=False)
    pooled=[]
    for subset in TRIPLETS:
        selection=table[table.subset==subset]
        groups=selection.groupby(['target_deg','distance_m'])[['scaled_correct','raw_correct','active']].sum().to_numpy()
        boot=groups[np.random.default_rng(2026).integers(0,len(groups),(4000,len(groups)))].sum(1)
        ci=100*np.quantile((boot[:,0]-boot[:,1])/boot[:,2],[.025,.975])
        n=selection.active.sum()
        pooled.append(dict(subset=subset,active=int(n),raw=selection.raw_correct.sum()/n,common_peak=selection.scaled_correct.sum()/n,
            raw_abstained=int(selection.raw_abstained.sum()),scaled_abstained=int(selection.scaled_abstained.sum()),
            gained=int(selection.gained.sum()),lost=int(selection.lost.sum()),delta_CI95_pp=ci.tolist()))
    full=next(r for r in pooled if r['subset']=='1234');g=read(ROOT/'gain_whole/summary.json')
    if (full['gained'],full['lost'])!=(g['gained'],g['lost']):raise ValueError('Full-array transitions differ')
    frame=pd.DataFrame(pooled);fig,ax=plt.subplots(figsize=(5.2,2.7),layout='constrained')
    xx=np.arange(len(frame));ax.plot(xx,100*frame.raw,'o-',color='#275f74',label='Original PCM')
    ax.plot(xx,100*frame.common_peak,'s--',color='#ae5b3a',label='Common gain')
    ax.set_xticks(xx,list(frame.subset));ax.set_xlabel('Retained physical microphones');ax.set_ylabel('Azimuth Acc@10 (%)')
    ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2);ax.legend(frameon=False)
    name='rsl2019_channel_gain_interaction'
    save_figure(fig,name,'Original and common-gain azimuth accuracy for each physical microphone triplet and the four-microphone board. A single scalar per recording, determined from all four channels, is applied to every retained subset. All 12,220 active frames and native coordinates are shared between gain conditions. This follow-up was specified after the original-gain subset experiment.',frame)
    save(DEST/'summary.json',dict(recordings=len(receipts),rows=pooled,figure=name,receipts=receipts,protocol_sha256=digest(reg),records_sha256=digest(p),scope=protocol['scope']))


if __name__=='__main__':
    main()
