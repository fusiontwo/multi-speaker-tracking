from common import *
from gates import si_snr

def main():
    s=scene('validation',0)
    crop=read(ROOT/'audit/spatex-paired-12step-cpu/scenes.json')['scenes']['heldout'][0]
    lo=crop['crop_start']
    b=s['batch']
    x=b['mixture'][...,lo:lo+2048].contiguous()
    assert tensor_hash(x)==crop['crop_sha256']
    ref=s['images'][:,0,lo:lo+2048].double().numpy()
    out={}
    with torch.inference_mode():
        for label in ('hold3','release85'):
            m=model(label).eval()
            gate=m._gate
            rows={}
            def run(t):
                return m(x,None,b['enrollment'],s['cues'][t:t+1],mic_mask=b['mic_mask'],mic_xyz=b['mic_xyz'])
            direct=run(1)
            for early,late in ((0,0),(1,0),(0,1),(1,1)):
                def selected(i,az,activity,features):
                    t=early if i<3 else late
                    return gate(i,s['cues'][t:t+1],activity,features)
                m._gate=selected
                y=run(0)
                if (early,late)==(1,1):
                    assert torch.equal(y,direct)
                audio=y[0,0].double().numpy()
                z=[float(si_snr(audio,r)) for r in ref]
                rows[f'{early}{late}']=dict(wave=tensor_hash(y),si_snr=z,margin=z[1]-z[0])
            del m._gate
            r={k:v['margin'] for k,v in rows.items()}
            early=((r['10']-r['00'])+(r['11']-r['01']))/2
            late=((r['01']-r['00'])+(r['11']-r['10']))/2
            assert abs(early+late-(r['11']-r['00']))<1e-8
            out[label]=dict(rows=rows,early_average_delta_db=early,late_average_delta_db=late,
                            interaction=r['11']-r['10']-r['01']+r['00'])
    finish('stage-intervention.json',dict(crop=crop['crop_sha256'],split='validation',i=0,forwards=10,models=out))
if __name__=='__main__':
    main()
