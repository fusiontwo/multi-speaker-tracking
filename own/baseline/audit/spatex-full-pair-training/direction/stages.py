from common import *
from gates import si_snr

def distance(a,b):
    a,b=a.flatten(),b.flatten()
    an,bn=torch.linalg.vector_norm(a).item(),torch.linalg.vector_norm(b).item()
    return dict(rel_l2=torch.linalg.vector_norm(a-b).item()/max((an+bn)/2,1e-20),
                cosine=float(torch.dot(a,b))/max(an*bn,1e-30))

def probe(m,s):
    b=s['batch']
    active=b['mic_mask'][0].bool()
    original={}
    measures={}
    handles=[]
    cue_id=0
    def record(name,x,axis=None):
        if axis==1:
            x=x[:,active]
        elif axis==0:
            x=x[active]
        x=x.detach().contiguous()
        if cue_id==0:
            original[name]=x
        else:
            measures[name]=distance(original.pop(name),x)
    def hook(module,name,axis=None):
        handles.append(module.register_forward_hook(lambda _m,_a,o:record(name,o,axis)))
    hook(m.encoder,'encoder',0)
    hook(m.geom_embedding,'static_geometry',1)
    hook(m.encoder_tac,'encoder_tac',1)
    hook(m.activity_head,'activity')
    hook(m.decoder,'decoder',0)
    for i,tac in enumerate(m.block_tacs):
        hook(m.azim_embedding[i],f'embedding{i}')
        handles.append(tac.register_forward_pre_hook(lambda _m,a,i=i:record(f'coattention{i}',a[0],1)))
        hook(tac,f'tac{i}',1)
    gate=m._gate
    def observed(i,*args):
        x=gate(i,*args)
        record(f'gate{i}',x,1)
        return x
    m._gate=observed
    scores=[]
    try:
        with torch.inference_mode():
            for cue_id in (0,1):
                out=m(b['mixture'],None,b['enrollment'],s['cues'][cue_id:cue_id+1],
                      mic_mask=b['mic_mask'],mic_xyz=b['mic_xyz'])
                record('wave',out,1)
                scores.append([float(si_snr(out[0,0].double().numpy(),r.double().numpy())) for r in s['images'][:,0]])
    finally:
        del m._gate
        for handle in handles:
            handle.remove()
    assert not original and all(measures[k]['rel_l2']==0 for k in ('encoder','static_geometry','encoder_tac','activity'))
    return measures,scores

def main():
    results=[]
    for label,arm in [('release85','85'),('hold3','initial')]:
        m=model(label).eval()
        for split in ('gate','validation'):
            native=read(job/f'eval-{arm}-{split}'/'done.json')
            for i in (0,1):
                s=scene(split,i)
                metrics,scores=probe(m,s)
                archived=native['rows'][i]
                assert archived['mix']==tensor_hash(s['batch']['mixture'])
                amp=[archived['cues'][str(t)]['si_snr'] for t in (0,1)]
                results.append(dict(label=label,split=split,i=i,mix=archived['mix'],stages=metrics,
                                    cpu_si_snr=scores,archived_amp_si_snr=amp))
                print(label,split,i,metrics['wave'],flush=True)
    finish('stages.json',dict(rows=results,forwards=2*len(results)))
if __name__=='__main__':
    main()
