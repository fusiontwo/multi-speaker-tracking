"""Exploratory disjoint-window spatial consistency screen; GT-labelled templates, not deployment."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *
from spatial import calibration


def main():
    sources=read(OUT/'synthetic/sources.json');keys=sorted(sources,key=int)
    band=(np.fft.rfftfreq(512,1/SR)>=300)&(np.fft.rfftfreq(512,1/SR)<=3500)
    templates=[];probes=[];seconds=0.
    for k in keys:
        templates.append(np.load(sources[k]['calibration']['path'])['rtf'][band])
        c=calibration(audio(sources[k]['audio']));seconds+=c['seconds'];probes.append(c['rtf'][band])
    def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
    templates=unit(np.asarray(templates));probes=unit(np.asarray(probes))
    similarity=np.mean(np.abs(np.einsum('ifm,jfm->ijf',probes.conj(),templates))**2,axis=-1)
    rows=[dict(output=int(k),nearest_template=int(keys[int(np.argmax(similarity[i]))]),
               own_similarity=float(similarity[i,i]),
               largest_other=float(np.max(np.delete(similarity[i],i)))) for i,k in enumerate(keys)]
    dump(OUT/'spatial_template_diagnostic.json',dict(exploratory=True,introduced_after_e1=True,
        known_templates=True,gt_used_only_for_calibration_and_evaluation=True,classification_not_deployable=True,
        disjoint_calibration_and_test_samples=True,shared_room_device_voice_position=True,
        metric='Mean 300-3500 Hz squared normalized RTF inner product (512-point STFT)',
        rows=rows,similarity=similarity.tolist(),probe_feature_seconds=seconds,
        note='One test clip per output. Descriptive signal consistency, not independent-room/general-speaker accuracy.'))
    fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(similarity,vmin=0,vmax=1,cmap='viridis')
    ax.set(xticks=np.arange(10),xticklabels=keys,yticks=np.arange(10),yticklabels=keys,
           xlabel='Known calibration output',ylabel='Disjoint test output',title='Exploratory spatial-template consistency')
    for i in range(10):
        for j in range(10):ax.text(j,i,f'{similarity[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if similarity[i,j]<.5 else 'black')
    fig.colorbar(im,ax=ax);(OUT/'plots').mkdir(exist_ok=True)
    for ext in ('png','pdf'):fig.savefig(OUT/'plots'/f'spatial_template_consistency.{ext}',dpi=170,bbox_inches='tight')
    print(json.dumps(rows),flush=True)


if __name__=='__main__':main()
