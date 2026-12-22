"""Two-minute packet-paced stability check with a warm, reset encoder."""
from v14.live import *
torch.set_num_threads(3)
n=Nemotron();p=PhaseCoder()
torch.ao.quantization.quantize_dynamic(n.m.encoder,{torch.nn.Linear},dtype=torch.qint8,inplace=True)
bench.RAW=Path('v14/results')
e=Live(n,p,UMA,'v14')
for _ in range(33): e.push(np.zeros((160,16),'f'))
label='sustain_v14'
r=bench.paced(e,steps=500,label=label)
with np.load(bench.RAW/('paced_'+label+'.npz')) as z:
    r['rss_first_last_diff']=int(z['rss'][-1]-z['rss'][0])
    r['correct_order']=bool((z['frame'].ravel()==np.arange(24*r['complete'])).all())
    r['late_per_100']=[int((a>.24).sum()) for a in np.array_split(z['completion'],5)]
    r['dynamic_int8_encoder_linear']=True
    r['context_bounded']=bool((z['cache']<=264).all() and (z['fifo']<=264).all())
(bench.RAW/('paced_'+label+'.json')).write_text(json.dumps(r,indent=2))
print(r)
